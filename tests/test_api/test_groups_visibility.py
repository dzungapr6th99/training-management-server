"""Nhóm người dùng, phạm vi xem, người duyệt theo nhóm (spec 010): sáu kiểm thử chấp nhận.

Đi qua app thật (`src.main`, gồm middleware chặn khách) với bộ xác định người gọi giả ở chế độ đăng nhập email: header
`x-test-email`. Danh sách dataset lấy từ repository giả để không cần DB chỉ mục.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api.deps import get_dataset_repository, get_studio_reader
from src.main import app
from src.models.access import GroupCreate, MemberRequest, ScopeRequest
from src.models.auth import AuthError, Identity
from src.models.training import DatasetDetail, DatasetSummary, RobotAssets, RobotSummary
from src.services.access_service import AccessService

ADMIN, ALICE, BOB, RITA, GUEST = "admin@lab.vn", "alice@lab.vn", "bob@lab.vn", "rita@lab.vn", "guest@x.vn"


def who(email: str) -> Identity:
    return Identity(mode="otp", email=email, role="engineer", admin=email == ADMIN)


class FakeEmailLogin:
    mode = "otp"

    def resolve(self, headers):
        email = headers.get("x-test-email")
        if not email:
            raise AuthError("Chưa đăng nhập")
        return who(email)


class FakeDatasets:
    ids = ("ds_a", "ds_b", "ds_lab", "ds_public")

    def list_datasets(self, **_):
        return [DatasetSummary(id=i) for i in self.ids]

    def get_dataset(self, dataset_id):
        return DatasetDetail(id=dataset_id, runs=[]) if dataset_id in self.ids else None


@pytest.fixture
def svc(tmp_path):
    """Nhóm A: alice (member), rita (reviewer). Nhóm B: bob (member). Mỗi nhóm một dataset; một dataset public."""
    s = AccessService(tmp_path / "access.db")
    s.ensure_defaults(members={"engineer": "member", "reviewer": "reviewer"})
    admin = who(ADMIN)
    for gid in ("ga", "gb"):
        s.create_group(admin, GroupCreate(id=gid, name=gid.upper()))
    s.set_member(admin, "ga", MemberRequest(email=ALICE, role="member"))
    s.set_member(admin, "ga", MemberRequest(email=RITA, role="reviewer"))
    s.set_member(admin, "gb", MemberRequest(email=BOB, role="member"))
    s.claim(who(ALICE), "dataset", "ds_a")
    s.claim(who(BOB), "dataset", "ds_b")
    s.claim(who(ALICE), "run", "run_a")
    s.claim(who(BOB), "run", "run_b")
    s.set_scope(admin, ScopeRequest(kind="dataset", id="ds_public", visibility="public"))
    return s


@pytest.fixture
def client(svc):
    saved = {k: getattr(app.state, k, None) for k in ("identity", "access_guard")}
    app.state.identity, app.state.access_guard = FakeEmailLogin(), svc
    app.dependency_overrides[get_dataset_repository] = FakeDatasets
    try:
        yield TestClient(app, raise_server_exceptions=False)
    finally:
        app.dependency_overrides.pop(get_dataset_repository, None)
        for k, v in saved.items():
            setattr(app.state, k, v)


def as_(email):
    return {"x-test-email": email}


def listed(client, email):
    return {d["id"] for d in client.get("/api/datasets", headers=as_(email)).json()}


def test_1_guest_sees_only_public_and_cannot_write(client, svc):
    assert svc.is_guest(who(GUEST))
    assert listed(client, GUEST) == {"ds_public"}
    r = client.post("/api/tasks", json={"id": "t", "name": "t"}, headers=as_(GUEST))
    assert r.status_code == 403 and "chưa thuộc nhóm nào" in r.json()["detail"]


def test_2_other_group_data_is_hidden_and_detail_is_404(client):
    assert listed(client, ALICE) == {"ds_a", "ds_public"}
    assert listed(client, BOB) == {"ds_b", "ds_public"}
    assert client.get("/api/datasets/ds_b", headers=as_(ALICE)).status_code == 404
    assert client.get("/api/datasets/ds_a", headers=as_(ALICE)).status_code == 200


def test_3_only_group_reviewer_publishes(svc):
    public = ScopeRequest(kind="dataset", id="ds_a", visibility="public")
    with pytest.raises(Exception, match="người duyệt"):
        svc.set_scope(who(ALICE), public)  # member của nhóm A
    with pytest.raises(Exception):
        svc.set_scope(who(RITA), ScopeRequest(kind="dataset", id="ds_b", visibility="public"))  # nhóm B
    assert svc.set_scope(who(RITA), public).visibility == "public"
    assert svc.can_view(who(BOB), "dataset", "ds_a")  # giờ ai cũng thấy


def test_4_review_rights_follow_the_checkpoint_group(client, svc):
    assert svc.can_review(who(RITA), "run_a/ckpt-1")
    assert not svc.can_review(who(RITA), "run_b/ckpt-1")
    assert not svc.can_review(who(ALICE), "run_a/ckpt-1")
    me = client.get("/api/me", headers=as_(RITA)).json()
    assert me["role"] == "reviewer" and me["groups"] == [{"id": "ga", "name": "GA", "role": "reviewer"}]
    assert client.get("/api/me", headers=as_(ALICE)).json()["role"] == "engineer"
    r = client.post("/api/reviews/decisions", headers=as_(RITA),
                    json={"model_id": "run_b/ckpt-1", "decision": "reject", "reviewer": "x", "reason": "trượt"})
    assert r.status_code == 403


def test_5_unscoped_data_belongs_to_default_group(svc):
    assert svc.can_view(who("engineer"), "dataset", "ds_lab")
    assert not svc.can_view(who(ALICE), "dataset", "ds_lab")
    assert not svc.can_view(who(GUEST), "dataset", "ds_lab")
    assert svc.describe(who("engineer"), "dataset", "ds_lab").can_change  # như spec 006: chưa có chủ thì nhóm sửa được


def test_6_dev_mode_sees_everything(svc):
    dev = Identity(mode="dev", role="engineer")
    assert svc.visible_ids(dev, "dataset", list(FakeDatasets.ids)) == set(FakeDatasets.ids)


def test_models_inherit_run_scope_and_list_filter_matches_detail(svc):
    ids = ["run_a/ckpt-1", "run_b/ckpt-1", "run_x/ckpt-1"]
    assert svc.visible_ids(who(ALICE), "model", ids) == {"run_a/ckpt-1"}
    assert svc.visible_ids(who("engineer"), "model", ids) == {"run_x/ckpt-1"}
    for i in ids:
        assert svc.can_view(who(ALICE), "model", i) == (i in svc.visible_ids(who(ALICE), "model", ids))


def test_group_management_rules(svc):
    with pytest.raises(Exception, match="admin"):
        svc.create_group(who(ALICE), GroupCreate(id="gc", name="GC"))
    with pytest.raises(Exception, match="quản lý"):
        svc.set_member(who(RITA), "ga", MemberRequest(email=BOB))  # reviewer không thêm người
    svc.set_member(who(ADMIN), "ga", MemberRequest(email=RITA, role="manager"))
    assert {m.email for m in svc.set_member(who(RITA), "ga", MemberRequest(email=BOB)).members} >= {BOB}
    with pytest.raises(Exception, match="ít nhất một quản lý"):
        svc.remove_member(who(RITA), "ga", RITA)
    with pytest.raises(Exception, match="còn sở hữu dữ liệu"):
        svc.delete_group(who(ADMIN), "ga")
    with pytest.raises(Exception, match="mặc định"):
        svc.delete_group(who(ADMIN), "lab")
    assert [g.id for g in svc.list_groups(who(BOB))] == ["ga", "gb"]
    assert len(svc.list_groups(who(ADMIN))) == 3


def test_only_admin_creates_tasks(client):
    body = {"id": "new_task", "name": "Tác vụ mới", "robot_id": "so101"}
    r = client.post("/api/tasks", json=body, headers=as_(ALICE))  # thành viên nhóm, không phải admin
    assert r.status_code == 403 and "Chỉ admin" in r.json()["detail"]
    assert client.post("/api/tasks", json=body, headers=as_(ADMIN)).status_code != 403  # qua cổng quyền


class FakeRobots:
    """Danh sách robot không cần DB chỉ mục (CI không có): ghi lại `include_hidden` route thực sự xin."""

    asked: list[bool] = []

    def list_robots(self, include_hidden=False):
        FakeRobots.asked.append(include_hidden)
        row = {"n_datasets": 0, "n_models": 0, "assets": RobotAssets(), "assets_complete": False, "missing_assets": []}
        robots = [RobotSummary(id="so101", **row), RobotSummary(id="humanoid_yellowarm", hidden=1, **row)]
        return robots if include_hidden else [x for x in robots if not x.hidden]


def test_hidden_robots_are_admin_only(client):
    """Robot đã ẩn: chỉ admin thấy trong danh sách và khôi phục được (người khác xin include_hidden cũng không nhận)."""
    FakeRobots.asked = []
    app.dependency_overrides[get_studio_reader] = FakeRobots
    try:
        r = client.get("/api/robots?include_hidden=true", headers=as_(ALICE))
        assert r.status_code == 200 and not any(x.get("hidden") for x in r.json())
        assert client.get("/api/robots?include_hidden=true", headers=as_(ADMIN)).status_code == 200
    finally:
        app.dependency_overrides.pop(get_studio_reader, None)
    assert FakeRobots.asked == [False, True]  # chỉ admin được xin cả robot đã ẩn
    r = client.post("/api/robots/humanoid_yellowarm/restore", headers=as_(ALICE))
    assert r.status_code == 403 and "Chỉ admin" in r.json()["detail"]
    assert client.post("/api/robots/humanoid_yellowarm/restore", headers=as_(ADMIN)).status_code != 403



def test_team_ids_keep_own_and_group_only(svc):
    """Số liệu "của tôi" ở màn đầu: checkpoint của mình hoặc nhóm mình; public / chia sẻ của nhóm khác và quyền admin không tính."""
    svc.set_scope(who(ADMIN), ScopeRequest(kind="run", id="run_b", visibility="public"))
    ids = ["run_a/ckpt-1", "run_b/ckpt-1", "run_x/ckpt-1"]
    assert svc.visible_ids(who(RITA), "model", ids) == {"run_a/ckpt-1", "run_b/ckpt-1"}  # run_b public: thấy được
    assert svc.team_ids(who(RITA), "model", ids) == {"run_a/ckpt-1"}  # nhưng không phải của nhóm A
    assert svc.team_ids(who(BOB), "model", ids) == {"run_b/ckpt-1"}
    assert svc.team_ids(who("engineer"), "model", ids) == {"run_x/ckpt-1"}  # chưa xếp nhóm: thuộc nhóm mặc định
    assert svc.team_ids(who(ADMIN), "model", ids) == set()  # admin không thuộc nhóm nào: không có số liệu của mình
    assert svc.team_ids(Identity(mode="dev", role="engineer"), "model", ids) == set(ids)


def test_evals_mine_filters_to_own_group(client, svc):
    from src.api.deps import get_studio_reader
    from src.models.training import EvalRun

    class Reader:
        def list_evals(self, **_):
            return [EvalRun(tag=m, model_id=m, n=10, k=5) for m in ("run_a/ckpt-1", "run_b/ckpt-1")]

    svc.set_scope(who(ADMIN), ScopeRequest(kind="run", id="run_b", visibility="public"))
    app.dependency_overrides[get_studio_reader] = Reader
    try:
        seen = {e["model_id"] for e in client.get("/api/evals", headers=as_(ALICE)).json()}
        mine = {e["model_id"] for e in client.get("/api/evals?mine=true", headers=as_(ALICE)).json()}
    finally:
        app.dependency_overrides.pop(get_studio_reader, None)
    assert seen == {"run_a/ckpt-1", "run_b/ckpt-1"}
    assert mine == {"run_a/ckpt-1"}
