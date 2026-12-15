"""Quyền sở hữu và nhật ký thao tác (spec 006).

Đi qua app thật (`src.main`, gồm middleware) với bộ xác định người gọi giả ở chế độ cloudflare: header `x-test-email`.
Route cần DB chỉ mục thì trả 503 (test không cấu hình DB) — đủ để phân biệt "bị chặn vì quyền" (403) với "qua cổng quyền".
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.main import app
from src.models.access import AccessDeniedError, OwnerRequest, ShareRequest
from src.models.auth import AuthError, Identity
from src.services.access_service import AccessService

ALICE, BOB, ADMIN, REVIEWER = "alice@lab.vn", "bob@lab.vn", "admin@lab.vn", "rev@lab.vn"


def who(email: str) -> Identity:
    return Identity(mode="cloudflare", email=email, role="reviewer" if email == REVIEWER else "engineer",
                    admin=email == ADMIN)


DEV = Identity(mode="dev", role="engineer")


class FakeCloudflare:
    mode = "cloudflare"

    def resolve(self, headers):
        email = headers.get("x-test-email")
        if not email:
            raise AuthError("Chưa đăng nhập")
        return who(email)


@pytest.fixture
def svc(tmp_path):
    # Spec 010: người không thuộc nhóm nào là khách (chỉ xem public). Các kịch bản spec 006 dưới đây là người trong lab.
    s = AccessService(tmp_path / "access.db")
    s.ensure_defaults(members={ALICE: "member", BOB: "member", REVIEWER: "reviewer"})
    return s


@pytest.fixture
def client(svc):
    saved = {k: getattr(app.state, k, None) for k in ("identity", "access_guard")}
    app.state.identity, app.state.access_guard = FakeCloudflare(), svc
    try:
        yield TestClient(app, raise_server_exceptions=False)
    finally:
        for k, v in saved.items():
            setattr(app.state, k, v)


def as_(email):
    return {"x-test-email": email}


# ------------------------------------------------------------------------------------------------ luật
def test_owner_changes_others_cannot(svc):
    svc.claim(who(ALICE), "robot", "arm1")
    svc.require(who(ALICE), "change", "robot", "arm1")
    svc.require(who(ADMIN), "change", "robot", "arm1")
    with pytest.raises(AccessDeniedError, match=f"chủ là {ALICE}"):
        svc.require(who(BOB), "change", "robot", "arm1")
    with pytest.raises(AccessDeniedError, match="chia sẻ"):
        svc.require(who(BOB), "use", "robot", "arm1")


def test_unowned_is_open_and_dev_mode_is_not_checked(svc):
    svc.require(who(BOB), "change", "dataset", "old_on_disk")
    svc.claim(who(ALICE), "dataset", "mine")
    svc.require(DEV, "change", "dataset", "mine")
    svc.claim(DEV, "dataset", "dev_made")  # dev: không biết ai, không ghi chủ
    assert svc.describe(who(BOB), "dataset", "dev_made").owner is None


def test_share_lets_others_use_but_not_change(svc):
    svc.claim(who(ALICE), "dataset", "ds1")
    o = svc.share(who(ALICE), ShareRequest(kind="dataset", id="ds1", emails=[" Bob@Lab.vn "]))
    assert o.shared_with == [BOB]
    svc.require(who(BOB), "use", "dataset", "ds1")
    with pytest.raises(AccessDeniedError):
        svc.require(who(BOB), "change", "dataset", "ds1")
    with pytest.raises(AccessDeniedError):
        svc.share(who(BOB), ShareRequest(kind="dataset", id="ds1", emails=[BOB, "x@y.z"]))


def test_model_inherits_run_owner(svc):
    svc.claim(who(ALICE), "run", "act_x")
    o = svc.describe(who(BOB), "model", "act_x/015000")
    assert o.owner == ALICE and o.owner_from == "run 'act_x'" and not o.can_use
    svc.share(who(ALICE), ShareRequest(kind="model", id="act_x/015000", emails=[BOB]))  # chia sẻ cả run
    assert svc.describe(who(BOB), "model", "act_x/030000").can_use


def test_owner_transfer_and_admin_claim(svc):
    with pytest.raises(AccessDeniedError):  # không tự nhận thứ chưa có chủ
        svc.set_owner(who(BOB), OwnerRequest(kind="robot", id="legacy", owner=BOB))
    assert svc.set_owner(who(ADMIN), OwnerRequest(kind="robot", id="legacy", owner=ALICE)).owner == ALICE
    assert svc.set_owner(who(ALICE), OwnerRequest(kind="robot", id="legacy", owner=BOB)).owner == BOB
    with pytest.raises(AccessDeniedError):
        svc.set_owner(who(ALICE), OwnerRequest(kind="robot", id="legacy", owner=ALICE))


# ------------------------------------------------------------------------------------------------ qua app
def test_route_denies_non_owner_and_logs_it(client, svc):
    svc.claim(who(ALICE), "robot", "arm1")
    r = client.put("/api/robots/arm1", json={"name": "x"}, headers=as_(BOB))
    assert r.status_code == 403 and ALICE in r.json()["detail"]
    rid = r.headers["x-request-id"]
    ev = svc.list_audit(who(ADMIN), request_id=rid)
    assert len(ev) == 1
    e = ev[0]
    assert (e.actor, e.action, e.kind, e.target, e.outcome, e.status_code) == (BOB, "robot_update", "robot", "arm1",
                                                                                "denied", 403)
    assert ALICE in e.detail["denied"]
    # chủ qua được cổng quyền (503 vì test không có DB chỉ mục)
    assert client.put("/api/robots/arm1", json={"name": "x"}, headers=as_(ALICE)).status_code != 403


def test_training_on_someone_elses_dataset_needs_share(client, svc):
    svc.claim(who(ALICE), "dataset", "ds_alice")
    body = {"dataset_id": "ds_alice", "run_name": "bob_run", "steps": 10}
    assert client.post("/api/jobs/train", json=body, headers=as_(BOB)).status_code == 403
    svc.share(who(ALICE), ShareRequest(kind="dataset", id="ds_alice", emails=[BOB]))
    assert client.post("/api/jobs/train", json=body, headers=as_(BOB)).status_code != 403
    svc.claim(who(ALICE), "run", "alice_run")  # không ghi chồng run của người khác
    body2 = {**body, "run_name": "alice_run"}
    assert client.post("/api/jobs/train", json=body2, headers=as_(BOB)).status_code == 403


def test_eval_and_gate2_check_every_model(client, svc):
    svc.claim(who(ALICE), "run", "act_cola")
    r = client.post("/api/jobs/eval", json={"model_id": "act_cola/015000", "task_id": "dual_orca_pick"},
                    headers=as_(BOB))
    assert r.status_code == 403
    routes = {"cola": "act_cola/015000", "soda": "bob/1", "chips": "bob/1", "teddy": "bob/1"}
    r = client.post("/api/jobs/gate2", json={"task_id": "dual_orca_shop", "routes": routes}, headers=as_(BOB))
    assert r.status_code == 403 and "act_cola" in r.json()["detail"]


def test_cancel_only_by_job_owner(client, svc):
    svc.claim(who(ALICE), "job", "7")
    assert client.post("/api/jobs/7/cancel", headers=as_(BOB)).status_code == 403
    assert client.post("/api/jobs/7/cancel", headers=as_(ADMIN)).status_code != 403


def test_access_endpoints(client, svc):
    svc.claim(who(ALICE), "dataset", "ds1")
    o = client.get("/api/access", params={"kind": "dataset", "id": "ds1"}, headers=as_(BOB)).json()
    assert o["owner"] == ALICE and o["enforced"] and not o["can_use"]
    r = client.put("/api/access/share", json={"kind": "dataset", "id": "ds1", "emails": [BOB]}, headers=as_(ALICE))
    assert r.status_code == 200 and r.json()["shared_with"] == [BOB]
    assert client.put("/api/access/share", json={"kind": "dataset", "id": "ds1", "emails": []},
                      headers=as_(BOB)).status_code == 403
    assert client.put("/api/access/owner", json={"kind": "robot", "id": "old", "owner": BOB},
                      headers=as_(BOB)).status_code == 403
    assert client.put("/api/access/owner", json={"kind": "robot", "id": "old", "owner": BOB},
                      headers=as_(ADMIN)).json()["owner"] == BOB


def test_audit_visibility_and_login_failures(client, svc):
    client.put("/api/robots/a", json={"name": "x"}, headers=as_(ALICE))
    client.put("/api/robots/b", json={"name": "x"}, headers=as_(BOB))
    r = client.put("/api/robots/c", json={"name": "x"})  # chưa đăng nhập
    assert r.status_code == 401 and r.headers["x-request-id"]
    mine = client.get("/api/audit", headers=as_(BOB)).json()
    assert {e["actor"] for e in mine} == {BOB}
    everyone = {e["actor"] for e in client.get("/api/audit", headers=as_(REVIEWER)).json()}
    assert {ALICE, BOB, "anonymous"} <= everyone
    assert client.get("/api/audit", params={"actor": ALICE}, headers=as_(BOB)).json() == []


def test_request_id_from_proxy_is_kept(client):
    r = client.put("/api/robots/a", json={"name": "x"}, headers={**as_(ALICE), "x-request-id": "edge-12345678"})
    assert r.headers["x-request-id"] == "edge-12345678"
    r = client.get("/api/access", params={"kind": "robot", "id": "a"}, headers={"x-request-id": "bad id!"})
    assert r.headers["x-request-id"] != "bad id!"  # mã không hợp lệ: tạo mới


def test_reads_are_not_logged(client, svc):
    client.get("/api/access", params={"kind": "robot", "id": "a"}, headers=as_(ALICE))
    assert svc.list_audit(who(ADMIN)) == []


def test_upload_into_someone_elses_run_is_denied(tmp_path, svc):
    """Spec 006 + 005 US6: gói của Bob không được thêm bước vào run (đã nộp) của Alice."""
    from types import SimpleNamespace

    from fastapi import FastAPI

    from src.api.deps import get_access_guard, get_identity
    from src.api.submission_routes import router
    from src.services.flow_jobs import DeviceConfig
    from src.services.screening_package import ScreeningPackageService
    from src.services.studio_db import StudioPaths
    from tests.test_services.test_screening_package import FakeIndex, FakeRepo, model_row, write_checkpoint

    root = tmp_path / "pc"
    write_checkpoint(root)
    pc = ScreeningPackageService(StudioPaths(data_root=root), FakeRepo({"act_shop_cola_v3/015000": model_row()}),
                                 FakeIndex(), device=DeviceConfig(instance_role="local"))
    path, _ = pc.export_package("act_shop_cola_v3/015000")
    data = open(path, "rb").read()
    lab = ScreeningPackageService(StudioPaths(data_root=tmp_path / "lab"), FakeRepo(), FakeIndex(),
                                  device=DeviceConfig(instance_role="lab"))
    svc.claim(who(ALICE), "run", "act_shop_cola_v3")
    a = FastAPI()
    a.include_router(router, prefix="/api")
    a.state.submission_service = lab
    current = SimpleNamespace(email=BOB)
    a.dependency_overrides[get_identity] = lambda: who(current.email)
    a.dependency_overrides[get_access_guard] = lambda: svc
    c = TestClient(a)
    r = c.post("/api/submissions", content=data, headers={"Content-Type": "application/zip"})
    assert r.status_code == 403 and not (tmp_path / "lab" / "outputs").exists()
    current.email = ALICE
    assert c.post("/api/submissions", content=data, headers={"Content-Type": "application/zip"}).status_code == 201
