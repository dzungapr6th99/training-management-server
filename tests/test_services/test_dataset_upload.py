"""Tải dataset LeRobot v3 lên và thêm tác vụ từ web (ADR-015). Zip dựng từ dataset mẫu của `tests.studio_sample`."""

from __future__ import annotations

import io
import json
import stat
import zipfile
from pathlib import Path

import pytest

from src.models.training import StudioConflictError, StudioInvalidError, TaskCreateRequest
from src.services.dataset_origin import read_origin
from src.services.dataset_upload import DatasetUploadService
from src.services.studio_indexer import StudioIndex
from src.services.studio_repository import SqliteStudioRepository
from src.services.task_store import TaskStore, load_user_tasks
from tests.studio_sample import _lerobot_dataset, make_db, make_sample_tree

DIM = 4
STATS = {k: {"min": [-1.0] * DIM, "max": [1.0] * DIM, "mean": [0.0] * DIM, "std": [0.5] * DIM}
         for k in ("observation.state", "action")}


@pytest.fixture
def env(tmp_path):
    tree = make_sample_tree(tmp_path / "sample")
    db = make_db(tmp_path / "studio.db")
    paths = tree.paths(db)
    index = StudioIndex(paths)
    index.reindex()
    tasks = TaskStore(paths, index)
    return paths, index, tasks, DatasetUploadService(paths, index, tasks, max_bytes=50 << 20), tmp_path


def dataset_zip(tmp_path: Path, *, stats=STATS, wrap: str | None = "my_set", info_patch=None, extra=None) -> Path:
    """Zip một dataset LeRobot v3 mẫu; `wrap`: thư mục gốc trong zip (như khi nén cả thư mục)."""
    src_root = tmp_path / "src_root"
    _lerobot_dataset(src_root, "src_ds", "yellowarm_isaac", DIM, ["cam"], [("pick", 3)])
    d = src_root / "datasets" / "lerobot" / "src_ds"
    if stats is not None:
        (d / "meta" / "stats.json").write_text(json.dumps(stats), encoding="utf-8")
    if info_patch:
        info = json.loads((d / "meta" / "info.json").read_text(encoding="utf-8"))
        info.update(info_patch)
        (d / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    out = tmp_path / "upload.zip"
    with zipfile.ZipFile(out, "w") as z:
        for f in d.rglob("*"):
            if f.is_file():
                rel = f.relative_to(d).as_posix()
                z.write(f, f"{wrap}/{rel}" if wrap else rel)
        for name, data in (extra or {}).items():
            z.writestr(name, data)
    return out


def upload(svc, zip_path, **kw):
    staged = Path(svc.incoming_path())
    staged.write_bytes(zip_path.read_bytes())
    args = {"dataset_id": "my_set", "task_id": "dual_orca_pick", "split": "train", "synthetic": True, **kw}
    return svc.upload(str(staged), **args), staged


# ------------------------------------------------------------------------------------------------ tải dataset
def test_upload_places_dataset_writes_origin_and_indexes_it(env):
    paths, _, _, svc, tmp = env
    result, staged = upload(svc, dataset_zip(tmp, extra={"my_set/notes.txt": "x"}), split="validation")
    target = paths.datasets / "my_set"
    assert result.id == "my_set" and result.split == "validation" and result.episodes == 1
    assert (target / "meta" / "info.json").is_file() and not (target / "notes.txt").exists()
    assert "notes.txt" in result.skipped and not staged.exists()
    origin = read_origin(target)
    assert origin["source"] == "upload" and origin["split"] == "validation" and origin["seed_first"] is None
    ds = SqliteStudioRepository(paths).get_dataset("my_set")
    assert ds is not None and ds.task_id == "dual_orca_pick" and ds.split == "validation"


def test_upload_without_wrapping_folder(env):
    paths, _, _, svc, tmp = env
    upload(svc, dataset_zip(tmp, wrap=None))
    assert (paths.datasets / "my_set" / "meta" / "info.json").is_file()


@pytest.mark.parametrize(("kw", "match"), [
    ({"synthetic": False}, "tổng hợp"),
    ({"task_id": "no_such_task"}, "không có"),
    ({"split": "test"}, "split"),
    ({"dataset_id": "../x"}, "id"),
])
def test_upload_rejects_bad_requests(env, kw, match):
    _, _, _, svc, tmp = env
    with pytest.raises(StudioInvalidError, match=match):
        upload(svc, dataset_zip(tmp), **kw)


def test_upload_rejects_existing_dataset(env):
    paths, _, _, svc, tmp = env
    (paths.datasets / "my_set").mkdir(parents=True)
    with pytest.raises(StudioConflictError):
        upload(svc, dataset_zip(tmp))


@pytest.mark.parametrize(("make", "match"), [
    (lambda tmp: dataset_zip(tmp, stats=None), "meta/stats.json"),
    (lambda tmp: dataset_zip(tmp, info_patch={"codebase_version": "v2.1"}), "v3"),
    (lambda tmp: dataset_zip(tmp, stats={"observation.state": {}}), "kiểm tra dữ liệu không đạt"),
])
def test_upload_rejects_broken_datasets_and_leaves_nothing(env, make, match):
    paths, _, _, svc, tmp = env
    with pytest.raises(StudioInvalidError, match=match):
        upload(svc, make(tmp))
    assert not (paths.datasets / "my_set").exists()
    assert not any((paths.datasets.parent / ".incoming").iterdir())  # thư mục tạm và file nhận đã dọn


def test_upload_rejects_path_escape_and_symlink(env):
    _, _, _, svc, tmp = env
    bad = tmp / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("../evil.json", "{}")
    with pytest.raises(StudioInvalidError, match="không hợp lệ"):
        upload(svc, bad)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        info = zipfile.ZipInfo("meta/link.json")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        z.writestr(info, "/etc/passwd")
    link = tmp / "link.zip"
    link.write_bytes(buf.getvalue())
    with pytest.raises(StudioInvalidError, match="symlink"):
        upload(svc, link)


def test_upload_requires_a_zip(env):
    _, _, _, svc, tmp = env
    not_zip = tmp / "x.zip"
    not_zip.write_text("hello")
    with pytest.raises(StudioInvalidError, match="zip"):
        upload(svc, not_zip)


# ------------------------------------------------------------------------------------------------ thêm tác vụ
def test_created_task_is_indexed_and_accepts_uploads(env):
    paths, _, tasks, svc, tmp = env
    t = tasks.create(TaskCreateRequest(id="lab_sort_parts", name="Phân loại linh kiện", robot_id="yellowarm",
                                       description="Gắp linh kiện bỏ vào khay theo màu"))
    assert t.id == "lab_sort_parts" and t.sim_script is None
    listed = {x.id: x for x in SqliteStudioRepository(paths).list_tasks()}
    assert listed["lab_sort_parts"].name == "Phân loại linh kiện" and listed["lab_sort_parts"].robot_id == "yellowarm"
    result, _ = upload(svc, dataset_zip(tmp), task_id="lab_sort_parts")
    assert SqliteStudioRepository(paths).get_dataset(result.id).task_id == "lab_sort_parts"


def test_task_rules(env):
    paths, _, tasks, _, _ = env
    with pytest.raises(StudioConflictError):
        tasks.create(TaskCreateRequest(id="dual_orca_pick", name="Trùng", robot_id="yellowarm"))
    with pytest.raises(StudioInvalidError, match="robot"):
        tasks.create(TaskCreateRequest(id="lab_task", name="Tác vụ", robot_id="no_robot"))
    tasks.create(TaskCreateRequest(id="lab_task", name="Tác vụ", robot_id="yellowarm"))
    with pytest.raises(StudioConflictError):
        tasks.create(TaskCreateRequest(id="lab_task", name="Lần hai", robot_id="yellowarm"))
    # File hỏng / file cố đè tác vụ có sẵn bị bỏ qua, không làm hỏng chỉ mục
    (paths.data_root / "tasks" / "broken.json").write_text("{", encoding="utf-8")
    (paths.data_root / "tasks" / "dual_orca_shop.json").write_text(
        json.dumps({"id": "dual_orca_shop", "name": "Đè"}), encoding="utf-8")
    assert set(load_user_tasks(paths.data_root)) == {"lab_task"}


# ------------------------------------------------------------------------------------------------ qua route
def test_routes_create_task_upload_dataset_and_claim_owner(env):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.api.dataset_upload_routes import router
    from src.api.deps import get_access_guard, get_dataset_uploader, get_identity, get_task_creator
    from src.models.auth import Identity
    from src.services.access_service import AccessService

    _, _, tasks, svc, tmp = env
    access = AccessService(tmp / "access.db")
    app = FastAPI()
    app.include_router(router, prefix="/api")
    app.dependency_overrides[get_dataset_uploader] = lambda: svc
    app.dependency_overrides[get_task_creator] = lambda: tasks
    app.dependency_overrides[get_access_guard] = lambda: access
    me = Identity(mode="cloudflare", email="dat@lab.vn", role="engineer", admin=True)  # chỉ admin thêm tác vụ (ADR-023)
    app.dependency_overrides[get_identity] = lambda: me
    c = TestClient(app)

    t = c.post("/api/tasks", json={"id": "lab_route_task", "name": "Tác vụ qua route", "robot_id": "yellowarm"})
    assert t.status_code == 201, t.text
    assert access.describe(me, "task", "lab_route_task").owner == "dat@lab.vn"
    assert c.post("/api/tasks", json={"id": "lab_route_task", "name": "Lại", "robot_id": "yellowarm"}).status_code == 409

    q = {"id": "route_set", "task_id": "lab_route_task", "split": "train", "synthetic": "true"}
    r = c.post("/api/datasets/upload", params=q, content=dataset_zip(tmp).read_bytes(),
               headers={"Content-Type": "application/zip"})
    assert r.status_code == 201, r.text
    assert r.json()["task_id"] == "lab_route_task" and access.describe(me, "dataset", "route_set").owner == "dat@lab.vn"
    no_ok = c.post("/api/datasets/upload", params={**q, "id": "other", "synthetic": "false"},
                   content=dataset_zip(tmp / "b").read_bytes(), headers={"Content-Type": "application/zip"})
    assert no_ok.status_code == 400 and "tổng hợp" in no_ok.json()["detail"]
    assert c.post("/api/datasets/upload", params={**q, "id": "empty"}, content=b"").status_code == 400


def test_access_summary_lists_owner_and_last_change(tmp_path):
    """Cột "Người tạo" / "Lần cập nhật cuối": chủ từ bảng ownership, lần ghi thành công gần nhất từ nhật ký."""
    from src.models.auth import Identity
    from src.services.access_service import AccessService

    access = AccessService(tmp_path / "access.db")
    me = Identity(mode="cloudflare", email="khoa@lab.vn", role="engineer")
    access.claim(me, "robot", "arm_a")
    access.record(actor="khoa@lab.vn", action="PATCH /api/robots/arm_a", outcome="ok", method="PATCH",
                  kind="robot", target="arm_a")
    access.record(actor="khoa@lab.vn", action="GET /api/robots/arm_a", outcome="ok", method="GET",
                  kind="robot", target="arm_a")  # đọc không phải thay đổi
    access.record(actor="x@lab.vn", action="PATCH /api/robots/builtin", outcome="denied", method="PATCH",
                  kind="robot", target="builtin")  # bị từ chối không phải thay đổi
    rows = {r.id: r for r in access.summary("robot")}
    assert set(rows) == {"arm_a"}
    assert rows["arm_a"].owner == "khoa@lab.vn" and rows["arm_a"].created and rows["arm_a"].last_change
    assert access.summary("dataset") == []
