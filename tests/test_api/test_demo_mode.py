"""Bản demo (`DEMO_MODE=true`): thêm tác vụ, sinh dataset, tải dataset lên bị chặn 403 trước khi chạm service;
`/api/features` báo cho giao diện."""

import pytest
from fastapi.testclient import TestClient

from src.config import get_settings
from src.main import app
from src.models.auth import DEMO_DISABLED, DEMO_HEAVY

client = TestClient(app)

@pytest.fixture(autouse=True)
def fresh_settings():
    """`get_settings` được cache: đọc lại env sau mỗi `monkeypatch.setenv`, trả về như cũ sau test."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def demo(monkeypatch, on: bool) -> None:
    monkeypatch.setenv("DEMO_MODE", "true" if on else "false")
    get_settings.cache_clear()


BLOCKED = [
    ("/api/tasks", {"json": {"id": "demo_task", "name": "Demo", "robot_id": "so101"}}),
    ("/api/jobs/generate", {"json": {"task_id": "dual_orca_shop", "set_name": "x", "clean": 1, "dart": 0}}),
    ("/api/datasets/upload?id=demo_ds&task_id=t&synthetic=true", {"content": b"PK"}),
    ("/api/jobs/eval", {"json": {"model_id": "m", "task_id": "dual_orca_shop"}}),  # đánh giá độ bền: nhiều GPU-giờ
    ("/api/imports/inspect", {"json": {"kind": "dataset", "repo": "lab/ds"}}),  # đọc kho bằng token của app
    ("/api/imports", {"json": {"kind": "dataset", "repo": "lab/ds", "commit": "0" * 40}}),
]


@pytest.mark.parametrize(("path", "kwargs"), BLOCKED)
def test_demo_blocks_creation(monkeypatch, path, kwargs):
    demo(monkeypatch, True)
    r = client.post(path, **kwargs)
    assert r.status_code == 403
    assert r.json()["detail"] == DEMO_DISABLED


def test_features_reports_demo_and_its_limits(monkeypatch):
    demo(monkeypatch, True)
    monkeypatch.setenv("DEMO_GPU_MINUTES", "15")
    get_settings.cache_clear()
    assert client.get("/api/features").json() == {
        "demo": True, "auth_mode": get_settings().auth_mode, "gpu_minutes": 15, "max_gpu_jobs": 5,
        "max_train_steps": 2000, "max_train_batch": 8}
    demo(monkeypatch, False)
    assert client.get("/api/features").json() == {
        "demo": False, "auth_mode": get_settings().auth_mode, "gpu_minutes": None, "max_gpu_jobs": None,
        "max_train_steps": None, "max_train_batch": None}


@pytest.mark.parametrize("over", [{"steps": 2001}, {"batch_size": 16}])
def test_demo_blocks_heavy_training(monkeypatch, over):
    demo(monkeypatch, True)
    body = {"dataset_id": "d", "model_type": "act", "steps": 2000, "batch_size": 8, "run_name": "demo_run", **over}
    r = client.post("/api/jobs/train", json=body)
    assert r.status_code == 403 and r.json()["detail"].startswith(DEMO_HEAVY)


def test_demo_blocks_heavy_test_flow_but_not_light(monkeypatch):
    demo(monkeypatch, True)
    flows = {f["id"]: f for f in client.get("/api/test-flows").json()} if client.get("/api/test-flows").status_code == 200 else {}
    from src.models.check_flow import BUILTIN_TEST_FLOWS

    assert BUILTIN_TEST_FLOWS["quick"].light and not BUILTIN_TEST_FLOWS["standard"].light
    if not flows:
        pytest.skip("máy test không có dịch vụ kiểm (thiếu DB)")
    r = client.post("/api/checks", json={"model_id": "m", "task_id": "dual_orca_shop", "test_flow_id": "standard"})
    assert r.status_code == 403 and r.json()["detail"].startswith(DEMO_HEAVY)
    r = client.post("/api/checks", json={"model_id": "m", "task_id": "dual_orca_shop", "test_flow_id": "quick"})
    assert r.json().get("detail", "") != DEMO_HEAVY


def test_not_demo_lets_requests_through(monkeypatch):
    demo(monkeypatch, False)
    r = client.post("/api/tasks", json={"id": "x"})  # thiếu field: tới validation, không phải chặn demo
    assert r.status_code != 403 or r.json().get("detail") != DEMO_DISABLED


def test_demo_caps_active_gpu_jobs(tmp_path):
    from src.models.training import StudioConflictError
    from src.services.studio_indexer import StudioIndex
    from src.services.studio_jobs import StudioJobs
    from tests.studio_sample import make_db, make_sample_tree

    tree = make_sample_tree(tmp_path / "sample")
    db = make_db(tmp_path / "studio.db")
    paths = tree.paths(db)
    jobs = StudioJobs(paths, StudioIndex(paths), max_gpu_jobs=5)
    jobs.ensure_started = lambda: None  # không cần chạy worker thật trong unit test
    try:
        for i in range(5):
            jobs.submit("eval", f"job-{i}", ["echo", str(i)], {}, gpu=True)
        with pytest.raises(StudioConflictError, match="tối đa 5 job GPU"):
            jobs.submit("eval", "job-5", ["echo", "5"], {}, gpu=True)
        # Job không dùng GPU vẫn được phép gửi
        assert jobs.submit("check", "cpu-job", ["echo", "cpu"], {}, gpu=False) > 0
    finally:
        jobs.stop()
