"""Route Training app (ADR-012): thay repository qua DI, không cần studio.db thật."""

import json
import sqlite3
import sys
import time
from pathlib import Path

import pytest
from fastapi import FastAPI

from src.api.deps import (
    get_dataset_repository,
    get_episode_reader,
    get_job_log_reader,
    get_job_runner,
    get_loss_curve_reader,
    get_studio_indexer,
    get_studio_manager,
    get_studio_reader,
)
from src.main import app, start_job_worker, wire_training
from src.models.training import (
    DatasetDetail,
    DatasetSummary,
    DesignDir,
    EpisodeDetail,
    EpisodeList,
    EpisodeSeries,
    EvalCompare,
    EvalRun,
    JobDetail,
    JobLog,
    JobSummary,
    LossCurve,
    ModelDetail,
    ModelForRun,
    ModelSummary,
    Overview,
    ReindexResult,
    RobotAssets,
    RobotBody,
    RobotDetail,
    RobotFull,
    RobotSummary,
    RunDetail,
    StudioConflictError,
    StudioIncompatibleError,
    StudioInvalidError,
    StudioUnavailableError,
    TaskSummary,
    TrainRun,
)
from src.services.studio_db import StudioPaths
from src.services.studio_indexer import StudioIndex
from src.services.studio_jobs import StudioJobs, launch_process
from tests.studio_sample import make_db, make_sample_tree


class FakeDatasetRepository:
    def __init__(self):
        self.calls: list[dict] = []

    def list_datasets(self, robot=None, task=None, include_old=True):
        self.calls.append({"robot": robot, "task": task, "include_old": include_old})
        return [DatasetSummary(id="arm_pick_v1", robot_id="yellowarm", episodes=50, cameras=["front"])]

    def get_dataset(self, dataset_id):
        if dataset_id != "arm_pick_v1":
            return None
        return DatasetDetail(id="arm_pick_v1", stats={"action": {}}, trained_runs=[])


@pytest.fixture
def fake_repo():
    repo = FakeDatasetRepository()
    app.dependency_overrides[get_dataset_repository] = lambda: repo
    yield repo
    app.dependency_overrides.pop(get_dataset_repository, None)


@pytest.mark.asyncio
async def test_list_datasets_passes_filters(client, fake_repo):
    response = await client.get("/api/datasets", params={"robot": "yellowarm", "include_old": "false"})
    assert response.status_code == 200
    assert response.json()[0]["id"] == "arm_pick_v1"
    assert fake_repo.calls == [{"robot": "yellowarm", "task": None, "include_old": False}]


@pytest.mark.asyncio
async def test_list_hides_heavy_fields(client, fake_repo):
    """Như route gốc: danh sách không trả feature_names, stats."""
    item = (await client.get("/api/datasets")).json()[0]
    assert "stats" not in item and "feature_names" not in item


@pytest.mark.asyncio
async def test_dataset_detail_and_404(client, fake_repo):
    ok = await client.get("/api/datasets/arm_pick_v1")
    assert ok.status_code == 200
    assert ok.json()["stats"] == {"action": {}}
    missing = await client.get("/api/datasets/nope")
    assert missing.status_code == 404
    assert missing.json()["detail"] == "dataset not found"


@pytest.mark.asyncio
async def test_missing_index_returns_503_with_fix(client, tmp_path):
    """Chưa có DB riêng: 503 nói chưa có chỉ mục, nêu STUDIO_DB_PATH, không phải 500."""
    from src.services.studio_repository import SqliteStudioRepository

    repo = SqliteStudioRepository(StudioPaths(db=tmp_path / "absent.db"))
    app.dependency_overrides[get_dataset_repository] = lambda: repo
    try:
        response = await client.get("/api/datasets")
    finally:
        app.dependency_overrides.pop(get_dataset_repository, None)
    assert response.status_code == 503
    assert "STUDIO_DB_PATH" in response.json()["detail"]


# ============================================================================ US1: 20 route đọc còn lại (tasks T018)
_ASSETS = {"assets": RobotAssets(), "assets_complete": False, "missing_assets": ["urdf", "usd"]}


class FakeStudioReader:
    """Service giả: ghi lại tham số; id "nope" / 99 → None; `down=True` → như chưa có DB."""

    def __init__(self, down: bool = False):
        self.down = down
        self.calls: list[tuple] = []

    def _hit(self, name, *args):
        self.calls.append((name, *args))
        if self.down:
            raise StudioUnavailableError("Chưa có chỉ mục: không thấy x.db (STUDIO_DB_PATH).")

    def overview(self):
        self._hit("overview")
        return Overview(indexed_at="t", counts={"dataset": 1}, root="/data", can_train=False)

    def list_robots(self, include_hidden=False):
        self._hit("list_robots", include_hidden)
        return [RobotSummary(id="yellowarm", n_datasets=1, n_models=0, **_ASSETS)]

    def get_robot(self, robot_id):
        self._hit("get_robot", robot_id)
        return None if robot_id == "nope" else RobotDetail(robot=RobotFull(id=robot_id, **_ASSETS))

    def list_tasks(self):
        self._hit("list_tasks")
        return [TaskSummary(id="t", n_datasets=0, n_evals=0)]

    def list_runs(self):
        self._hit("list_runs")
        return [TrainRun(id="r", finished=True)]

    def get_run(self, run_id):
        self._hit("get_run", run_id)
        return None if run_id == "nope" else RunDetail(id=run_id)

    def list_models(self, robot=None, only_final=False, include_hidden=False):
        self._hit("list_models", robot, only_final, include_hidden)
        return [ModelSummary(id="r/1", n_evals=0)]

    def get_model(self, model_id):
        self._hit("get_model", model_id)
        return None if model_id == "nope" else ModelDetail(model=ModelForRun(id=model_id))

    def list_evals(self, kind=None, model=None, task=None, level=None, split=None):
        self._hit("list_evals", kind, model, task, level, split)
        return [EvalRun(tag="e")]

    def compare_evals(self, task="humanoid_pallet", level=None, kind="eval"):
        self._hit("compare_evals", task, level, kind)
        return EvalCompare(task=task, kind=kind)

    def list_jobs(self):
        self._hit("list_jobs")
        return [JobSummary(id=1)]

    def get_job(self, job_id):
        self._hit("get_job", job_id)
        return None if job_id == 99 else JobDetail(id=job_id, command=["python"])

    def design_dirs(self):
        self._hit("design_dirs")
        return [DesignDir(dir="yellowarm")]


class FakeEpisodes:
    def __init__(self, video: Path | None = None):
        self.video = video
        self.calls: list[tuple] = []

    def list_episodes(self, dataset_id, offset, limit, q):
        self.calls.append(("list", dataset_id, offset, limit, q))
        return None if dataset_id == "nope" else EpisodeList(total=0, offset=offset)

    def episode_detail(self, dataset_id, episode):
        return None if episode == 9 else EpisodeDetail(dataset=dataset_id, episode=episode, has_data=True)

    def series(self, dataset_id, episode):
        return None if episode == 9 else EpisodeSeries(frames=[0], state=[[0.0]], action=[[1.0]])

    def video_path(self, dataset_id, camera, chunk, file):
        return self.video if camera == "camera1" else None


class FakeLogs:
    def loss_curve(self, run_id):
        return LossCurve(run=run_id, points=[(1, 0.5)])

    def tail_log(self, job_id, tail):
        return JobLog(lines=[f"job {job_id} tail {tail}"])


@pytest.fixture
def studio_fakes(tmp_path):
    video = tmp_path / "file-000.mp4"
    video.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    reader, episodes, logs = FakeStudioReader(), FakeEpisodes(video), FakeLogs()
    overrides = {
        get_studio_reader: lambda: reader,
        get_episode_reader: lambda: episodes,
        get_loss_curve_reader: lambda: logs,
        get_job_log_reader: lambda: logs,
    }
    app.dependency_overrides.update(overrides)
    yield reader, episodes
    for dep in overrides:
        app.dependency_overrides.pop(dep, None)


async def test_health_needs_no_db(client):
    response = await client.get("/api/health")
    assert response.status_code == 200 and response.json() == {"ok": True}


@pytest.mark.parametrize(
    ("url", "call"),
    [
        ("/api/overview", ("overview",)),
        ("/api/robots?include_hidden=true", ("list_robots", True)),
        ("/api/design/dirs", ("design_dirs",)),
        ("/api/robots/yellowarm", ("get_robot", "yellowarm")),
        ("/api/tasks", ("list_tasks",)),
        ("/api/runs", ("list_runs",)),
        ("/api/runs/r", ("get_run", "r")),
        ("/api/models?robot=yellowarm&only_final=true", ("list_models", "yellowarm", True, False)),
        ("/api/model-detail?id=r/1", ("get_model", "r/1")),
        ("/api/evals?kind=eval&level=1", ("list_evals", "eval", None, None, 1, None)),
        ("/api/eval/compare", ("compare_evals", "humanoid_pallet", None, "eval")),
        ("/api/eval/compare?task=t&level=2&kind=demo", ("compare_evals", "t", 2, "demo")),
        ("/api/jobs", ("list_jobs",)),
        ("/api/jobs/1", ("get_job", 1)),
    ],
)
async def test_read_routes_pass_parameters(client, studio_fakes, url, call):
    reader, _ = studio_fakes
    response = await client.get(url)
    assert response.status_code == 200, response.text
    assert reader.calls == [call]


@pytest.mark.parametrize(
    ("url", "detail"),
    [
        ("/api/robots/nope", "robot not found"),
        ("/api/runs/nope", "run not found"),
        ("/api/model-detail?id=nope", "model not found"),
        ("/api/jobs/99", "job not found"),
        ("/api/datasets/nope/episodes", "dataset not found"),
        ("/api/datasets/d/episodes/9", "episode not found"),
        ("/api/datasets/d/episodes/9/series", "episode not found"),
        ("/api/media/d/cameraX/0/0", "video not found"),
    ],
)
async def test_read_routes_404_detail_like_old_backend(client, studio_fakes, url, detail):
    response = await client.get(url)
    assert response.status_code == 404 and response.json()["detail"] == detail


@pytest.mark.parametrize(
    "url",
    ["/api/overview", "/api/robots", "/api/robots/x", "/api/tasks", "/api/runs", "/api/models", "/api/evals", "/api/jobs"],
)
async def test_db_routes_return_503_when_index_missing(client, url):
    reader = FakeStudioReader(down=True)
    app.dependency_overrides[get_studio_reader] = lambda: reader
    try:
        response = await client.get(url)
    finally:
        app.dependency_overrides.pop(get_studio_reader, None)
    assert response.status_code == 503 and "STUDIO_DB_PATH" in response.json()["detail"]


async def test_db_free_routes_work_without_db(client, tmp_path):
    """FR-014: health, design dirs, loss, job log không trả 503 chỉ vì thiếu DB."""
    (tmp_path / "assets" / "design" / "arm").mkdir(parents=True)
    previous = app.state.studio_paths
    wire_training(app, StudioPaths(data_root=tmp_path / "data", assets_root=tmp_path / "assets"))  # không có DB
    try:
        for url in ("/api/health", "/api/design/dirs", "/api/runs/r/loss", "/api/jobs/1/log"):
            response = await client.get(url)
            assert response.status_code == 200, (url, response.text)
        assert (await client.get("/api/robots")).status_code == 503
    finally:
        wire_training(app, previous)


async def test_query_limits_like_old_backend(client, studio_fakes):
    assert (await client.get("/api/datasets/d/episodes?limit=201")).status_code == 422
    assert (await client.get("/api/datasets/d/episodes?offset=-1")).status_code == 422
    assert (await client.get("/api/jobs/1/log?tail=501")).status_code == 422
    assert (await client.get("/api/model-detail")).status_code == 422


async def test_episode_routes_and_defaults(client, studio_fakes):
    _, episodes = studio_fakes
    assert (await client.get("/api/datasets/d/episodes")).status_code == 200
    assert episodes.calls == [("list", "d", 0, 50, None)]
    detail = await client.get("/api/datasets/d/episodes/1")
    assert detail.status_code == 200 and detail.json()["has_data"] is True
    series = await client.get("/api/datasets/d/episodes/1/series")
    assert series.json() == {"frames": [0], "state": [[0.0]], "action": [[1.0]]}


async def test_media_serves_mp4(client, studio_fakes):
    response = await client.get("/api/media/d/camera1/0/0")
    assert response.status_code == 200
    assert response.headers["content-type"] == "video/mp4"
    assert response.content.startswith(b"\x00\x00\x00\x18ftyp")


async def test_loss_and_log_routes(client, studio_fakes):
    assert (await client.get("/api/runs/r/loss")).json() == {"run": "r", "points": [[1, 0.5]]}
    assert (await client.get("/api/jobs/3/log?tail=5")).json() == {"lines": ["job 3 tail 5"]}
    assert (await client.get("/api/jobs/3/log")).json() == {"lines": ["job 3 tail 80"]}


# ============================================================================ DB có file nhưng không dùng được → 503
async def _get_with_db(client, db, url="/api/datasets"):
    previous = app.state.studio_paths
    wire_training(app, StudioPaths(db=db))
    try:
        return await client.get(url)
    finally:
        wire_training(app, previous)


async def test_corrupt_db_returns_503_not_500(client, tmp_path, caplog):
    db = tmp_path / "bad.db"
    db.write_bytes(b"not a sqlite file " * 40)
    with caplog.at_level("WARNING", logger="studio"):
        response = await _get_with_db(client, db)
    assert response.status_code == 503
    detail = response.json()["detail"]
    assert "STUDIO_DB_PATH_CORRUPT" in detail and str(tmp_path) not in detail  # người dùng: chỉ mã lỗi
    assert "bị hỏng hoặc không phải file SQLite" in caplog.text and str(db) in caplog.text  # host: lý do + đường dẫn
    assert db.read_bytes() == b"not a sqlite file " * 40


async def test_db_without_schema_returns_503_not_500(client, tmp_path, caplog):
    import sqlite3

    db = tmp_path / "other.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE x (a)")
    con.commit()
    con.close()
    for url in ("/api/datasets", "/api/robots", "/api/overview", "/api/datasets/d/episodes"):
        with caplog.at_level("WARNING", logger="studio"):
            response = await _get_with_db(client, db, url)
        assert response.status_code == 503, url
        detail = response.json()["detail"]
        assert "STUDIO_DB_PATH_BAD_SCHEMA" in detail and "thiếu bảng" not in detail and str(db) not in detail
    assert "thiếu bảng" in caplog.text and str(db) in caplog.text  # lý do chỉ ở log của host


async def test_valid_empty_db_returns_empty_list(client, tmp_path):
    from tests.studio_sample import make_db

    response = await _get_with_db(client, make_db(tmp_path / "empty.db"))
    assert response.status_code == 200 and response.json() == []


# ============================================================================ US2: 10 route ghi #23–32 (tasks T030)
class FakeManager:
    """Ghi lại tham số; id "nope" → None; id "bad" → Invalid; id "dup" → Conflict; ref "x" → không tương thích."""

    def __init__(self):
        self.calls: list[tuple] = []

    def _check(self, rid):
        if rid == "bad":
            raise StudioInvalidError("id gồm chữ thường, số, _ hoặc - (2–41 ký tự)")
        if rid == "dup":
            raise StudioConflictError("robot 'dup' đã tồn tại")
        return None if rid == "nope" else rid

    def create_robot(self, data):
        self.calls.append(("create_robot", data))
        return self._check(data.get("id"))

    def update_robot(self, robot_id, patch):
        self.calls.append(("update_robot", robot_id, patch))
        return self._check(robot_id)

    def delete_robot(self, robot_id):
        self.calls.append(("delete_robot", robot_id))
        return None if robot_id == "nope" else "hidden"

    def restore_robot(self, robot_id):
        return None if robot_id == "nope" else robot_id

    def assign(self, robot_id, slot, ref_id, note):
        self.calls.append(("assign", robot_id, slot, ref_id, note))
        if slot not in ("dataset", "model"):
            raise StudioInvalidError("slot phải là 'dataset' hoặc 'model'")
        if ref_id == "x":
            raise StudioIncompatibleError(["state 16-D ≠ robot 8-D"])
        return None if robot_id == "nope" else True

    def register_model(self, data):
        self.calls.append(("register_model", data))
        return "custom/" + self._check(data.get("name"))

    def update_model(self, model_id, patch):
        self.calls.append(("update_model", model_id, patch))
        return None if model_id == "nope" else model_id

    def delete_model(self, model_id):
        return None if model_id == "nope" else "removed"

    def restore_model(self, model_id):
        return None if model_id == "nope" else model_id


class FakeIndexer:
    def __init__(self, down=False):
        self.down = down

    def reindex(self):
        if self.down:
            raise StudioUnavailableError("Chưa có chỉ mục: không thấy x.db (STUDIO_DB_PATH).")
        return ReindexResult(seconds=0.1, counts={"robot": 1})


@pytest.fixture
def manager():
    fake = FakeManager()
    app.dependency_overrides[get_studio_manager] = lambda: fake
    app.dependency_overrides[get_studio_indexer] = lambda: FakeIndexer()
    yield fake
    app.dependency_overrides.pop(get_studio_manager, None)
    app.dependency_overrides.pop(get_studio_indexer, None)


async def test_reindex_route_and_503(client, manager):
    assert (await client.post("/api/reindex")).json() == {"seconds": 0.1, "counts": {"robot": 1}}
    app.dependency_overrides[get_studio_indexer] = lambda: FakeIndexer(down=True)
    response = await client.post("/api/reindex")
    assert response.status_code == 503 and "STUDIO_DB_PATH" in response.json()["detail"]


async def test_robot_create_full_body_and_errors(client, manager):
    ok = await client.post("/api/robots", json={"id": "arm", "name": "A"})
    assert ok.status_code == 200 and ok.json() == {"id": "arm"}
    assert manager.calls[0][1]["usd_ros"] is None and set(manager.calls[0][1]) == set(RobotBody.model_fields)
    bad = await client.post("/api/robots", json={"id": "bad"})
    assert bad.status_code == 400 and bad.json()["detail"] == "id gồm chữ thường, số, _ hoặc - (2–41 ký tự)"
    dup = await client.post("/api/robots", json={"id": "dup"})
    assert dup.status_code == 409 and dup.json()["detail"] == "robot 'dup' đã tồn tại"


async def test_robot_update_sends_only_fields_set(client, manager):
    response = await client.put("/api/robots/arm", json={"notes": "x", "usd_ros": None, "id": "khác"})
    assert response.status_code == 200 and response.json() == {"id": "arm"}
    assert manager.calls == [("update_robot", "arm", {"notes": "x", "usd_ros": None})]
    missing = await client.put("/api/robots/nope", json={"name": "x"})
    assert missing.status_code == 404 and missing.json()["detail"] == "robot not found"


async def test_robot_delete_restore(client, manager):
    deleted = await client.delete("/api/robots/arm")
    assert deleted.json() == {
        "result": "hidden",
        "note": "Chỉ bỏ khỏi studio; file URDF/USD/CAD trong design/ không bị xoá.",
    }
    assert (await client.delete("/api/robots/nope")).json()["detail"] == "robot not found"
    assert (await client.post("/api/robots/arm/restore")).json() == {"id": "arm"}
    restore = await client.post("/api/robots/nope/restore")
    assert restore.status_code == 404 and restore.json()["detail"] == "robot không ở trạng thái đã xoá"


async def test_assign_route_errors_like_old_backend(client, manager):
    ok = await client.post("/api/robots/arm/assign", json={"slot": "model", "ref_id": "m", "note": "n"})
    assert ok.json() == {"ok": True} and manager.calls[-1] == ("assign", "arm", "model", "m", "n")
    slot = await client.post("/api/robots/arm/assign", json={"slot": "policy", "ref_id": "m"})
    assert slot.status_code == 400 and slot.json()["detail"] == "slot phải là 'dataset' hoặc 'model'"
    bad = await client.post("/api/robots/arm/assign", json={"slot": "model", "ref_id": "x"})
    assert bad.status_code == 409
    assert bad.json()["detail"] == {"message": "Không tương thích", "problems": ["state 16-D ≠ robot 8-D"]}
    missing = await client.post("/api/robots/nope/assign", json={"slot": "model", "ref_id": None})
    assert missing.status_code == 404 and missing.json()["detail"] == "robot not found"
    assert (await client.post("/api/robots/arm/assign", json={"slot": "model"})).status_code == 422


async def test_model_routes(client, manager):
    assert (await client.post("/api/models", json={"name": "m1", "path": "p"})).json() == {"id": "custom/m1"}
    dup = await client.post("/api/models", json={"name": "dup", "path": "p"})
    assert dup.status_code == 409
    edit = await client.put("/api/model-edit", params={"id": "r/1"}, json={"notes": "x"})
    assert edit.json() == {"id": "r/1"} and manager.calls[-1] == ("update_model", "r/1", {"notes": "x"})
    assert (await client.put("/api/model-edit", params={"id": "nope"}, json={})).json()["detail"] == "model not found"
    deleted = await client.delete("/api/model-edit", params={"id": "custom/m1"})
    assert deleted.json() == {"result": "removed", "note": "Chỉ bỏ khỏi studio; checkpoint trên đĩa không bị xoá."}
    assert (await client.delete("/api/model-edit", params={"id": "nope"})).json()["detail"] == "model not found"
    assert (await client.post("/api/model-restore", params={"id": "r/1"})).json() == {"id": "r/1"}
    restore = await client.post("/api/model-restore", params={"id": "nope"})
    assert restore.status_code == 404 and restore.json()["detail"] == "model không ở trạng thái đã xoá"


async def test_write_routes_503_on_unusable_db(client, tmp_path):
    """Endpoint ghi cũng trả 503 (không 500) khi DB hỏng; file không bị sửa (FR-014a)."""
    db = tmp_path / "bad.db"
    db.write_bytes(b"not a sqlite file " * 40)
    previous = app.state.studio_paths
    wire_training(app, StudioPaths(db=db, data_root=tmp_path, assets_root=tmp_path))
    try:
        for method, url, body in (
            ("POST", "/api/reindex", None),
            ("PUT", "/api/robots/yellowarm", {"notes": "x"}),
            ("POST", "/api/robots/yellowarm/assign", {"slot": "model", "ref_id": None}),
            ("DELETE", "/api/model-edit?id=x", None),
        ):
            response = await client.request(method, url, **({"json": body} if body else {}))
            assert response.status_code == 503, (url, response.text)
            assert "STUDIO_DB_PATH" in response.json()["detail"]
    finally:
        wire_training(app, previous)
    assert db.read_bytes() == b"not a sqlite file " * 40


# ============================================================================ US3: route job #33–34 (tasks T039)
class FakeJobRunner:
    """run "bad" → 400; run "dup" → 409; run "down" → 503; job 404 → None."""

    def __init__(self):
        self.calls: list[tuple] = []

    def submit_train(self, dataset_id, model_type, steps, batch_size, run_name):
        self.calls.append(("submit_train", dataset_id, model_type, steps, batch_size, run_name))
        if run_name == "bad":
            raise StudioInvalidError("tên run phải gồm chữ/số/_/- (3–60 ký tự)")
        if run_name == "dup":
            raise StudioConflictError("đã có job train 'dup' đang chờ/chạy (#7)")
        if run_name == "down":
            raise StudioUnavailableError("Chưa có chỉ mục: không thấy x.db (STUDIO_DB_PATH).")
        return 12

    def cancel(self, job_id):
        return {1: "cancelled", 2: "cancelling", 3: "succeeded"}.get(job_id)


@pytest.fixture
def job_runner():
    fake = FakeJobRunner()
    app.dependency_overrides[get_job_runner] = lambda: fake
    yield fake
    app.dependency_overrides.pop(get_job_runner, None)


async def test_train_route_defaults_and_errors(client, job_runner):
    ok = await client.post("/api/jobs/train", json={"dataset_id": "d", "run_name": "run1"})
    assert ok.status_code == 200 and ok.json() == {"id": 12}
    assert job_runner.calls == [("submit_train", "d", "act", 100, 8, "run1")]  # mặc định như TrainJobRequest cũ
    bad = await client.post("/api/jobs/train", json={"dataset_id": "d", "run_name": "bad"})
    assert bad.status_code == 400 and bad.json()["detail"] == "tên run phải gồm chữ/số/_/- (3–60 ký tự)"
    dup = await client.post("/api/jobs/train", json={"dataset_id": "d", "run_name": "dup"})
    assert dup.status_code == 409 and dup.json()["detail"] == "đã có job train 'dup' đang chờ/chạy (#7)"
    down = await client.post("/api/jobs/train", json={"dataset_id": "d", "run_name": "down"})
    assert down.status_code == 503 and "STUDIO_DB_PATH" in down.json()["detail"]
    assert (await client.post("/api/jobs/train", json={"dataset_id": "d"})).status_code == 422


async def test_cancel_route(client, job_runner):
    assert (await client.post("/api/jobs/1/cancel")).json() == {"status": "cancelled"}
    assert (await client.post("/api/jobs/2/cancel")).json() == {"status": "cancelling"}
    assert (await client.post("/api/jobs/3/cancel")).json() == {"status": "succeeded"}
    missing = await client.post("/api/jobs/404/cancel")
    assert missing.status_code == 404 and missing.json()["detail"] == "job not found"


def test_lifespan_starts_worker_only_with_db(tmp_path):
    """T044: không có DB → không khởi động, không tạo file; DB hỏng → app vẫn lên; có DB → khởi động một lần."""
    target = FastAPI()
    absent = tmp_path / "absent.db"
    wire_training(target, StudioPaths(db=absent, data_root=tmp_path, assets_root=tmp_path))
    assert start_job_worker(target) is False and not absent.exists() and not target.state.job_runner.started
    bad = tmp_path / "bad.db"
    bad.write_bytes(b"not a sqlite file " * 40)
    wire_training(target, StudioPaths(db=bad, data_root=tmp_path, assets_root=tmp_path))
    assert start_job_worker(target) is False and bad.read_bytes() == b"not a sqlite file " * 40
    db = make_db(tmp_path / "ok.db")
    wire_training(target, StudioPaths(db=db, data_root=tmp_path, assets_root=tmp_path))
    runner = target.state.job_runner
    try:
        assert start_job_worker(target) is True and runner.started
        thread = runner._thread
        assert start_job_worker(target) is True and runner._thread is thread
    finally:
        runner.stop()


async def test_train_route_db_prepared_after_startup(client, tmp_path):
    """US3 kịch bản 6 qua HTTP: chưa có DB → 503, không có job; chuẩn bị DB → nhận job, không khởi động lại.

    Từ 4d75bc0, `POST /api/jobs/train` luôn giao job cho GPU Runner (`target` chỉ nhận "runner" / "colab"): job nằm chờ
    runner nhận, worker local không chạy nó. Phần "chạy tới cuối không khởi động lại" của worker local kiểm ở
    `tests/test_services/test_studio_jobs.py::test_db_prepared_after_startup_runs_job_without_restart`."""
    tree = make_sample_tree(tmp_path / "sample")
    py = tmp_path / "python"
    py.write_text("")
    db = tmp_path / "later.db"
    paths = tree.paths(db, train_python=py)
    previous = app.state.studio_paths

    def fake(cmd, cwd, env, out):  # tiến trình giả thay lệnh train
        return launch_process([sys.executable, "-c", "print('step:1 smpl:1 ep:1 epch:1 loss:0.5')"], cwd, env, out)

    wire_training(app, paths)
    runner = StudioJobs(paths, StudioIndex(paths), launcher=fake, gpu_probe=lambda: None)
    app.state.job_runner = runner
    body = {"dataset_id": "yellowarm_pallet_l1", "run_name": "late_run", "steps": 2}
    try:
        early = await client.post("/api/jobs/train", json=body)
        assert early.status_code == 503 and "STUDIO_DB_PATH" in early.json()["detail"] and not db.exists()
        make_db(db)
        StudioIndex(paths).reindex()
        ok = await client.post("/api/jobs/train", json=body)
        assert ok.status_code == 200
        jid = ok.json()["id"]
        time.sleep(0.5)  # worker local (nếu có chạy) đủ thời gian để nhận nhầm job của runner
        con = sqlite3.connect(db)
        status, params = con.execute("SELECT status, params FROM job WHERE id=?", (jid,)).fetchone()
        con.close()
        assert status == "queued" and json.loads(params)["target"] == "runner"
        assert (await client.get(f"/api/jobs/{jid}")).json()["status"] == "queued"
    finally:
        runner.stop()
        wire_training(app, previous)


async def test_train_route_503_on_unusable_db(client, tmp_path):
    """DB hỏng: 503 (không 500), không ghi job, file giữ nguyên (FR-014a); không khởi động worker."""
    db = tmp_path / "bad.db"
    db.write_bytes(b"not a sqlite file " * 40)
    py = tmp_path / "python"
    py.write_text("")
    previous = app.state.studio_paths
    wire_training(app, StudioPaths(db=db, data_root=tmp_path, assets_root=tmp_path, train_python=py))
    try:
        r = await client.post("/api/jobs/train", json={"dataset_id": "d", "run_name": "run1"})
        assert r.status_code == 503 and "STUDIO_DB_PATH" in r.json()["detail"]
        c = await client.post("/api/jobs/1/cancel")
        assert c.status_code == 503
        assert not app.state.job_runner.started
    finally:
        wire_training(app, previous)
    assert db.read_bytes() == b"not a sqlite file " * 40


# ============================================================================ 503: người dùng thấy mã lỗi, host đọc log
async def test_503_shows_only_code_to_user_and_logs_details_for_host(client, tmp_path, caplog, monkeypatch):
    """Chốt 17/11 (src/STUDIO_DB.md): client chỉ nhận mã lỗi; đường dẫn, lý do, lệnh tạo DB chỉ ghi log máy chủ."""
    from src.api import training_routes
    from src.services.studio_db import INIT_HINT

    db = tmp_path / "secret_dir" / "missing.db"
    monkeypatch.setattr(training_routes, "_host_log_last", {})
    with caplog.at_level("WARNING", logger="studio"):
        r1 = await _get_with_db(client, db, "/api/robots")
        r2 = await _get_with_db(client, db, "/api/overview")
    detail = r1.json()["detail"]
    assert r1.status_code == r2.status_code == 503
    assert detail == StudioUnavailableError("x", code="STUDIO_DB_PATH_NOT_FOUND").public_message
    assert "secret_dir" not in detail and "studio_init_db" not in detail and "STUDIO_DB_PATH" in detail
    host = [rec.getMessage() for rec in caplog.records if rec.name == "studio"]
    assert len(host) == 1  # cùng một câu: ghi một lần trong khoảng HOST_LOG_EVERY_SECONDS
    assert str(db) in host[0] and INIT_HINT in host[0] and "STUDIO_DB_PATH_NOT_FOUND" in host[0]
    monkeypatch.setattr(training_routes, "HOST_LOG_EVERY_SECONDS", 0.0)
    with caplog.at_level("WARNING", logger="studio"):
        await _get_with_db(client, db, "/api/robots")
    assert len([rec for rec in caplog.records if rec.name == "studio"]) == 2  # hết khoảng thì ghi lại


def test_startup_reports_missing_db_to_host(tmp_path, capsys):
    """Lúc khởi động, chưa có DB: in cho host đường dẫn và lệnh tạo DB; không tạo file (FR-016)."""
    from src.main import report_studio_db
    from src.services.studio_db import INIT_HINT

    target = FastAPI()
    db = tmp_path / "none.db"
    wire_training(target, StudioPaths(db=db))
    assert report_studio_db(target) is False
    out = capsys.readouterr().out
    assert "STUDIO_DB_PATH_NOT_FOUND" in out and str(db) in out and INIT_HINT in out and not db.exists()
    wire_training(target, StudioPaths())
    assert report_studio_db(target) is False and "STUDIO_HOME_UNSET" in capsys.readouterr().out
