"""Tool đọc cho copilot biết trang (dataset / job đang xem): lý do lỗi lấy nguyên từ dữ liệu, không để agent đoán."""

from __future__ import annotations

import json

from src.agents.tools.dataset_tools import get_dataset_detail, search_datasets, set_flow_service
from src.agents.tools.pipeline_tools import (
    get_job_detail,
    list_jobs,
    list_models,
    reset_pipeline_tools_services,
    set_pipeline_tools_services,
)
from src.models.training import DataCheck, DatasetDetail, DatasetSummary, JobDetail, JobLog, JobSummary, ModelSummary

_FAIL = DataCheck(status="fail", label="Thiếu thống kê chuẩn hóa", reason="thiếu meta/stats.json",
                  next_step="Tính lại meta/stats.json")


class FakeDatasets:
    def list_datasets(self, robot=None, task=None, include_old=True):
        return [
            DatasetSummary(id="ok-ds", robot_id="yellowarm", task_id="pick_place", episodes=400, status="ok"),
            DatasetSummary(id="bad-ds", robot_id="yellowarm_b", task_id="pick_place", episodes=600, status="ok",
                           data_check=_FAIL),
        ]

    def get_dataset(self, dataset_id):
        if dataset_id != "bad-ds":
            return None
        return DatasetDetail(id="bad-ds", robot_id="yellowarm_b", task_id="pick_place", episodes=600, data_check=_FAIL)


class FakeReader:
    def get_job(self, job_id):
        return JobDetail(id=7, type="train", status="failed", exit_code=1, params={"run": "r1"}) if job_id == 7 else None


class FakeLogs:
    def tail_log(self, job_id, tail):
        return JobLog(lines=["step 10", "CUDA out of memory"])


def test_search_datasets_gives_data_check_reason_only_for_blocked():
    set_flow_service(None, dataset_repo=FakeDatasets())
    rows = {d["id"]: d for d in json.loads(search_datasets.invoke({}))["datasets"]}
    assert rows["bad-ds"]["blocked"] is True
    assert rows["bad-ds"]["data_check"]["reason"] == "thiếu meta/stats.json"
    assert "data_check" not in rows["ok-ds"]


def test_get_dataset_detail_reads_one_dataset():
    set_flow_service(None, dataset_repo=FakeDatasets())
    out = json.loads(get_dataset_detail.invoke({"dataset_id": "bad-ds"}))
    assert out["data_check"]["next_step"] == "Tính lại meta/stats.json" and out["has_stats"] is False
    assert "error" in json.loads(get_dataset_detail.invoke({"dataset_id": "nope"}))


def test_get_job_detail_includes_log_tail():
    set_pipeline_tools_services(studio_reader=FakeReader(), job_log_reader=FakeLogs())
    try:
        out = json.loads(get_job_detail.invoke({"job_id": 7}))
        assert out["status"] == "failed" and out["exit_code"] == 1
        assert out["log_tail"][-1] == "CUDA out of memory"
        assert "error" in json.loads(get_job_detail.invoke({"job_id": 8}))
    finally:
        reset_pipeline_tools_services()


def test_get_job_detail_compacts_episode_lists():
    """Job train: chỉ số episode (vài nghìn token) thành số lượng, bỏ `_trace`; tham số khác giữ nguyên (review PR #86)."""
    from src.agents.tools.pipeline_tools import _compact_params

    params = {"steps": 8000, "episodes": list(range(900)), "_trace": {"x": 1},
              "validation": {"holdout": 0.1, "episodes": list(range(100))}}
    assert _compact_params(params) == {"steps": 8000, "episodes_count": 900,
                                       "validation": {"holdout": 0.1, "episodes_count": 100}}
    assert _compact_params(None) is None


class FakeListReader:
    """Kho có 2 checkpoint của run-001 (FR3) và 1 của YellowArm; 3 job, 1 lỗi."""

    def list_models(self, robot=None, only_final=False, include_hidden=False):
        rows = [
            ModelSummary(id="run-001/010000", model_type="smolvla", robot_id="franka_fr3",
                         dataset_id="shelf_local_pool2000", n_evals=0, val_loss=0.018),
            ModelSummary(id="run-001/020000", model_type="smolvla", robot_id="franka_fr3",
                         dataset_id="shelf_local_pool2000", n_evals=0, val_loss=0.011),
            ModelSummary(id="run-0702/ckpt-22", model_type="act", robot_id="yellowarm", dataset_id="sim-gen-v2",
                         n_evals=2),
        ]
        return [m for m in rows if robot is None or m.robot_id == robot]

    def list_jobs(self):
        return [
            JobSummary(id=70, type="shelfeval", status="failed", exit_code=1, params={"model_id": "run-001/020000"}),
            JobSummary(id=72, type="shelfeval", status="running", params={"model_id": "run-001/020000"}),
            JobSummary(id=12, type="train", status="succeeded", exit_code=0, params={"run": "run-001"}),
        ]


def test_list_models_lists_checkpoints_with_val_loss():
    set_pipeline_tools_services(studio_reader=FakeListReader())
    try:
        out = json.loads(list_models.invoke({"robot_id": "franka_fr3"}))
        assert out["total"] == 2 and [m["model_id"] for m in out["models"]] == ["run-001/010000", "run-001/020000"]
        assert out["models"][1]["val_loss"] == 0.011 and out["models"][1]["dataset_id"] == "shelf_local_pool2000"
        assert json.loads(list_models.invoke({"keyword": "SIM-GEN"}))["models"][0]["model_id"] == "run-0702/ckpt-22"
        # status final/custom không phải trạng thái duyệt: chỉ sang list_pipeline_runs
        assert "list_pipeline_runs" in out["see_also"]
    finally:
        reset_pipeline_tools_services()


def test_list_jobs_newest_first_with_status_filter():
    set_pipeline_tools_services(studio_reader=FakeListReader())
    try:
        out = json.loads(list_jobs.invoke({}))
        assert [j["job_id"] for j in out["jobs"]] == [72, 70, 12]
        assert out["by_status"] == {"running": 1, "failed": 1, "succeeded": 1}
        failed = json.loads(list_jobs.invoke({"status": "failed"}))
        assert failed["total"] == 1 and failed["jobs"][0]["model_ids"] == ["run-001/020000"]
    finally:
        reset_pipeline_tools_services()


def test_list_tools_are_read_only_and_registered():
    from src.agents.tools import RISKY_TOOL_NAMES, TOOL_REGISTRY

    for name in ("list_models", "list_jobs"):
        assert name in TOOL_REGISTRY and name not in RISKY_TOOL_NAMES


async def test_act_node_treats_null_args_as_not_given(monkeypatch):
    """LLM gửi `"keyword": null` cho tham số tùy chọn: tool vẫn chạy với mặc định, không lỗi validate."""
    from src.agents.nodes import act_node as act_mod

    seen: dict = {}

    class FakeTool:
        def invoke(self, args):
            seen.update(args)
            return "ok"

    monkeypatch.setitem(act_mod.TOOL_REGISTRY, "fake_read", FakeTool())
    out = await act_mod.act_node({"last_decision": {"tool_name": "fake_read",
                                                    "tool_args": {"keyword": None, "split": "train"}}})
    assert seen == {"split": "train"}
    assert out["tool_trace"][-1]["output"] == "ok"
    assert out["tool_trace"][-1]["args"] == {"keyword": None, "split": "train"}  # trace giữ nguyên lời gọi của LLM


class FakeEmptyFlow:
    """Chưa có lượt đánh giá pipeline nào."""

    def shelf_status(self):
        from types import SimpleNamespace

        return SimpleNamespace(evaluated=[])

    def shelf_evals(self, model_id, threshold):
        return []


def test_empty_pipeline_runs_for_one_checkpoint_points_to_detail_tools():
    """Rỗng khi lọc theo một checkpoint không phải "checkpoint không có dữ liệu": output chỉ tool đọc chi tiết."""
    from src.agents.tools.pipeline_tools import list_pipeline_runs

    set_pipeline_tools_services(flow_service=FakeEmptyFlow(), studio_reader=FakeListReader())
    try:
        one = json.loads(list_pipeline_runs.invoke({"model_id": "run-0702/ckpt-22"}))
        assert one["count"] == 0 and "get_pipeline_stage_detail" in one["see_also"]
        assert "shelf_local_eval_summary" in one["see_also"]
        assert "see_also" not in json.loads(list_pipeline_runs.invoke({}))  # danh sách chung: rỗng là đủ trả lời
    finally:
        reset_pipeline_tools_services()


class FakeGate1Missing:
    def check(self, model_id):
        return None


def test_stage_detail_for_checkpoint_outside_pipeline_points_to_right_tool():
    from src.agents.tools.pipeline_tools import get_pipeline_stage_detail

    set_pipeline_tools_services(gate1_checker=FakeGate1Missing())
    try:
        out = json.loads(get_pipeline_stage_detail.invoke({"model_id": "minhhoa_v1/020000", "stage": "1"}))
        assert "error" in out["stage1_static"] and "shelf_local_eval_summary" in out["see_also"]
    finally:
        reset_pipeline_tools_services()


def test_search_datasets_keyword_miss_points_to_task_lookup():
    """Từ khoá (vd. tên tác vụ tiếng Việt) không khớp mã: không phải "không có dataset", chỉ cách tra theo task_id."""
    set_flow_service(None, dataset_repo=FakeDatasets())
    miss = json.loads(search_datasets.invoke({"keyword": "gắp đặt vào hộp"}))
    assert miss["total"] == 0 and "search_tasks" in miss["see_also"]
    assert "see_also" not in json.loads(search_datasets.invoke({"keyword": "bad"}))


class FakeDatasetsWithTasks(FakeDatasets):
    def list_tasks(self):
        from types import SimpleNamespace

        return [SimpleNamespace(id="pick_place", name="Gắp vật đặt vào hộp", robot_id="yellowarm", description="",
                                status="ok", n_datasets=2, n_evals=0)]


def test_search_by_task_name_words_finds_task_datasets():
    """User gọi tác vụ bằng tên tiếng Việt, thiếu một chữ ("gắp đặt vào hộp"): vẫn ra đủ dataset của tác vụ đó."""
    from src.agents.tools.dataset_tools import search_tasks

    set_flow_service(None, dataset_repo=FakeDatasetsWithTasks())
    out = json.loads(search_datasets.invoke({"keyword": "gắp đặt vào hộp"}))
    assert out["total"] == 2 and "see_also" not in out
    assert json.loads(search_tasks.invoke({"keyword": "gắp đặt vào hộp"}))["tasks"][0]["id"] == "pick_place"
