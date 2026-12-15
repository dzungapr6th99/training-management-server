"""Tool agent của tác vụ shelfpicking_local_data (spec 008): đọc kết quả, chạy lại đánh giá và train có lọc (HITL)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from src.agents.tools import RISKY_TOOL_NAMES, TOOL_REGISTRY
from src.agents.tools.shelf_local_tools import (
    precheck_rerun_shelf_local_eval,
    rerun_shelf_local_eval,
    set_shelf_local_tools,
    shelf_local_eval_summary,
    train_shelf_local,
)
from src.models.flow import FlowJobSubmitted
from src.models.shelf_local import (
    BusinessMetrics,
    FailedTrial,
    ImproveRanges,
    PooledSuiteResult,
    ShelfLocalBenchmark,
    ShelfLocalFailures,
    ShelfLocalResult,
)


def suite(name, k, n, state, top="FC02"):
    return PooledSuiteResult(suite=name, state=state, k=k, n=n, fc={}, top_fc=top if n else None)


class FakeShelfLocal:
    def __init__(self, screened=True):
        self.screened = screened
        self.calls = []

    def list_benchmarks(self):
        return [ShelfLocalBenchmark(version="v2", split="dev"), ShelfLocalBenchmark(version="v900", split="dev",
                                                                                   illustrative=True)]

    def results(self, version, split, model_id, threshold):
        suites = [suite("E01", 0, 5, "weak"), suite("E07", 3, 5, "needs_more"), suite("C1", 0, 0, "unsupported")]
        if not self.screened:
            suites = [suite("E01", 0, 0, "unsupported")]
        return ShelfLocalResult(key={"version": version, "train_ranges": {"visual": [15, 85]}}, suites=suites,
                                groups={}, fc_total={}, metrics=BusinessMetrics(overall_k=3, overall_n=10))

    def failures(self, version, model_id):
        return ShelfLocalFailures(version=version, model_id=model_id, total=10, failed=7, fc_counts={"FC02": 6, "FC03": 2},
                                  trials=[FailedTrial(scenario="E07-dev-1", suite="E07", fc=["FC02", "FC03"]),
                                          FailedTrial(scenario="E01-dev-0", suite="E01", fc=["FC02"])])

    def improve_ranges(self, req):
        self.calls.append(("improve", req.scenario_ids))
        return ImproveRanges(selected=len(req.scenario_ids), ranges={"visual": [20.0, 60.0]}, dataset_id="shelf_local_full_v1")

    def submit_screening(self, req):
        self.calls.append(("screening", req))
        return FlowJobSubmitted(id=41, name="s", result="r")

    def submit_extend(self, req):
        self.calls.append(("extend", req))
        return FlowJobSubmitted(id=42, name="e", result="r")

    def submit_train_job(self, req):
        self.calls.append(("train", req))
        return 43


@pytest.fixture
def fake():
    svc = FakeShelfLocal()
    set_shelf_local_tools(svc)
    yield svc
    set_shelf_local_tools(None)


def test_registered_and_gpu_tools_need_approval():
    for name in ("shelf_local_eval_summary", "rerun_shelf_local_eval", "train_shelf_local"):
        assert name in TOOL_REGISTRY
    assert {"rerun_shelf_local_eval", "train_shelf_local"} <= RISKY_TOOL_NAMES
    assert "shelf_local_eval_summary" not in RISKY_TOOL_NAMES  # chỉ đọc


def test_summary_reads_latest_real_bench_and_suggests_ranges_for_focus_fc(fake):
    out = json.loads(shelf_local_eval_summary.invoke({"model_id": "full_v1r/008000", "focus_fc": "FC03"}))
    assert out["version"] == "v2"  # bỏ qua bộ số minh hoạ v900
    assert out["weak"] == ["E01 cảnh chuẩn 0/5"] and out["needs_more"] == ["E07 ánh sáng, bề ngoài vật 3/5"]
    # "suite nào đạt?": số suite Đạt luôn có, needs_more không phải Đạt
    assert out["strong_count"] == 0 and "strong" not in out and out["state_labels"]["needs_more"].startswith("Cảnh báo")
    assert len(out["suites"]) == 2 and out["suites"][0]["name"] == "cảnh chuẩn"
    assert out["fc_counts"] == {"FC02": 6, "FC03": 2} and out["train_ranges"] == {"visual": [15, 85]}
    assert out["suggested_ranges"] == {"visual": [20.0, 60.0]} and out["suggested_from"] == 1
    assert fake.calls[-1] == ("improve", ["E07-dev-1"]) and out["dataset_id"] == "shelf_local_full_v1"


def test_rerun_extends_open_suites_or_screens_when_new(fake):
    out = json.loads(rerun_shelf_local_eval.invoke({"model_id": "m/000100"}))
    kind, req = fake.calls[-1]
    assert out["kind"] == "extend" and kind == "extend" and req.suites == {"E07": 5} and req.version == "v2"
    rerun_shelf_local_eval.invoke({"model_id": "m/000100", "suites": ["E01", "C1"], "trials_per_suite": 10})
    assert fake.calls[-1][1].suites == {"E01": 10, "C1": 10}
    fake.screened = False
    out = json.loads(rerun_shelf_local_eval.invoke({"model_id": "m/000100", "trials_per_suite": 3}))
    assert out["kind"] == "screening" and fake.calls[-1][1].trials_per_suite == 3


def test_rerun_never_submits_on_the_illustrative_set(fake):
    """Checkpoint có lượt mới nhất trên bộ số minh hoạ: đọc kết quả thì dùng bộ đó, chạy job GPU thì dùng bộ dev thật."""
    fake.list_runs = lambda version, split, model_id: [SimpleNamespace(version="v900"), SimpleNamespace(version="v2")]
    rerun_shelf_local_eval.invoke({"model_id": "m/000100"})
    assert fake.calls[-1][1].version == "v2"
    assert "minh hoạ" in precheck_rerun_shelf_local_eval({"model_id": "m/000100", "version": "v900"})
    assert precheck_rerun_shelf_local_eval({"model_id": "m/000100", "version": "v2"}) is None
    with pytest.raises(ValueError, match="minh hoạ"):
        rerun_shelf_local_eval.invoke({"model_id": "m/000100", "version": "v900"})
    assert all(call[1].version == "v2" for call in fake.calls if call[0] in ("screening", "extend"))


def test_train_with_filter_fills_missing_groups(fake):
    out = json.loads(train_shelf_local.invoke({"dataset_id": "shelf_local_full_v1", "run_name": "retrain_a",
                                               "init_model_id": "full_v1r/008000",
                                               "ranges": {"visual": [30, 70]}, "demos": 120}))
    req = fake.calls[-1][1]
    assert req.model_type == "smolvla" and req.init_model_id == "full_v1r/008000" and req.save_freq == 2000
    assert req.filter.ranges == {"visual": [30.0, 70.0], "spatial": [30.0, 70.0], "physical": [30.0, 70.0]}
    assert req.filter.demos == 120  # không có nhóm kích thước
    assert out["job_id"] == 43
    train_shelf_local.invoke({"dataset_id": "shelf_local_full_v1", "run_name": "no_filter"})
    assert fake.calls[-1][1].filter is None


def test_tools_say_when_task_is_off():
    set_shelf_local_tools(None)
    with pytest.raises(RuntimeError, match="chưa bật"):
        shelf_local_eval_summary.invoke({"model_id": "m/1"})


def test_tools_accept_nulls_from_llm_and_reject_template_dataset(fake):
    out = json.loads(shelf_local_eval_summary.invoke({"model_id": "m/1", "focus_fc": None, "version": None,
                                                      "threshold": None}))
    assert out["version"] == "v2" and out["suggested_from"] == 2  # focus_fc null = lớp lỗi chính của suite Không đạt
    assert out["focus_fc"] == "FC02" and out["focus_auto"] is True
    rerun_shelf_local_eval.invoke({"model_id": "m/1", "trials_per_suite": None, "version": None})
    assert fake.calls[-1][1].suites == {"E07": 5}
    with pytest.raises(ValueError, match="không hợp lệ"):
        train_shelf_local.invoke({"dataset_id": "shelf_local_*", "run_name": "x_run"})


def test_summary_auto_focuses_on_weak_suites_main_failure_and_explains(fake):
    """Không đặt focus_fc: khoảng đề xuất tính từ kịch bản mắc lớp lỗi chính của suite Không đạt (E01: FC02), không phải
    từ mọi kịch bản lỗi; kèm nghĩa lớp lỗi và căn cứ theo nhóm."""
    out = json.loads(shelf_local_eval_summary.invoke({"model_id": "m/1"}))
    assert out["focus_fc"] == "FC02" and out["focus_auto"] is True
    assert fake.calls[-1] == ("improve", ["E07-dev-1", "E01-dev-0"])
    assert out["fc_labels"]["FC02"].startswith("hụt kẹp") and out["fc_labels"]["FC03"].startswith("không kéo ra")
    why = out["suggested_why"]
    assert why["failed_by_suite"] == {"E07": 1, "E01": 1}
    assert why["groups"]["visual"]["suggested"] == [20.0, 60.0] and why["groups"]["visual"]["train"] == [15, 85]
    assert why["groups"]["spatial"]["failed_values"] is None  # trial giả không có scope: nhóm không đổi

    all_fails = json.loads(shelf_local_eval_summary.invoke({"model_id": "m/1", "focus_fc": "all"}))
    assert all_fails["focus_fc"] is None and all_fails["focus_auto"] is False and all_fails["suggested_from"] == 2


def test_summary_without_version_uses_bench_the_checkpoint_ran_on(fake):
    """Checkpoint chấm trên bộ khác bộ dev mới nhất (vd. bộ số minh hoạ v900): tool đọc đúng bộ đó, báo illustrative."""
    from src.models.shelf_local import ShelfLocalRun

    seen = []
    fake.list_runs = lambda version, split, model_id: [
        ShelfLocalRun(run_id="r2", kind="screening", label="m_1", model_id=model_id, version="v900", split="dev",
                      threshold=0.8, suites={"E01": 5}, status="done")]
    results = fake.results

    def results_spy(version, split, model_id, threshold):
        seen.append(version)
        r = results(version, split, model_id, threshold)
        return r.model_copy(update={"illustrative": True})

    fake.results = results_spy
    out = json.loads(shelf_local_eval_summary.invoke({"model_id": "m/1"}))
    assert seen == ["v900"] and out["version"] == "v900" and out["illustrative"] is True
    assert json.loads(shelf_local_eval_summary.invoke({"model_id": "m/1", "version": "v2"}))["version"] == "v2"
    # tên split / chữ lạ trong `version` thì coi như bỏ trống, không đọc một bộ không tồn tại
    assert json.loads(shelf_local_eval_summary.invoke({"model_id": "m/1", "version": "dev"}))["version"] == out["version"]


def test_precheck_blocks_made_up_dataset_before_approval_card(fake):
    """Tool chạy job: tham số sai thì không đưa thẻ phê duyệt (agent phải hỏi lại), đúng thì để qua."""
    from types import SimpleNamespace

    from src.agents.tools.shelf_local_tools import precheck_train_shelf_local

    known = {"shelf_local_full_v1"}
    fake.filter_preview = lambda req: SimpleNamespace(has_dr=req.dataset_id in known, available=40)
    ranges = {"visual": [40, 60]}
    assert "không hợp lệ" in precheck_train_shelf_local({"dataset_id": "shelf_local_*", "ranges": ranges})
    assert "không hợp lệ" in precheck_train_shelf_local({"run_name": "x"})
    assert "không có trên máy chủ" in precheck_train_shelf_local({"dataset_id": "shelf_local_dataset_v1",
                                                                   "ranges": ranges})
    assert precheck_train_shelf_local({"dataset_id": "shelf_local_full_v1", "ranges": ranges}) is None
    assert precheck_train_shelf_local({"dataset_id": "shelf_local_other"}) is None  # không lọc: không kiểm được


async def test_act_node_turns_failed_precheck_into_tool_error_not_approval(fake):
    from types import SimpleNamespace

    from src.agents.nodes.act_node import act_node

    fake.filter_preview = lambda req: SimpleNamespace(has_dr=False, available=0)
    out = await act_node({"last_decision": {"tool_name": "train_shelf_local", "tool_args": {
        "dataset_id": "shelf_local_dataset_v1", "run_name": "r", "ranges": {"visual": [40, 60]}}}})
    assert out["pending_action"] is None and out["tool_trace"][-1]["output"].startswith("TOOL_ERROR: chưa gửi phê duyệt")
    assert not fake.calls  # không job nào được gửi


def test_summary_says_dataset_unknown_instead_of_leaving_it_to_guess(fake):
    """Checkpoint chưa rõ dataset: output nói thẳng, để agent nhờ user chọn thay vì tự đặt tên dataset."""
    fake.improve_ranges = lambda req: ImproveRanges(selected=1, ranges={"visual": [20.0, 60.0]}, dataset_id=None)
    out = json.loads(shelf_local_eval_summary.invoke({"model_id": "m/1"}))
    assert out["dataset_id"] is None and "nhờ user" in out["dataset_note"]
