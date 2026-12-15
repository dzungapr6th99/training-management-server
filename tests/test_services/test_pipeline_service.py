"""Pipeline checkpoint (wireframe T7): dừng ở bước đầu tiên không đạt, cổng 2 chưa có, duyệt từ lịch sử.

Dùng `studio.db` mẫu (`scripts/seed_studio_db.py`): ckpt-15 đạt, ckpt-12 cảnh báo, ckpt-22 không đạt (camera lệch).
Ca dữ liệu không đạt dựng bằng checker giả (dữ liệu mẫu chưa có model nào trên dataset thiếu thống kê).
"""

import importlib.util
from pathlib import Path

import pytest

from src.models.eval_protocol import EvalReport, EvalReportSummary, EvalSuiteRow, EvalWeakness
from src.models.review import Gate1Check, Gate1Result, ModelMeta, ReviewDecisionRequest
from src.services.gate1_service import MetadataGate1Checker
from src.services.pipeline_service import PipelineService
from src.services.review_service import ReviewDeskService, SqliteReviewStore
from src.services.studio_db import StudioPaths
from src.services.studio_metadata import SqliteStudioMetadata

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture()
def studio(tmp_path):
    spec = importlib.util.spec_from_file_location("seed_studio_db", ROOT / "scripts" / "seed_studio_db.py")
    seed = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(seed)
    seed.seed(tmp_path / "studio.db")
    # Gộp dev 17/11: đọc metadata qua `SqliteStudioMetadata` trên DB riêng (`StudioPaths`) của nền nhánh 001.
    repo = SqliteStudioMetadata(StudioPaths(db=tmp_path / "studio.db"))
    checker = MetadataGate1Checker(repo, clock=lambda: "2026-11-17T20:00:00")
    desk = ReviewDeskService(
        SqliteReviewStore(tmp_path / "review.db"), checker, repo, clock=lambda: "2026-11-17T20:05:00"
    )
    return PipelineService(checker, desk, repo), desk


def _steps(pipeline):
    return {s.key: s for s in pipeline.steps}


def test_order_and_good_checkpoint_is_incomplete_not_pass(studio):
    builder, _ = studio
    pipeline = builder.build("run-0715/ckpt-15")
    assert [s.key for s in pipeline.steps] == ["data", "gate1", "fr3", "gate2", "review"]
    steps = _steps(pipeline)
    assert pipeline.stopped_at is None and pipeline.run_id == "run-0715"
    assert steps["data"].status == "pass"
    assert all(c.name.startswith("dataset_") for c in steps["data"].checks)
    # Cổng 1 còn 5 kiểm tra skip (quy ước khớp, phương sai state, dấu vân tay chuẩn hóa (ADR-015) và độ phân giải ảnh
    # (spec 004) cần thư mục dữ liệu, so bản nén chưa nối): không được hiện như "đạt".
    assert steps["gate1"].status == "incomplete" and "5 chưa kiểm" in steps["gate1"].summary
    skipped = {c.name for c in steps["gate1"].checks if c.status == "skip"}
    assert skipped == {"joint_convention", "state_variance", "stats_fingerprint", "image_resolution", "deploy_build"}
    assert not any(c.name.startswith("dataset_") for c in steps["gate1"].checks)
    assert steps["fr3"].status == "unavailable" and "Chưa có báo cáo độ bền" in steps["fr3"].summary  # không nối báo cáo
    assert steps["gate2"].status == "unavailable" and "Chưa chạy kiểm tra trên thiết bị" in steps["gate2"].summary  # chưa có lượt nào
    assert steps["review"].status == "pending" and steps["review"].decision is None


def test_failed_gate1_stops_pipeline_and_gate2_not_run(studio):
    builder, _ = studio
    pipeline = builder.build("run-0702/ckpt-22")
    steps = _steps(pipeline)
    assert pipeline.stopped_at == "gate1"
    assert steps["gate1"].status == "fail" and "1 không đạt" in steps["gate1"].summary
    assert steps["gate2"].status == "not_run" and "kiểm tra tĩnh" in steps["gate2"].summary
    assert steps["fr3"].status == "not_run" and "kiểm tra tĩnh" in steps["fr3"].summary


def test_warning_does_not_stop(studio):
    builder, _ = studio
    pipeline = builder.build("run-0714/ckpt-12")
    assert pipeline.stopped_at is None
    assert _steps(pipeline)["data"].status == "warn"
    assert _steps(pipeline)["gate2"].status == "unavailable"


def test_review_step_uses_latest_decision(studio):
    builder, desk = studio
    desk.decide(
        ReviewDecisionRequest(model_id="run-0702/ckpt-22", decision="reject", reason="camera lệch", reviewer="Long"),
        "reviewer",
    )
    review = _steps(builder.build("run-0702/ckpt-22"))["review"]
    assert review.status == "fail" and review.decision.reviewer == "Long" and "camera lệch" in review.summary
    desk.decide(
        ReviewDecisionRequest(model_id="run-0702/ckpt-22", decision="override", reason="thử lại", reviewer="Dũng"),
        "reviewer",
    )
    assert _steps(builder.build("run-0702/ckpt-22"))["review"].status == "warn"


def test_unknown_model_is_none(studio):
    builder, _ = studio
    assert builder.build("run-9999/ckpt-1") is None


class _DataFailChecker:
    def check(self, model_id):
        return Gate1Result(
            model_id=model_id,
            ran_at="t",
            passed=False,
            checker="fake",
            checks=[
                Gate1Check(name="dataset_stats", label="Thống kê", status="fail", reason="thiếu", next_step="tính"),
                Gate1Check(name="cameras_match", label="Camera", status="pass", reason="ok"),
            ],
        )


class _Reader:
    def get_model(self, model_id):
        return ModelMeta(id=model_id, run_id="run-x")


class _EmptyDesk:
    def history(self, model_id):
        return []


def test_data_fail_stops_before_gate1():
    pipeline = PipelineService(_DataFailChecker(), _EmptyDesk(), _Reader()).build("run-x/ckpt-1")
    steps = _steps(pipeline)
    assert pipeline.stopped_at == "data"
    assert steps["data"].status == "fail"
    assert steps["gate1"].status == "not_run" and steps["gate1"].checks == []
    assert steps["gate2"].status == "not_run" and "kiểm tra dữ liệu" in steps["gate2"].summary


# ---------------------------------------------------------------- bước FR3 (báo cáo theo protocol nhiễu, spec 003)


def _row(suite, k, n=20, complete=True):
    return EvalSuiteRow(suite=suite, kind="ood", n=n, k=k, rate=k / n if n else None, complete=complete)


def _report(report_id, created, status="complete", done=3):
    return EvalReport(
        report_id=report_id, task_id="pick", model_id="run-x/ckpt-1", protocol_version="1", level="screening",
        status=status, suites_done=done, suites_total=3, created=created,
        suites=[_row("nominal", 20), _row("ood_image_blur", 0), _row("ood_obs_noise", 19)],
        weakest=[EvalWeakness(suite="ood_image_blur", rate=0.0, drop_vs_nominal=1.0),
                 EvalWeakness(suite="ood_obs_noise", rate=0.95, drop_vs_nominal=0.05)],
        groups=[], warnings=[], labels=[],
    )


class _Reports:
    def __init__(self, *reports, fail=None):
        self.reports = {r.report_id: r for r in reports}
        self.fail = fail
        self.asked = []

    def list_reports(self, model_id=None, task_id=None):
        if self.fail:
            raise self.fail
        self.asked.append(model_id)
        return [EvalReportSummary.model_validate(r.model_dump()) for r in self.reports.values()]

    def get_report(self, report_id):
        return self.reports.get(report_id)


class _PassChecker:
    def check(self, model_id):
        return Gate1Result(model_id=model_id, ran_at="t", passed=True, checker="fake",
                           checks=[Gate1Check(name="cameras_match", label="Camera", status="pass", reason="ok")])


def _fr3(reports, checker=None):
    return _steps(PipelineService(checker or _PassChecker(), _EmptyDesk(), _Reader(), reports).build("run-x/ckpt-1"))["fr3"]


def test_fr3_uses_latest_report_and_backend_ranking():
    reports = _Reports(_report("old", "2026-11-19T10:00:00"), _report("new", "2026-11-19T23:00:00"))
    step = _fr3(reports)
    assert reports.asked == ["run-x/ckpt-1"]
    assert step.status == "done" and step.report_id == "new"  # đo, không có ngưỡng: không ghi "đạt"
    assert step.summary.startswith("Chuẩn 20/20 · yếu nhất: image_blur 0/20, obs_noise 19/20")
    assert "chưa đủ lần thử" in step.summary and "81" in step.summary


def test_fr3_running_is_incomplete_and_does_not_stop_pipeline():
    pipeline = PipelineService(_PassChecker(), _EmptyDesk(), _Reader(),
                               _Reports(_report("r", "t", status="running", done=1))).build("run-x/ckpt-1")
    step = _steps(pipeline)["fr3"]
    assert step.status == "incomplete" and step.summary == "Đang chạy: 1/3 suite" and step.report_id == "r"
    assert pipeline.stopped_at is None and _steps(pipeline)["gate2"].status == "unavailable"


def test_fr3_without_reports_or_unreadable_is_unavailable():
    assert _fr3(_Reports()).status == "unavailable"
    step = _fr3(_Reports(fail=RuntimeError("thiếu STUDIO_DATA_ROOT")))
    assert step.status == "unavailable" and "thiếu STUDIO_DATA_ROOT" in step.summary


def test_fr3_not_run_when_data_fails():
    reports = _Reports(_report("r", "t"))
    step = _fr3(reports, _DataFailChecker())
    assert step.status == "not_run" and step.report_id is None and reports.asked == []


class _Gate2:
    def __init__(self, runs):
        self.runs = runs

    def list_runs(self, model_id=None):
        return [r for r in self.runs if model_id is None or r.model_id == model_id]


def _gate2_run(verdict, k, p95, reasons=()):
    from src.models.gate2 import Gate2Run

    return Gate2Run(run_id="r", model_id="run-x/ckpt-1", device="Jetson AGX Orin 32 GB", n=50, k=k, rate=k / 50, lo=0.8,
                    hi=0.99, infer_ms_p95=p95, verdict=verdict, reasons=list(reasons))


def test_gate2_step_uses_latest_run_verdict_and_summary():
    def gate2(runs):
        pipeline = PipelineService(_PassChecker(), _EmptyDesk(), _Reader(), gate2=_Gate2(runs)).build("run-x/ckpt-1")
        return _steps(pipeline)["gate2"]

    step = gate2([_gate2_run("pass", 46, 121.27)])
    assert step.status == "pass" and step.summary == "46/50 · p95 121 ms · Jetson AGX Orin 32 GB"
    step = gate2([_gate2_run("fail", 0, None, ["success 0% dưới ngưỡng 80%"])])
    assert step.status == "fail" and "chưa đo độ trễ" in step.summary and "dưới ngưỡng 80%" in step.summary
    assert gate2([]).status == "unavailable"


def test_gate2_not_run_when_data_fails():
    pipeline = PipelineService(_DataFailChecker(), _EmptyDesk(), _Reader(), gate2=_Gate2([_gate2_run("pass", 46, 1.0)]))
    assert _steps(pipeline.build("run-x/ckpt-1"))["gate2"].status == "not_run"
