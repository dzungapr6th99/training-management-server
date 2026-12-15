"""Pipeline của checkpoint (wireframe T7, roadmap mục 4) — hiện thực `PipelineBuilder`.

Vì sao tồn tại: màn Pipeline cần biết checkpoint dừng ở bước nào. Luật "dừng ở cổng đầu tiên không đạt"
(constitution II, ADR-010) là luật nghiệp vụ nên nằm ở backend, frontend chỉ hiện.

Các bước (theo wireframe T7): kiểm tra dữ liệu → cổng 1 (không sim) → FR3 (sim, theo protocol nhiễu) → cổng 2 (sim +
Jetson) → duyệt.
- Kiểm tra dữ liệu = các kiểm tra `dataset_*` của cổng 1; cổng 1 = các kiểm tra còn lại. Cả hai lấy từ cùng
  một lần chạy `Gate1Checker`, nên `Gate1Result.passed` (màn Review) = hai bước này không có bước nào `fail`.
- Bước không đạt thì các cổng sau `not_run` kèm lý do.
- FR3: báo cáo mới nhất của checkpoint (`EvalReportReader`, spec 003). FR3 là phép đo sàng lọc, không có ngưỡng đạt, nên
  không dừng pipeline: xong thì `done`, đang chạy / dở dang thì `incomplete`, chưa có báo cáo thì `unavailable`. Tóm tắt
  ghi k/n của suite chuẩn và các suite yếu nhất do `eval_reports` đã xếp; không tự tính tỉ lệ.
- Cổng 2: lượt mới nhất của checkpoint (`Gate2Reader`); kết luận đạt / cảnh báo / không đạt theo ngưỡng PRD do
  `gate2_service.verdict` tính (success ≥ 80%, p95 ≤ 200 ms). Chưa có lượt nào thì `unavailable`.
- Duyệt: quyết định gần nhất của Reviewer (lịch sử ở `ReviewDesk`); không quyết định thì `pending`.
"""

from __future__ import annotations

from typing import Protocol

from src.models.eval_protocol import EvalReport, EvalReportSummary
from src.models.gate2 import Gate2Reader
from src.models.review import (
    Gate1Check,
    Gate1Checker,
    Pipeline,
    PipelineStep,
    PipelineStepStatus,
    ReviewDecision,
    ReviewDesk,
    StudioMetadataReader,
)

DATA_CHECK_PREFIX = "dataset_"
WEAKEST_SHOWN = 3
FR3_LABEL = "Kiểm tra độ bền (sim, protocol nhiễu)"


class EvalReportReader(Protocol):
    """Phần của `EvalService` mà pipeline cần (báo cáo FR3)."""

    def list_reports(self, model_id: str | None = None, task_id: str | None = None) -> list[EvalReportSummary]: ...

    def get_report(self, report_id: str) -> EvalReport | None: ...

_DECISION_STATUS: dict[str, PipelineStepStatus] = {"approve": "pass", "reject": "fail", "override": "warn"}
_DECISION_LABEL = {"approve": "Đồng ý", "reject": "Từ chối", "override": "Vượt cảnh báo"}


def _aggregate(checks: list[Gate1Check]) -> tuple[PipelineStepStatus, str]:
    """Trạng thái của một bước từ các kiểm tra, kèm tóm tắt số kiểm tra theo kết quả."""
    counts = {s: sum(c.status == s for c in checks) for s in ("pass", "fail", "warn", "skip")}
    parts = [f"{counts['pass']}/{len(checks)} đạt"]
    if counts["fail"]:
        parts.append(f"{counts['fail']} không đạt")
    if counts["warn"]:
        parts.append(f"{counts['warn']} cảnh báo")
    if counts["skip"]:
        parts.append(f"{counts['skip']} chưa kiểm")
    summary = " · ".join(parts)
    if counts["fail"]:
        return "fail", summary
    if counts["warn"]:
        return "warn", summary
    if counts["skip"]:
        return "incomplete", summary
    return "pass", summary


def gate1_status(checks: list[Gate1Check]) -> PipelineStepStatus:
    """Trạng thái bước Cổng 1 đúng như thanh tiến trình, cho nơi khác dùng chung (hàng chờ duyệt, luật Đồng ý)."""
    if _aggregate([c for c in checks if c.name.startswith(DATA_CHECK_PREFIX)])[0] == "fail":
        return "not_run"
    return _aggregate([c for c in checks if not c.name.startswith(DATA_CHECK_PREFIX)])[0]


def _review_step(latest: ReviewDecision | None) -> PipelineStep:
    if latest is None:
        return PipelineStep(key="review", label="Duyệt", status="pending", summary="Chưa có quyết định của người duyệt")
    summary = f"{_DECISION_LABEL[latest.decision]} · {latest.reviewer} · {latest.at}"
    if latest.reason:
        summary += f" · {latest.reason}"
    return PipelineStep(
        key="review", label="Duyệt", status=_DECISION_STATUS[latest.decision], summary=summary, decision=latest
    )


def _kn(rep: EvalReport, suite: str) -> str:
    row = next((s for s in rep.suites if s.suite == suite), None)
    return f"{row.k}/{row.n}" if row and row.n else "chưa chạy"


def _fr3_summary(rep: EvalReport) -> str:
    parts = [f"Chuẩn {_kn(rep, 'nominal')}"]
    weak = [w.suite for w in rep.weakest[:WEAKEST_SHOWN]]
    if weak:
        parts.append("yếu nhất: " + ", ".join(f"{s.removeprefix('ood_')} {_kn(rep, s)}" for s in weak))
    ran = [s for s in rep.suites if s.n and s.complete]
    if ran and not all(s.conclusive for s in ran):
        parts.append(f"mức {rep.level}: chưa đủ lần thử để kết luận (cần ≥ {rep.min_conclusive} mỗi suite)")
    return " · ".join(parts)


def _fr3_step(reports: EvalReportReader | None, model_id: str) -> PipelineStep:
    def step(status: PipelineStepStatus, summary: str, report_id: str | None = None) -> PipelineStep:
        return PipelineStep(key="fr3", label=FR3_LABEL, status=status, summary=summary, report_id=report_id)

    none = "Chưa có báo cáo độ bền: gửi job đánh giá theo protocol nhiễu"
    if reports is None:
        return step("unavailable", none)
    try:
        found = reports.list_reports(model_id=model_id)
    except Exception as exc:  # thiếu thư mục dữ liệu / protocol hỏng: pipeline vẫn hiện, ghi lý do
        return step("unavailable", f"Không đọc được báo cáo độ bền: {exc}")
    if not found:
        return step("unavailable", none)
    latest = max(found, key=lambda r: r.created or "")
    rep = reports.get_report(latest.report_id)
    if rep is None:
        return step("unavailable", none)
    if rep.status != "complete":
        state = "Đang chạy" if rep.status == "running" else "Dở dang"
        return step("incomplete", f"{state}: {rep.suites_done}/{rep.suites_total} suite", rep.report_id)
    return step("done", _fr3_summary(rep), rep.report_id)


GATE2_LABEL = "Kiểm tra trên thiết bị (sim + Jetson)"
GATE1_LABEL = "Kiểm tra tĩnh (không sim)"


def _gate2_step(runs: Gate2Reader | None, model_id: str) -> PipelineStep:
    def step(status: PipelineStepStatus, summary: str) -> PipelineStep:
        return PipelineStep(key="gate2", label=GATE2_LABEL, status=status, summary=summary)

    none = "Chưa chạy kiểm tra trên thiết bị cho checkpoint này: xuất bundle, chạy sim với Jetson làm actor"
    if runs is None:
        return step("unavailable", none)
    try:
        found = runs.list_runs(model_id=model_id)
    except Exception as exc:  # thư mục kết quả hỏng: pipeline vẫn hiện, ghi lý do
        return step("unavailable", f"Không đọc được kết quả kiểm tra trên thiết bị: {exc}")
    if not found:
        return step("unavailable", none)
    r = found[0]  # mới nhất trước
    latency = f"p95 {r.infer_ms_p95:.0f} ms" if r.infer_ms_p95 is not None else "chưa đo độ trễ"
    summary = f"{r.k}/{r.n} · {latency} · {r.device}"
    if r.reasons:
        summary += f": {'; '.join(r.reasons)}"
    return step(r.verdict, summary)


class PipelineService:
    def __init__(
        self,
        gate1: Gate1Checker,
        desk: ReviewDesk,
        reader: StudioMetadataReader,
        reports: EvalReportReader | None = None,
        gate2: Gate2Reader | None = None,
    ):
        self.gate1 = gate1
        self.desk = desk
        self.reader = reader
        self.reports = reports
        self.gate2 = gate2

    def build(self, model_id: str) -> Pipeline | None:
        model = self.reader.get_model(model_id)
        result = self.gate1.check(model_id)
        if model is None or result is None:
            return None

        data_checks = [c for c in result.checks if c.name.startswith(DATA_CHECK_PREFIX)]
        model_checks = [c for c in result.checks if not c.name.startswith(DATA_CHECK_PREFIX)]

        data_status, data_summary = _aggregate(data_checks)
        data = PipelineStep(
            key="data", label="Kiểm tra dữ liệu", status=data_status, summary=data_summary, checks=data_checks
        )
        stopped_at = "data" if data_status == "fail" else None

        if stopped_at:
            gate1 = PipelineStep(
                key="gate1",
                label=GATE1_LABEL,
                status="not_run",
                summary="Không được xét: kiểm tra dữ liệu không đạt",
            )
        else:
            gate1_status, gate1_summary = _aggregate(model_checks)
            gate1 = PipelineStep(
                key="gate1",
                label=GATE1_LABEL,
                status=gate1_status,
                summary=gate1_summary,
                checks=model_checks,
            )
            if gate1_status == "fail":
                stopped_at = "gate1"

        if stopped_at:
            blocked_by = data.label if stopped_at == "data" else gate1.label
            fr3 = PipelineStep(
                key="fr3", label=FR3_LABEL, status="not_run", summary=f"Không được chạy: {blocked_by.lower()} không đạt"
            )
            gate2 = PipelineStep(
                key="gate2",
                label=GATE2_LABEL,
                status="not_run",
                summary=f"Không được chạy: {blocked_by.lower()} không đạt",
            )
        else:
            fr3 = _fr3_step(self.reports, model_id)
            gate2 = _gate2_step(self.gate2, model_id)

        history = self.desk.history(model_id)
        review = _review_step(history[0] if history else None)

        return Pipeline(
            model_id=result.model_id,
            run_id=model.run_id,
            dataset_id=result.dataset_id,
            robot_id=result.robot_id,
            gate1_ran_at=result.ran_at,
            checker=result.checker,
            stopped_at=stopped_at,
            steps=[data, gate1, fr3, gate2, review],
        )
