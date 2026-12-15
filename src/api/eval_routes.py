"""Route đánh giá theo protocol (spec 003, `specs/003-eval-protocol/contracts/api.md`).

Chỉ import `src.models` (ADR-009); dịch vụ nhận qua DI (`get_eval_service`), nối ở `src/main.py`. Lỗi đổi sang HTTP như
route Training (`_studio_errors`): 503 thiếu cấu hình / DB, 400 đầu vào sai, 409 trùng; không tìm thấy → 404.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response

from src.api.deps import check_access, forbid_in_demo, get_access_guard, get_eval_service, get_identity
from src.api.training_routes import _studio_errors
from src.models.access import AccessGuard
from src.models.auth import Identity
from src.models.eval_protocol import (
    EvalEstimate,
    EvalJobRequest,
    EvalJobSubmitted,
    EvalReport,
    EvalReportSummary,
    EvalService,
    ProtocolDetail,
    ProtocolSummary,
)

router = APIRouter(tags=["eval-protocol"])


@contextmanager
def _errors() -> Iterator[None]:
    with _studio_errors():
        try:
            yield
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/eval-protocols", response_model=list[ProtocolSummary])
def eval_protocols(svc: EvalService = Depends(get_eval_service)) -> list[ProtocolSummary]:
    with _errors():
        return svc.list_protocols()


@router.get("/eval-protocols/{task_id}", response_model=ProtocolDetail)
def eval_protocol(task_id: str, model_id: str | None = None,
                  svc: EvalService = Depends(get_eval_service)) -> ProtocolDetail:
    """Protocol + dải từng yếu tố (giá trị thật), lỗi / cảnh báo, suite; có `model_id` thì áp dụng cho model đó."""
    with _errors():
        return svc.protocol_detail(task_id, model_id)


@router.get("/eval-protocols/{task_id}/estimate", response_model=EvalEstimate)
def eval_estimate(task_id: str, model_id: str | None = None, confirm_suites: list[str] = Query(default_factory=list),
                  svc: EvalService = Depends(get_eval_service)) -> EvalEstimate:
    """Giờ ước lượng của hai mức kỹ (sàng lọc / xác nhận) và lý do có hai mức; frontend hiện, không tự tính."""
    with _errors():
        return svc.estimate(task_id, model_id, confirm_suites)


@router.post("/jobs/eval", response_model=EvalJobSubmitted, dependencies=[Depends(forbid_in_demo)])
def start_eval(body: EvalJobRequest, svc: EvalService = Depends(get_eval_service),
               identity: Identity = Depends(get_identity), guard: AccessGuard = Depends(get_access_guard)) -> EvalJobSubmitted:
    """Kiểm ngay (protocol, model khớp task, môi trường, ngân sách) → 400 không lưu job; trùng → 409; đạt → job eval.
    Model của người khác: cần được chia sẻ (403, spec 006)."""
    check_access(guard, identity, "use", "model", body.model_id)
    with _errors():
        out = svc.submit(body)
    guard.claim(identity, "job", str(out.id))
    return out


@router.get("/eval-reports", response_model=list[EvalReportSummary])
def eval_reports(model_id: str | None = None, task_id: str | None = None,
                 svc: EvalService = Depends(get_eval_service)) -> list[EvalReportSummary]:
    with _errors():
        return svc.list_reports(model_id, task_id)


@router.get("/eval-reports/{report_id}", response_model=EvalReport)
def eval_report(report_id: str, svc: EvalService = Depends(get_eval_service)) -> EvalReport:
    with _errors():
        rep = svc.get_report(report_id)
    if rep is None:
        raise HTTPException(status_code=404, detail="report not found")
    return rep


@router.get("/eval-reports/{report_id}/report.md", response_class=Response,
            responses={200: {"content": {"text/markdown": {}}}})
def eval_report_markdown(report_id: str, svc: EvalService = Depends(get_eval_service)) -> Response:
    """Báo cáo Markdown để tải về (không có đường dẫn máy chủ trong nội dung)."""
    with _errors():
        md = svc.report_markdown(report_id)
    if md is None:
        raise HTTPException(status_code=404, detail="report not found")
    return Response(content=md, media_type="text/markdown; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{report_id}.md"'})
