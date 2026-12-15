"""Route của cổng vào: quy trình kiểm tra và lần kiểm checkpoint (ô duy nhất ở trang đầu).

Chỉ import `src.models` (ADR-009); dịch vụ nhận qua DI (`get_check_service`), nối ở `src/main.py`. Lỗi như route
Training (`_studio_errors`): 503 thiếu cấu hình / DB, 400 đầu vào sai, 404 không có model / lần kiểm.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from src.api.deps import (
    Viewer,
    check_access,
    forbid_heavy_flow_in_demo,
    get_access_guard,
    get_check_service,
    get_identity,
    get_viewer,
)
from src.api.training_routes import _studio_errors
from src.models.access import AccessGuard
from src.models.auth import Identity
from src.models.check_flow import TestFlow
from src.models.checks import CheckRequest, CheckRun, CheckService, CheckSummary

router = APIRouter(tags=["checks"])


def _call(fn, *args):
    try:
        with _studio_errors():
            return fn(*args)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/test-flows", response_model=list[TestFlow])
def test_flows(svc: CheckService = Depends(get_check_service)) -> list[TestFlow]:
    """Các quy trình kiểm tra chọn được trước khi kiểm, với từng ngưỡng; seed là bộ test của máy này."""
    return _call(svc.test_flows)


@router.post("/checks", response_model=CheckRun)
def create_check(body: CheckRequest, svc: CheckService = Depends(get_check_service),
                 identity: Identity = Depends(get_identity), guard: AccessGuard = Depends(get_access_guard)) -> CheckRun:
    """Kiểm một model theo quy trình kiểm tra: Kiểm tra tĩnh chạy ngay; test sim và kiểm tra trên thiết bị xếp hàng như job thường, đi tiếp tự động.
    Model của người khác: cần được chia sẻ (403, spec 006)."""
    flow = next((f for f in _call(svc.test_flows) if f.id == body.test_flow_id), None)
    forbid_heavy_flow_in_demo(flow.light if flow else True)  # quy trình lạ: dịch vụ trả 400 như cũ
    check_access(guard, identity, "use", "model", body.model_id)
    out = _call(svc.create, body)
    if out.simtest_job_id is not None:
        guard.claim(identity, "job", str(out.simtest_job_id))
    return out


@router.get("/checks", response_model=list[CheckSummary])
def list_checks(limit: int = 20, svc: CheckService = Depends(get_check_service),
                who: Viewer = Depends(get_viewer)) -> list[CheckSummary]:
    """Các lần kiểm gần đây trên checkpoint người gọi xem được, mới nhất trước."""
    return who.visible("model", _call(svc.list, max(1, min(limit, 100))), key=lambda c: c.model_id)


@router.get("/checks/{check_id}", response_model=CheckRun)
def get_check(check_id: str, svc: CheckService = Depends(get_check_service),
              who: Viewer = Depends(get_viewer)) -> CheckRun:
    """Một lần kiểm: tiến độ từng seed và kết luận tới lúc gọi (gọi lại để theo dõi)."""
    run = _call(svc.get, check_id)
    who.must_see("model", run.model_id)
    return run
