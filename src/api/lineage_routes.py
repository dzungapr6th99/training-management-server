"""Model = dòng huấn luyện (ADR-016): run gốc + run huấn luyện tiếp từ checkpoint của dòng.

- `GET /api/lineages`: mọi model (dòng), checkpoint mới nhất của mỗi dòng.
- `GET /api/lineage?id=`: một dòng, nhật ký checkpoint theo thứ tự qua các run.
- `GET /api/lineage-of?model_id=`: id dòng chứa một checkpoint.
- `PUT /api/runs/{run_id}/parent`: gắn tay checkpoint cha cho run chạy ngoài web (chủ run hoặc admin).

Chỉ import `src.models` (ADR-009).
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query

from src.api.deps import check_access, get_access_guard, get_identity, get_lineage
from src.api.training_routes import _studio_errors
from src.models.access import AccessGuard
from src.models.auth import Identity
from src.models.training import LineageDetail, LineageReader, LineageSummary, RunParentRequest

router = APIRouter(tags=["training"])


@router.get("/lineages", response_model=list[LineageSummary])
def lineages(svc: LineageReader = Depends(get_lineage)) -> list[LineageSummary]:
    with _studio_errors():
        return svc.list()


@router.get("/lineage", response_model=LineageDetail)
def lineage(id: str = Query(min_length=1), svc: LineageReader = Depends(get_lineage)) -> LineageDetail:
    with _studio_errors():
        d = svc.get(id)
    if d is None:
        raise HTTPException(status_code=404, detail="model not found")
    return d


@router.get("/lineage-of", response_model=str | None)
def lineage_of(model_id: str = Query(min_length=1), svc: LineageReader = Depends(get_lineage)) -> str | None:
    with _studio_errors():
        return svc.of_model(model_id)


@router.put("/runs/{run_id}/parent", response_model=LineageDetail | None)
def set_run_parent(run_id: str, body: RunParentRequest, svc: LineageReader = Depends(get_lineage),
                   identity: Identity = Depends(get_identity),
                   guard: AccessGuard = Depends(get_access_guard)) -> LineageDetail | None:
    """Run này huấn luyện tiếp từ checkpoint nào (null = bỏ gắn tay, để app tự nhận ra từ điểm bắt đầu của run)."""
    check_access(guard, identity, "change", "run", run_id)
    if body.model_id:
        check_access(guard, identity, "use", "model", body.model_id)
    try:
        with _studio_errors():
            return svc.set_parent(run_id, body.model_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
