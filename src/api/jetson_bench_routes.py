"""Đo bundle trên Jetson (ADR-025).

- `POST /api/jetson-bench`: tạo job `jetson_bench`; runner trong lab có `[jetson]` (khả năng `jetson_ssh`) nhận và đo
  qua SSH. Khách bị chặn ghi ở middleware; bản demo không tạo job.
- `GET /api/jetson-bench?bundle_id=`: kết quả đã đo (Neon), mới nhất trước.

Chỉ import `src.models` (ADR-009).
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from src.api.deps import forbid_in_demo, get_identity, get_jetson_bench
from src.api.training_routes import _studio_errors
from src.models.auth import Identity
from src.models.jetson_bench import JetsonBenchManager, JetsonBenchQueued, JetsonBenchRecord, JetsonBenchRequest

router = APIRouter(prefix="/jetson-bench", tags=["jetson-bench"])


@router.post("", response_model=JetsonBenchQueued, status_code=202, dependencies=[Depends(forbid_in_demo)])
def submit_jetson_bench(
    req: JetsonBenchRequest,
    identity: Identity = Depends(get_identity),
    svc: JetsonBenchManager = Depends(get_jetson_bench),
) -> JetsonBenchQueued:
    with _studio_errors():
        return JetsonBenchQueued(job_id=svc.submit(identity, req))


@router.get("", response_model=list[JetsonBenchRecord])
def list_jetson_bench(
    bundle_id: str | None = Query(default=None),
    svc: JetsonBenchManager = Depends(get_jetson_bench),
) -> list[JetsonBenchRecord]:
    return svc.records(bundle_id)
