"""Nhập robot, kịch bản, dataset, checkpoint từ Hugging Face (spec 011, ADR-024).

- `POST /api/imports/inspect`: ghim commit, đọc file nhận diện, liên kết và các phép kiểm. Không ghi gì.
- `POST /api/imports`: kiểm lại ở đúng commit, có phép chặn thì 409; không thì tải về và đăng ký. Robot và dataset thuộc
  người nhập (spec 006, phạm vi nhóm của họ); checkpoint thì run của nó thuộc người nhập, như gói nộp.
- `GET /api/imports?kind=`: những gì đã nhập (kho @ commit, tác vụ, kết quả kiểm lúc nhập), để danh sách ghi nguồn.

Robot và kịch bản chỉ admin nhập (chúng định nghĩa tác vụ, ADR-023); dataset, checkpoint thì thành viên nhóm (khách bị chặn ghi ở
middleware). Chỉ import `src.models` (ADR-009).
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query

from src.api.deps import forbid_in_demo, get_access_guard, get_hf_importer, get_identity
from src.api.training_routes import _studio_errors
from src.models.access import AccessGuard
from src.models.auth import Identity
from src.models.hf_import import (
    HfImporter,
    ImportInspectRequest,
    ImportKind,
    ImportPreview,
    ImportRecord,
    ImportRequest,
)

router = APIRouter(tags=["imports"])
ADMIN_ONLY = {"robot": "robot", "scenario": "kịch bản"}


def _require_rights(kind: ImportKind, identity: Identity, guard: AccessGuard) -> None:
    if kind in ADMIN_ONLY and guard.enforced(identity) and not identity.admin:
        raise HTTPException(status_code=403, detail=f"Chỉ admin nhập được {ADMIN_ONLY[kind]}: "
                            "robot và kịch bản định nghĩa tác vụ (ADR-023).")


@router.post("/imports/inspect", response_model=ImportPreview, dependencies=[Depends(forbid_in_demo)])
def inspect_import(
    req: ImportInspectRequest,
    svc: HfImporter = Depends(get_hf_importer),
    identity: Identity = Depends(get_identity),
    guard: AccessGuard = Depends(get_access_guard),
) -> ImportPreview:
    """Xem trước một kho: loại, commit đã ghim, tác vụ và robot liên kết, các phép kiểm (Khớp / Cảnh báo / Chặn)."""
    _require_rights(req.kind, identity, guard)
    with _studio_errors():
        return svc.inspect(req, email=identity.email)


@router.post("/imports", response_model=ImportRecord, status_code=201, dependencies=[Depends(forbid_in_demo)])
def run_import(
    req: ImportRequest,
    svc: HfImporter = Depends(get_hf_importer),
    identity: Identity = Depends(get_identity),
    guard: AccessGuard = Depends(get_access_guard),
) -> ImportRecord:
    """Tải kho ở đúng commit đã xem trước và đăng ký vào app. Còn phép chặn thì 409 kèm lý do."""
    _require_rights(req.kind, identity, guard)
    guard.note(kind=req.kind, target=f"{req.repo}@{req.commit[:12]}")
    with _studio_errors():
        record = svc.run(req, email=identity.email)
    if req.kind in ("robot", "dataset"):
        guard.claim(identity, req.kind, record.local_id)
    elif req.kind == "checkpoint":
        guard.claim(identity, "run", record.local_id.split("/", 1)[0])
    return record


@router.get("/imports", response_model=list[ImportRecord])
def list_imports(
    kind: ImportKind | None = Query(default=None),
    svc: HfImporter = Depends(get_hf_importer),
) -> list[ImportRecord]:
    """Những gì đã nhập từ Hugging Face, mới nhất trước."""
    with _studio_errors():
        return svc.records(kind)
