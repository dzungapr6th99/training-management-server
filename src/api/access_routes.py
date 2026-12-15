"""Quyền sở hữu và nhật ký thao tác (spec 006).

- `GET /api/access?kind=&id=`: chủ, danh sách chia sẻ, người gọi sửa / dùng được không.
- `GET /api/access/summary?kind=`: chủ và lần đổi cuối của mọi thứ cùng loại (bảng danh sách).
- `PUT /api/access/share`: chủ hoặc admin đặt danh sách email được chạy job trên thứ của mình.
- `PUT /api/access/owner`: chủ chuyển cho người khác; admin đổi / nhận chủ (kể cả thứ chưa có chủ).
- `GET /api/audit`: nhật ký (lọc theo người, đối tượng, mã request). Kỹ sư đã đăng nhập chỉ thấy request của mình.
- `PUT /api/access/scope`: đổi phạm vi xem / nhóm sở hữu; đặt public cần người duyệt của nhóm hoặc admin (spec 010).
- `GET|POST /api/groups`, `PATCH|DELETE /api/groups/{id}`, `PUT|DELETE /api/groups/{id}/members`: nhóm (spec 010).

Chỉ import `src.models` (ADR-009).
"""

from __future__ import annotations

import time

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response

from src.api.deps import get_access_guard, get_identity
from src.api.training_routes import _studio_errors
from src.models.access import (
    AccessDeniedError,
    AccessGuard,
    AuditEvent,
    Group,
    GroupCreate,
    GroupRename,
    MemberRequest,
    OwnerRequest,
    Ownership,
    ResourceInfo,
    ResourceKind,
    ScopeRequest,
    ShareRequest,
)
from src.models.auth import Identity, UsageInfo

router = APIRouter(tags=["access"])


def _call(fn, *args, **kwargs):
    try:
        with _studio_errors():
            return fn(*args, **kwargs)
    except AccessDeniedError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@router.get("/me/usage", response_model=UsageInfo)
def my_usage(request: Request, identity: Identity = Depends(get_identity)) -> UsageInfo:
    """GPU-giờ đã dùng trong tháng và hạn mức của người gọi (ADR-027). Hạn mức chỉ áp với tài khoản chỉ thuộc nhóm public."""
    st = request.app.state
    s = getattr(st, "settings", None)
    group = (getattr(s, "public_group", "") or "").strip() if s else ""
    period = time.strftime("%Y-%m-01T00:00:00")
    jobs, access = getattr(st, "job_runner", None), getattr(st, "access_guard", None)
    email = identity.email
    runners = getattr(st, "runner_service", None)
    own = runners.own_runner_ids(email) if runners is not None and email and hasattr(runners, "own_runner_ids") else set()
    used, active = (jobs.gpu_usage(email, period, own) if jobs is not None and email and hasattr(jobs, "gpu_usage")
                    else (0.0, 0))
    limited = bool(group and email and access is not None and not identity.admin and access.public_only(email, group))
    return UsageInfo(email=email, period_start=period, gpu_hours_used=used, active_jobs=active, limited=limited,
                     gpu_hours_quota=s.public_gpu_hours_per_month if limited else None,
                     max_active_jobs=s.public_max_active_jobs if limited else None)


@router.get("/access", response_model=Ownership)
def access(kind: ResourceKind, id: str = Query(min_length=1), guard: AccessGuard = Depends(get_access_guard),
           identity: Identity = Depends(get_identity)) -> Ownership:
    """Chủ của một robot / dataset / run / model / job, và người gọi làm gì được với nó."""
    return _call(guard.describe, identity, kind, id)


@router.get("/access/summary", response_model=list[ResourceInfo])
def access_summary(kind: ResourceKind, guard: AccessGuard = Depends(get_access_guard)) -> list[ResourceInfo]:
    """Chủ và lần đổi cuối của mọi robot / dataset / model… cùng loại (cột "Người tạo", "Lần cập nhật cuối")."""
    return _call(guard.summary, kind)


@router.put("/access/share", response_model=Ownership)
def access_share(body: ShareRequest, guard: AccessGuard = Depends(get_access_guard),
                 identity: Identity = Depends(get_identity)) -> Ownership:
    """Thay danh sách email được chạy job (train / đánh giá / test sim / cổng 2) trên thứ này. Chủ hoặc admin."""
    return _call(guard.share, identity, body)


@router.put("/access/owner", response_model=Ownership)
def access_owner(body: OwnerRequest, guard: AccessGuard = Depends(get_access_guard),
                 identity: Identity = Depends(get_identity)) -> Ownership:
    """Đổi chủ: chủ hiện tại hoặc admin; thứ chưa có chủ chỉ admin nhận."""
    return _call(guard.set_owner, identity, body)


@router.get("/audit", response_model=list[AuditEvent])
def audit(actor: str | None = None, kind: str | None = None, target: str | None = None,
          request_id: str | None = None, limit: int = Query(default=200, ge=1, le=1000),
          guard: AccessGuard = Depends(get_access_guard), identity: Identity = Depends(get_identity)) -> list[AuditEvent]:
    """Nhật ký thao tác, mới nhất trước. `request_id` = một cú bấm và mọi bước job nó tạo ra."""
    return _call(guard.list_audit, identity, actor=actor, kind=kind, target=target, request_id=request_id, limit=limit)


@router.put("/access/scope", response_model=Ownership)
def access_scope(body: ScopeRequest, guard: AccessGuard = Depends(get_access_guard),
                 identity: Identity = Depends(get_identity)) -> Ownership:
    """Đổi ai xem được (riêng / nhóm / public) và nhóm sở hữu. Đặt hay bỏ public: người duyệt của nhóm hoặc admin."""
    return _call(guard.set_scope, identity, body)


@router.get("/groups", response_model=list[Group])
def groups(guard: AccessGuard = Depends(get_access_guard), identity: Identity = Depends(get_identity)) -> list[Group]:
    """Nhóm người gọi thuộc, kèm thành viên; admin thấy mọi nhóm."""
    return _call(guard.list_groups, identity)


@router.post("/groups", response_model=Group, status_code=201)
def create_group(body: GroupCreate, guard: AccessGuard = Depends(get_access_guard),
                 identity: Identity = Depends(get_identity)) -> Group:
    """Tạo nhóm (admin)."""
    return _call(guard.create_group, identity, body)


@router.patch("/groups/{group_id}", response_model=Group)
def rename_group(group_id: str, body: GroupRename, guard: AccessGuard = Depends(get_access_guard),
                 identity: Identity = Depends(get_identity)) -> Group:
    """Đổi tên nhóm (admin)."""
    return _call(guard.rename_group, identity, group_id, body)


@router.delete("/groups/{group_id}", status_code=204)
def delete_group(group_id: str, guard: AccessGuard = Depends(get_access_guard),
                 identity: Identity = Depends(get_identity)) -> Response:
    """Xóa nhóm không còn sở hữu dữ liệu (admin); nhóm mặc định không xóa được."""
    _call(guard.delete_group, identity, group_id)
    return Response(status_code=204)


@router.put("/groups/{group_id}/members", response_model=Group)
def set_member(group_id: str, body: MemberRequest, guard: AccessGuard = Depends(get_access_guard),
               identity: Identity = Depends(get_identity)) -> Group:
    """Thêm thành viên hoặc đổi quyền trong nhóm (quản lý của nhóm hoặc admin)."""
    return _call(guard.set_member, identity, group_id, body)


@router.delete("/groups/{group_id}/members", response_model=Group)
def remove_member(group_id: str, email: str = Query(min_length=1), guard: AccessGuard = Depends(get_access_guard),
                  identity: Identity = Depends(get_identity)) -> Group:
    """Bớt thành viên (quản lý của nhóm hoặc admin); nhóm phải còn ít nhất một quản lý."""
    return _call(guard.remove_member, identity, group_id, email)
