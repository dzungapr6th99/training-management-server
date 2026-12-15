"""Quyền sở hữu và nhật ký thao tác (spec 006); nhóm người dùng và phạm vi xem (spec 010).

Luật:
- Chỉ áp khi biết người gọi (đăng nhập Cloudflare Access, có email). Chế độ dev / máy local: không kiểm, nhưng vẫn ghi
  nhật ký với người gọi là `local`.
- Mỗi thứ tạo từ web có chủ là người tạo: robot, dataset (job sinh dữ liệu), run (job train; model của run thuộc chủ run),
  model đăng ký tay, job. Thứ có sẵn trên đĩa hay tạo ngoài web không có chủ: ai cũng dùng / sửa được, admin nhận chủ.
- Xem: mọi người. Sửa / xóa / khôi phục / gán / hủy job: chủ hoặc admin. Chạy job trên thứ của người khác (train trên
  dataset, đánh giá / test sim / cổng 2 trên model): chủ, người được chia sẻ, hoặc admin.
- Spec 010 thêm: mỗi đối tượng thuộc một nhóm và có phạm vi xem `private` / `group` / `public`; danh sách và trang chi
  tiết chỉ trả thứ người gọi xem được; người duyệt của nhóm duyệt checkpoint và đặt public dữ liệu của nhóm. Đối tượng
  chưa có phạm vi thuộc nhóm mặc định `lab`.
- Nhật ký chỉ thêm dòng: mỗi lệnh ghi (ai, lúc nào, route, đối tượng, kết quả, mã request) và mỗi bước đời của job
  (vào hàng, chạy, xong) cùng mã request, để lần từ cú bấm tới kết quả.
"""

from __future__ import annotations

from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from src.models.auth import GroupRole, Identity, MyGroup

ResourceKind = Literal["robot", "dataset", "run", "model", "job", "task", "eval"]
Op = Literal["change", "use"]
Visibility = Literal["private", "group", "public"]
DEFAULT_GROUP = "lab"
Outcome = Literal["ok", "denied", "rejected", "error"]


class AccessDeniedError(Exception):
    """403: người gọi không phải chủ / không được chia sẻ."""


class Ownership(BaseModel):
    kind: ResourceKind
    id: str
    owner: str | None = Field(default=None, description="Email chủ; null = chưa có chủ (ai cũng dùng được)")
    owner_from: str | None = Field(default=None, description="Chủ lấy từ đâu, vd. model thuộc chủ của run 'act_x'")
    created: str | None = None
    shared_with: list[str] = Field(default_factory=list)
    can_change: bool = Field(description="Người gọi sửa / xóa / chia sẻ được không")
    can_use: bool = Field(description="Người gọi chạy job trên nó được không")
    enforced: bool = Field(description="false: máy local / chế độ dev, không kiểm quyền")
    group_id: str = Field(default=DEFAULT_GROUP, description="Nhóm sở hữu (spec 010); chưa đặt thì là nhóm mặc định")
    visibility: Visibility = Field(default="group", description="Ai xem được: chủ / thành viên nhóm / mọi người")
    can_view: bool = Field(default=True, description="Người gọi xem được không")
    can_publish: bool = Field(default=False, description="Người gọi đặt / bỏ public được không (người duyệt của nhóm, admin)")
    can_review: bool = Field(default=False, description="Model / run: người gọi duyệt được checkpoint này không")


class ResourceInfo(BaseModel):
    """`GET /api/access/summary?kind=`: chủ và lần đổi cuối của mọi thứ cùng loại, cho cột "Người tạo" / "Lần cập nhật
    cuối" của các bảng. Thứ có sẵn chưa ai nhận và chưa sửa trên web thì không có dòng."""

    kind: ResourceKind
    id: str
    owner: str | None = Field(default=None, description="Email chủ (người tạo, hoặc người được chuyển / admin đặt)")
    created: str | None = Field(default=None, description="Lúc có chủ (tạo / tải lên trên web)")
    last_change: str | None = Field(default=None, description="Lần ghi thành công gần nhất trong nhật ký (sửa, chia sẻ…)")


class ShareRequest(BaseModel):
    kind: ResourceKind
    id: str = Field(min_length=1, max_length=200)
    emails: list[str] = Field(default_factory=list, max_length=50, description="Thay toàn bộ danh sách chia sẻ")


class OwnerRequest(BaseModel):
    kind: ResourceKind
    id: str = Field(min_length=1, max_length=200)
    owner: str = Field(min_length=3, max_length=200, description="Email chủ mới")


class ScopeRequest(BaseModel):
    kind: ResourceKind
    id: str = Field(min_length=1, max_length=200)
    visibility: Visibility
    group_id: str | None = Field(default=None, description="Chuyển sang nhóm khác; bỏ trống thì giữ nhóm hiện tại")


class GroupMember(BaseModel):
    email: str
    role: GroupRole
    added: str


class Group(BaseModel):
    id: str
    name: str
    created: str
    members: list[GroupMember] = Field(default_factory=list)
    my_role: GroupRole | None = Field(default=None, description="Quyền của người gọi trong nhóm; null = không thuộc nhóm")


class GroupCreate(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{1,39}$", description="Mã nhóm: chữ thường, số, '-' hoặc '_'")
    name: str = Field(min_length=1, max_length=80)


class GroupRename(BaseModel):
    name: str = Field(min_length=1, max_length=80)


class MemberRequest(BaseModel):
    email: str = Field(min_length=1, max_length=200)
    role: GroupRole = "member"


class AuditEvent(BaseModel):
    id: int
    at: str
    request_id: str | None = None
    actor: str = Field(description="Email, `local` (chế độ dev) hoặc `system` (worker job)")
    role: str | None = None
    action: str = Field(description="Tên route (vd. start_train) hoặc bước job (job.queued / job.started / job.finished)")
    method: str | None = None
    path: str | None = None
    kind: str | None = None
    target: str | None = None
    outcome: Outcome
    status_code: int | None = None
    duration_ms: int | None = None
    detail: dict[str, Any] | None = None


class AccessGuard(Protocol):
    def enforced(self, identity: Identity) -> bool: ...
    def note(self, **kv: Any) -> None: ...  # thêm vào dòng nhật ký của request đang chạy
    def require(self, identity: Identity, op: Op, kind: ResourceKind, target: str) -> None: ...
    def claim(self, identity: Identity, kind: ResourceKind, target: str) -> None: ...
    def describe(self, identity: Identity, kind: ResourceKind, target: str) -> Ownership: ...
    def share(self, identity: Identity, req: ShareRequest) -> Ownership: ...
    def set_owner(self, identity: Identity, req: OwnerRequest) -> Ownership: ...
    def list_audit(self, identity: Identity, *, actor: str | None = None, kind: str | None = None,
                   target: str | None = None, request_id: str | None = None, limit: int = 200) -> list[AuditEvent]: ...
    def summary(self, kind: ResourceKind) -> list[ResourceInfo]: ...
    # spec 010
    def my_groups(self, identity: Identity) -> list[MyGroup]: ...
    def is_guest(self, identity: Identity) -> bool: ...
    def can_view(self, identity: Identity, kind: ResourceKind, target: str) -> bool: ...
    def visible_ids(self, identity: Identity, kind: ResourceKind, ids: list[str]) -> set[str]: ...
    def team_ids(self, identity: Identity, kind: ResourceKind, ids: list[str]) -> set[str]: ...
    def can_review(self, identity: Identity, model_id: str) -> bool: ...
    def set_scope(self, identity: Identity, req: ScopeRequest) -> Ownership: ...
    def list_groups(self, identity: Identity) -> list[Group]: ...
    def create_group(self, identity: Identity, req: GroupCreate) -> Group: ...
    def rename_group(self, identity: Identity, group_id: str, req: GroupRename) -> Group: ...
    def delete_group(self, identity: Identity, group_id: str) -> None: ...
    def set_member(self, identity: Identity, group_id: str, req: MemberRequest) -> Group: ...
    def remove_member(self, identity: Identity, group_id: str, email: str) -> Group: ...
