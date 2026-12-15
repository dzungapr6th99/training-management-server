"""Người đang gọi API và vai trò của họ (FR7).

Hai cách xác định, chọn bằng `AUTH_MODE`: `dev` đọc header X-Role (công tắc trên giao diện, không phải bảo mật) và
`cloudflare` đọc JWT do Cloudflare Access gắn vào mọi request đi qua tunnel. Route chỉ biết Protocol ở đây; cách hiện
thực nằm ở `src/services/auth_service.py`, `main.py` nối vào `app.state.identity`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal, Protocol

from pydantic import BaseModel, Field

AuthMode = Literal["dev", "cloudflare", "fixed", "otp"]
Role = Literal["engineer", "reviewer"]


GroupRole = Literal["member", "reviewer", "manager"]


class MyGroup(BaseModel):
    """Một nhóm người gọi thuộc và quyền của họ trong nhóm (spec 010)."""

    id: str
    name: str
    role: GroupRole


class Identity(BaseModel):
    """Người gọi: email (chỉ có khi đăng nhập thật) và vai trò."""

    mode: AuthMode = Field(description="dev: vai trò chọn trên giao diện; cloudflare/fixed: theo đăng nhập")
    email: str | None = Field(default=None, description="Email hoặc tên tài khoản đã đăng nhập")
    role: Role
    admin: bool = Field(default=False, description="Admin của lab (ADMIN_EMAILS): đổi chủ, sửa mọi thứ, kiêm người duyệt (spec 006)")
    groups: list[MyGroup] = Field(
        default_factory=list,
        description="Nhóm người gọi thuộc (spec 010); chỉ điền ở GET /api/me khi có đăng nhập. Rỗng = khách",
    )


class LoginRequest(BaseModel):
    """Đăng nhập bằng tài khoản cố định (AUTH_MODE=fixed)."""

    username: str = Field(min_length=1)
    password: str = Field(min_length=1)


class OtpRequestBody(BaseModel):
    """Yêu cầu gửi mã OTP đăng nhập tới email (tự tạo tài khoản nếu chưa có)."""

    email: str = Field(min_length=3, max_length=254)


class OtpRequestResponse(BaseModel):
    ok: bool = True
    email: str
    expires_in_seconds: int
    delivery: Literal["smtp", "dev_log"]
    dev_code: str | None = None


class OtpVerifyBody(BaseModel):
    """Xác thực mã OTP 6 chữ số để đăng nhập."""

    email: str = Field(min_length=3, max_length=254)
    code: str = Field(min_length=4, max_length=12)
    accept_terms: bool = Field(default=False, description="Đồng ý điều khoản dữ liệu (TERMS_TEXT); bắt buộc khi tạo tài khoản mới")


# Điều khoản dữ liệu khi tự đăng ký (ADR-027). Đổi nội dung thì đổi TERMS_VERSION: lưu phiên bản người dùng đã đồng ý.
TERMS_VERSION = "2026-12-13"
TERMS_TEXT = ("Tôi đồng ý cho GraspTransfer lưu và dùng dữ liệu tôi đưa lên (dataset, checkpoint, kết quả đánh giá) để vận hành "
              "dịch vụ và cải thiện mô hình; dataset có thể được công khai trên kho Hugging Face của dự án. Tài khoản tự đăng ký "
              "dùng GPU trong hạn mức hằng tháng.")


class TermsInfo(BaseModel):
    version: str
    text: str


class UsageInfo(BaseModel):
    """GPU đã dùng trên máy của lab trong tháng và hạn mức (chỉ áp với tài khoản chỉ thuộc nhóm public). Job trên runner riêng
    hay Colab của người dùng (self-hosted) không tính."""

    email: str | None
    period_start: str
    gpu_hours_used: float
    active_jobs: int
    limited: bool = Field(description="True nếu tài khoản chỉ thuộc nhóm public (áp hạn mức)")
    gpu_hours_quota: float | None = None
    max_active_jobs: int | None = None


class AccountSummary(BaseModel):
    """Tài khoản đã đăng nhập bằng email (AUTH_MODE=otp)."""

    email: str
    role: Role
    admin: bool = False
    created_at: str
    last_login_at: str | None = None


class AccountRoleUpdateBody(BaseModel):
    """Admin phân quyền cho một tài khoản email."""

    role: Role
    admin: bool = False


class AuthError(Exception):
    """Không xác định được người gọi: chưa đăng nhập, phiên hết hạn hoặc không kiểm được chữ ký."""

    def __init__(self, detail: str, status_code: int = 401):
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code


class IdentityResolver(Protocol):
    mode: AuthMode

    def resolve(self, headers: Mapping[str, str]) -> Identity: ...


class Features(BaseModel):
    """Tính năng bật trên bản đang chạy: giao diện làm mờ nút của tính năng tắt (backend cũng chặn)."""

    demo: bool = Field(description="Bản demo: không thêm tác vụ, không sinh hay tải dataset lên")
    auth_mode: AuthMode = Field(default="dev", description="Chế độ xác thực của backend")
    gpu_minutes: int | None = Field(default=None, description="Bản demo: phút GPU tối đa mỗi job (quá thì tự dừng)")
    max_gpu_jobs: int | None = Field(default=None, description="Bản demo: số job GPU tối đa đang chạy hoặc chờ")
    max_train_steps: int | None = Field(default=None, description="Bản demo: số bước train tối đa")
    max_train_batch: int | None = Field(default=None, description="Bản demo: batch train tối đa")


DEMO_DISABLED = "Tính năng không có trên bản demo"
# Bản demo chỉ chạy lựa chọn nhẹ: train tới mức "Thử nhanh" của form, kiểm theo quy trình nhẹ (`TestFlow.light`).
DEMO_MAX_TRAIN_STEPS = 2000
DEMO_MAX_TRAIN_BATCH = 8
DEMO_HEAVY = "Bản demo chỉ chạy lựa chọn nhẹ"


def demo_disabled_reason(demo_mode: bool) -> str | None:
    """Luật chung cho tính năng tạo mới trên bản demo (sinh dữ liệu, đánh giá, train shelf-local): API (`forbid_in_demo`),
    lối duyệt qua chat của local agent và tool chạy job của copilot dùng cùng một luật. None = được chạy."""
    return DEMO_DISABLED if demo_mode else None


def demo_heavy_train_reason(demo_mode: bool, steps: int, batch_size: int) -> str | None:
    """Bản demo chỉ train tới mức "Thử nhanh" của form. None = được chạy."""
    if demo_mode and (steps > DEMO_MAX_TRAIN_STEPS or batch_size > DEMO_MAX_TRAIN_BATCH):
        return f"{DEMO_HEAVY}: train tối đa {DEMO_MAX_TRAIN_STEPS:,} bước, batch {DEMO_MAX_TRAIN_BATCH}".replace(",", ".")
    return None
