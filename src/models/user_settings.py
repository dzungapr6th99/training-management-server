"""Cài đặt riêng của người dùng: token Hugging Face (ADR-020: dataset và checkpoint đồng bộ qua kho Hugging Face do người
dùng chọn).

Luật:
- Token lưu mã hóa (Fernet), không bao giờ trả lại nguyên văn: API chỉ báo có hay không và 4 ký tự cuối.
- Ba tài khoản mặc định (`admin`, `engineer`, `reviewer`) và chế độ dev bị khóa: luôn dùng `HF_TOKEN` của app.
- Token của người dùng chỉ được gửi tới GPU runner riêng của chính họ (chủ runner = chủ job), cho job của họ; runner dùng
  chung của lab hay của người khác vẫn dùng token riêng của runner.
"""

from __future__ import annotations

from typing import Literal, Protocol

from pydantic import BaseModel, Field

from src.models.auth import Identity

TokenSource = Literal["user", "app", "none"]


class HfTokenStatus(BaseModel):
    source: TokenSource = Field(description="Token đang dùng cho bạn: của bạn, của app (HF_TOKEN), hay chưa có")
    last4: str | None = Field(default=None, description="4 ký tự cuối của token đang dùng (không bao giờ trả cả token)")
    locked: bool = Field(description="Không đặt được token riêng: tài khoản mặc định hoặc chưa đăng nhập")
    locked_reason: str | None = None
    updated: str | None = Field(default=None, description="Lần đặt token riêng gần nhất")


class UserSettings(BaseModel):
    hf_token: HfTokenStatus


class HfTokenRequest(BaseModel):
    token: str = Field(min_length=8, max_length=200, pattern=r"^hf_[A-Za-z0-9]+$",
                       description="Token Hugging Face (bắt đầu bằng hf_)")


class UserSettingsStore(Protocol):
    def settings(self, identity: Identity) -> UserSettings: ...
    def set_hf_token(self, identity: Identity, token: str) -> UserSettings: ...
    def clear_hf_token(self, identity: Identity) -> UserSettings: ...
