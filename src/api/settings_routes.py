"""Cài đặt riêng của người dùng (luật ở `src/models/user_settings.py`).

- `GET /api/me/settings`: token Hugging Face đang dùng cho bạn (của bạn / của app), 4 ký tự cuối, có bị khóa không.
- `PUT /api/me/hf-token`: đặt token riêng (lưu mã hóa). Tài khoản mặc định bị khóa (403).
- `DELETE /api/me/hf-token`: bỏ token riêng, quay về token của app.

Chỉ import `src.models` (ADR-009).
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from src.api.deps import get_identity, get_user_settings
from src.models.auth import Identity
from src.models.training import StudioActionError
from src.models.user_settings import HfTokenRequest, UserSettings, UserSettingsStore

router = APIRouter(tags=["settings"])


def _call(fn, *args):
    try:
        return fn(*args)
    except StudioActionError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@router.get("/me/settings", response_model=UserSettings)
def my_settings(svc: UserSettingsStore = Depends(get_user_settings),
                identity: Identity = Depends(get_identity)) -> UserSettings:
    """Cài đặt của người đang dùng app. Không bao giờ trả nguyên token."""
    return _call(svc.settings, identity)


@router.put("/me/hf-token", response_model=UserSettings)
def set_hf_token(body: HfTokenRequest, svc: UserSettingsStore = Depends(get_user_settings),
                 identity: Identity = Depends(get_identity)) -> UserSettings:
    """Đặt token Hugging Face riêng: dùng cho job của bạn khi chạy trên GPU runner riêng của bạn."""
    return _call(svc.set_hf_token, identity, body.token)


@router.delete("/me/hf-token", response_model=UserSettings)
def clear_hf_token(svc: UserSettingsStore = Depends(get_user_settings),
                   identity: Identity = Depends(get_identity)) -> UserSettings:
    """Bỏ token riêng; job của bạn quay về token của app / của runner."""
    return _call(svc.clear_hf_token, identity)
