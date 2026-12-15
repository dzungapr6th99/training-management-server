"""Cài đặt riêng của người dùng (luật ở `src/models/user_settings.py`): token Hugging Face, lưu mã hóa cạnh quyền sở hữu
(Neon khi có `DATABASE_URL`, không thì SQLite), khóa cho ba tài khoản mặc định.

Khóa mã hóa: `SECRET_ENCRYPTION_KEY` (khóa Fernet), không có thì suy ra từ `AUTH_SESSION_SECRET`. Thiếu cả hai thì không
lưu được token (503), app vẫn chạy với `HF_TOKEN`. Đổi khóa làm token đã lưu không đọc được nữa: người dùng đặt lại.
"""

from __future__ import annotations

import base64
import hashlib
import time
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken

from src.models.auth import Identity
from src.models.training import StudioActionError
from src.models.user_settings import HfTokenStatus, UserSettings
from src.services.sql_backend import SqlBackend

_SCHEMA = """
CREATE TABLE IF NOT EXISTS user_secret (
  email TEXT NOT NULL, name TEXT NOT NULL, ciphertext TEXT NOT NULL, last4 TEXT NOT NULL, updated TEXT NOT NULL,
  PRIMARY KEY (email, name)
);
"""
HF = "hf_token"


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def fernet_key(explicit: str | None, session_secret: str | None) -> bytes | None:
    if explicit and explicit.strip():
        return explicit.strip().encode()
    if session_secret and session_secret.strip():
        digest = hashlib.sha256(b"grasptransfer/user-secret/v1:" + session_secret.strip().encode()).digest()
        return base64.urlsafe_b64encode(digest)
    return None


class UserSettingsService:
    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        database_url: str | None = None,
        database_url_unpooled: str | None = None,
        app_hf_token: str | None = None,
        key: bytes | None = None,
        default_accounts: tuple[str, ...] = ("admin", "engineer", "reviewer"),
    ):
        self._db = SqlBackend(db_path, sqlite_schema=_SCHEMA, postgres_schema=_SCHEMA, database_url=database_url,
                              database_url_unpooled=database_url_unpooled)
        self.app_hf_token = (app_hf_token or "").strip() or None
        self._fernet = Fernet(key) if key else None
        self.default_accounts = {a.strip().lower() for a in default_accounts if a.strip()}

    # ------------------------------------------------------------------------------------------ luật
    def _locked(self, identity: Identity) -> str | None:
        email = (identity.email or "").lower()
        if not email:
            return "Chưa đăng nhập: app dùng HF_TOKEN của máy chủ."
        if email in self.default_accounts:
            return "Tài khoản mặc định của lab dùng HF_TOKEN của app, không đặt token riêng."
        return None

    def _row(self, email: str) -> dict | None:
        with self._db.session() as con:
            r = con.execute("SELECT ciphertext, last4, updated FROM user_secret WHERE email=? AND name=?",
                            (email.lower(), HF)).fetchone()
        return dict(r) if r else None

    # ------------------------------------------------------------------------------------------ API
    def settings(self, identity: Identity) -> UserSettings:
        locked = self._locked(identity)
        row = None if locked else self._row(identity.email or "")
        if row:
            status = HfTokenStatus(source="user", last4=row["last4"], locked=False, updated=row["updated"])
        elif self.app_hf_token:
            status = HfTokenStatus(source="app", last4=self.app_hf_token[-4:], locked=bool(locked), locked_reason=locked)
        else:
            reason = f"{locked} Máy chủ chưa đặt HF_TOKEN nên job cần Hugging Face sẽ dùng token riêng của runner." if locked else None
            status = HfTokenStatus(source="none", locked=bool(locked), locked_reason=reason)
        return UserSettings(hf_token=status)

    def set_hf_token(self, identity: Identity, token: str) -> UserSettings:
        locked = self._locked(identity)
        if locked:
            raise StudioActionError(403, locked)
        if self._fernet is None:
            raise StudioActionError(503, "Máy chủ chưa cấu hình khóa mã hóa (SECRET_ENCRYPTION_KEY hoặc AUTH_SESSION_SECRET)")
        token = token.strip()
        with self._db.session() as con:
            con.execute("INSERT INTO user_secret (email, name, ciphertext, last4, updated) VALUES (?,?,?,?,?) "
                        "ON CONFLICT (email, name) DO UPDATE SET ciphertext=excluded.ciphertext, last4=excluded.last4, "
                        "updated=excluded.updated",
                        ((identity.email or "").lower(), HF, self._fernet.encrypt(token.encode()).decode(), token[-4:],
                         _now()))
        return self.settings(identity)

    def clear_hf_token(self, identity: Identity) -> UserSettings:
        locked = self._locked(identity)
        if locked:
            raise StudioActionError(403, locked)
        with self._db.session() as con:
            con.execute("DELETE FROM user_secret WHERE email=? AND name=?", ((identity.email or "").lower(), HF))
        return self.settings(identity)

    def user_hf_token(self, email: str | None) -> str | None:
        """Token riêng đã giải mã của một người (cho runner riêng của họ). Tài khoản mặc định, chưa đặt, hay khóa sai: None."""
        if not email or email.lower() in self.default_accounts or self._fernet is None:
            return None
        row = self._row(email)
        if not row:
            return None
        try:
            return self._fernet.decrypt(row["ciphertext"].encode()).decode()
        except InvalidToken:  # khóa đã đổi: coi như chưa đặt
            return None
