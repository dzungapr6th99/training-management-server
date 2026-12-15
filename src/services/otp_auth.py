"""Đăng nhập bằng Email OTP (`AUTH_MODE=otp`): gửi mã 6 chữ số qua SMTP (hoặc log local), tự tạo account khi chưa có."""

from __future__ import annotations

import hashlib
import hmac
import logging
import re
import secrets
import smtplib
import sqlite3
import time
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from email.message import EmailMessage
from http.cookies import SimpleCookie
from pathlib import Path

import jwt

from src.models.auth import TERMS_VERSION, AccountSummary, AuthError, Identity, OtpRequestResponse, Role
from src.services.pg_store import PostgresStore

logger = logging.getLogger(__name__)

SESSION_COOKIE = "gt_session"
MAX_OTP_ATTEMPTS = 5
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

_ACCOUNT_SCHEMA = """
CREATE TABLE IF NOT EXISTS account (
  email TEXT PRIMARY KEY,
  role TEXT NOT NULL DEFAULT 'engineer',
  admin INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL,
  last_login_at TEXT
);
CREATE TABLE IF NOT EXISTS otp_code (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  email TEXT NOT NULL,
  code_hash TEXT NOT NULL,
  expires_at INTEGER NOT NULL,
  attempts INTEGER NOT NULL DEFAULT 0,
  used_at INTEGER,
  created_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_otp_email ON otp_code(email, id);
CREATE TABLE IF NOT EXISTS account_terms (
  email TEXT PRIMARY KEY,
  version TEXT NOT NULL,
  accepted_at TEXT NOT NULL
);
"""

_PG_ACCOUNT_SCHEMA = """
CREATE TABLE IF NOT EXISTS account (
  email TEXT PRIMARY KEY,
  role TEXT NOT NULL DEFAULT 'engineer',
  admin INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL,
  last_login_at TEXT
);
CREATE TABLE IF NOT EXISTS otp_code (
  id BIGSERIAL PRIMARY KEY,
  email TEXT NOT NULL,
  code_hash TEXT NOT NULL,
  expires_at BIGINT NOT NULL,
  attempts INTEGER NOT NULL DEFAULT 0,
  used_at BIGINT,
  created_at BIGINT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_otp_email ON otp_code(email, id);
CREATE TABLE IF NOT EXISTS account_terms (
  email TEXT PRIMARY KEY,
  version TEXT NOT NULL,
  accepted_at TEXT NOT NULL
);
"""


@dataclass(frozen=True)
class SmtpConfig:
    host: str | None = None
    port: int = 587
    user: str | None = None
    password: str | None = None
    sender: str | None = None
    use_tls: bool = True


def _normalize_email(raw: str) -> str:
    email = raw.strip().lower()
    if not _EMAIL_RE.match(email):
        raise AuthError("Địa chỉ email không hợp lệ", 400)
    return email


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _get_header(headers: Mapping[str, str], name: str) -> str:
    val = headers.get(name)
    if val is None:
        val = next((v for k, v in headers.items() if k.lower() == name), "")
    return (val or "").strip()


def send_otp_via_smtp(cfg: SmtpConfig, to_email: str, code: str, ttl_seconds: int) -> None:
    if not cfg.host:
        raise RuntimeError("SMTP chưa được cấu hình")
    msg = EmailMessage()
    msg["Subject"] = f"[GraspTransfer] Mã đăng nhập OTP của bạn: {code}"
    msg["From"] = cfg.sender or cfg.user or "no-reply@grasptransfer.local"
    msg["To"] = to_email
    minutes = max(1, ttl_seconds // 60)
    msg.set_content(
        f"Mã xác thực đăng nhập GraspTransfer của bạn là: {code}\n\n"
        f"Mã có hiệu lực trong {minutes} phút. Nếu bạn không yêu cầu đăng nhập, hãy bỏ qua email này.\n"
    )
    if cfg.port == 465:
        with smtplib.SMTP_SSL(cfg.host, cfg.port, timeout=15) as server:
            if cfg.user and cfg.password:
                server.login(cfg.user, cfg.password)
            server.send_message(msg)
    else:
        with smtplib.SMTP(cfg.host, cfg.port, timeout=15) as server:
            if cfg.use_tls:
                server.starttls()
            if cfg.user and cfg.password:
                server.login(cfg.user, cfg.password)
            server.send_message(msg)


class OtpAccountsIdentity:
    """Quản lý tài khoản theo email + xác thực OTP + phiên JWT cookie `gt_session`."""

    mode = "otp"

    def __init__(
        self,
        db_path: Path,
        *,
        database_url: str | None = None,
        database_url_unpooled: str | None = None,
        secret: str = "",
        reviewer_emails: Iterable[str] = (),
        admin_emails: Iterable[str] = (),
        password_accounts: Iterable[tuple[str, str, Role, bool]] = (),
        smtp: SmtpConfig | None = None,
        otp_ttl_seconds: int = 600,
        session_ttl_seconds: int = 7 * 24 * 3600,
        dev_echo: bool = False,
        sender: Callable[[str, str, int], None] | None = None,
    ):
        self.on_new_account: Callable[[str], None] | None = None
        self.db_path = db_path
        self._pg = (
            PostgresStore(database_url, unpooled_url=database_url_unpooled, schema_sql=_PG_ACCOUNT_SCHEMA)
            if database_url and database_url.strip()
            else None
        )
        self._secret = secret.strip() or secrets.token_urlsafe(32)
        self.reviewers = {e.strip().lower() for e in reviewer_emails if e.strip()}
        self.admins = {e.strip().lower() for e in admin_emails if e.strip()}
        self._password_accounts: list[tuple[str, str, Role, bool]] = [
            (u.strip(), p, r, bool(adm)) for u, p, r, adm in password_accounts if u.strip() and p
        ]
        self.smtp = smtp or SmtpConfig()
        self.otp_ttl_seconds = max(60, int(otp_ttl_seconds))
        self.ttl_seconds = session_ttl_seconds
        self.dev_echo = dev_echo
        self._sender = sender

    def _sql(self, query: str) -> str:
        return query.replace("?", "%s") if self._pg is not None else query

    @contextmanager
    def _session(self):
        if self._pg is not None:
            with self._pg.connection() as con:
                yield con
            return
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(self.db_path, timeout=10.0)
        con.row_factory = sqlite3.Row
        con.executescript(_ACCOUNT_SCHEMA)
        try:
            yield con
            con.commit()
        finally:
            con.close()

    def authenticate(self, username: str, password: str) -> Identity:
        """Đăng nhập bằng mật khẩu cho tài khoản đặc biệt (`admin`, `engineer`, `reviewer`)."""
        user_norm = username.strip().lower()
        for expected_u, expected_p, role, is_admin in self._password_accounts:
            if hmac.compare_digest(user_norm, expected_u.lower()) and hmac.compare_digest(password, expected_p):
                return Identity(mode="otp", email=expected_u, role=role, admin=is_admin)
        raise AuthError("Tên đăng nhập hoặc mật khẩu không đúng", 401)

    def list_accounts(self) -> list[AccountSummary]:
        with self._session() as con:
            cur = con.execute("SELECT email, role, admin, created_at, last_login_at FROM account ORDER BY created_at DESC")
            out: list[AccountSummary] = []
            for r in cur.fetchall():
                role, is_admin = self._role_for_email(str(r["email"]), str(r["role"]), int(r["admin"]))
                out.append(
                    AccountSummary(
                        email=str(r["email"]),
                        role=role,
                        admin=is_admin,
                        created_at=str(r["created_at"]),
                        last_login_at=str(r["last_login_at"]) if r["last_login_at"] else None,
                    )
                )
            return out

    def set_account_role(self, raw_email: str, role: Role, admin: bool = False) -> AccountSummary:
        email = _normalize_email(raw_email)
        effective_role: Role = "reviewer" if admin else role
        now_iso = _now_iso()
        with self._session() as con:
            existing = con.execute(self._sql("SELECT created_at, last_login_at FROM account WHERE email=?"), (email,)).fetchone()
            if existing is None:
                con.execute(
                    self._sql("INSERT INTO account (email, role, admin, created_at, last_login_at) VALUES (?, ?, ?, ?, NULL)"),
                    (email, effective_role, 1 if admin else 0, now_iso),
                )
                created_at, last_login_at = now_iso, None
            else:
                con.execute(
                    self._sql("UPDATE account SET role=?, admin=? WHERE email=?"),
                    (effective_role, 1 if admin else 0, email),
                )
                created_at = str(existing["created_at"])
                last_login_at = str(existing["last_login_at"]) if existing["last_login_at"] else None
        return AccountSummary(
            email=email,
            role=effective_role,
            admin=admin,
            created_at=created_at,
            last_login_at=last_login_at,
        )

    def _hash_otp(self, email: str, code: str) -> str:
        return hashlib.sha256(f"{email}:{code}:{self._secret}".encode()).hexdigest()

    def _role_for_email(self, email: str, stored_role: str = "engineer", stored_admin: int = 0) -> tuple[Role, bool]:
        is_admin = bool(stored_admin) or email in self.admins
        if is_admin or email in self.reviewers or stored_role == "reviewer":
            return "reviewer", is_admin
        return "engineer", False

    def request_otp(self, raw_email: str) -> OtpRequestResponse:
        email = _normalize_email(raw_email)
        now = int(time.time())
        code = f"{secrets.randbelow(1_000_000):06d}"
        code_hash = self._hash_otp(email, code)
        with self._session() as con:
            row_cnt = con.execute(
                self._sql("SELECT COUNT(*) AS cnt FROM otp_code WHERE email=? AND created_at > ?"),
                (email, now - 900),
            ).fetchone()
            recent = int(row_cnt["cnt"]) if row_cnt is not None else 0
            if recent >= 10:
                raise AuthError("Bạn yêu cầu OTP quá nhiều lần, vui lòng thử lại sau ít phút", 429)
            con.execute(self._sql("UPDATE otp_code SET used_at=? WHERE email=? AND used_at IS NULL"), (now, email))
            con.execute(
                self._sql("INSERT INTO otp_code (email, code_hash, expires_at, created_at) VALUES (?, ?, ?, ?)"),
                (email, code_hash, now + self.otp_ttl_seconds, now),
            )

        if self._sender is not None:
            self._sender(email, code, self.otp_ttl_seconds)
            delivery = "smtp"
            dev_code = None
        elif self.smtp.host:
            try:
                send_otp_via_smtp(self.smtp, email, code, self.otp_ttl_seconds)
            except Exception as exc:
                logger.exception("Gửi email OTP thất bại cho %s", email)
                raise AuthError(f"Không gửi được email OTP: {exc}", 502) from exc
            delivery = "smtp"
            dev_code = None
        else:
            logger.warning("[auth-otp] SMTP chưa cấu hình — OTP cho %s là: %s", email, code)
            delivery = "dev_log"
            dev_code = code if self.dev_echo else None

        return OtpRequestResponse(
            ok=True,
            email=email,
            expires_in_seconds=self.otp_ttl_seconds,
            delivery=delivery,
            dev_code=dev_code,
        )

    def verify_otp(self, raw_email: str, raw_code: str, accept_terms: bool = False) -> Identity:
        """Tài khoản mới phải đồng ý điều khoản dữ liệu (ADR-027); kiểm trước mã OTP để không đốt mã. Tài khoản đã có không bị
        hỏi lại. Tạo tài khoản mới xong thì gọi `on_new_account(email)` (vd. tự vào nhóm public)."""
        email = _normalize_email(raw_email)
        code = raw_code.strip().replace(" ", "")
        if not code:
            raise AuthError("Vui lòng nhập mã OTP", 400)
        now = int(time.time())
        expected_hash = self._hash_otp(email, code)
        created = False
        with self._session() as con:
            exists = con.execute(self._sql("SELECT 1 FROM account WHERE email=?"), (email,)).fetchone()
            if exists is None and not accept_terms:
                raise AuthError("Tài khoản mới: cần đồng ý điều khoản dữ liệu để tạo tài khoản", 428)
            row = con.execute(
                self._sql("SELECT * FROM otp_code WHERE email=? AND used_at IS NULL ORDER BY id DESC LIMIT 1"),
                (email,),
            ).fetchone()
            if not row:
                raise AuthError("Không tìm thấy mã OTP đang hoạt động, hãy gửi lại mã mới", 401)
            if int(row["expires_at"]) < now:
                con.execute(self._sql("UPDATE otp_code SET used_at=? WHERE id=?"), (now, row["id"]))
                raise AuthError("Mã OTP đã hết hạn, vui lòng yêu cầu mã mới", 401)
            if int(row["attempts"]) >= MAX_OTP_ATTEMPTS:
                con.execute(self._sql("UPDATE otp_code SET used_at=? WHERE id=?"), (now, row["id"]))
                raise AuthError("Nhập sai OTP quá số lần cho phép, vui lòng gửi lại mã mới", 429)
            if not hmac.compare_digest(str(row["code_hash"]), expected_hash):
                con.execute(self._sql("UPDATE otp_code SET attempts=attempts+1 WHERE id=?"), (row["id"],))
                raise AuthError("Mã OTP không đúng", 401)

            con.execute(self._sql("UPDATE otp_code SET used_at=? WHERE id=?"), (now, row["id"]))

            acc = con.execute(self._sql("SELECT * FROM account WHERE email=?"), (email,)).fetchone()
            now_iso = _now_iso()
            if acc is None:
                role, is_admin = self._role_for_email(email)
                con.execute(
                    self._sql("INSERT INTO account (email, role, admin, created_at, last_login_at) VALUES (?, ?, ?, ?, ?)"),
                    (email, role, 1 if is_admin else 0, now_iso, now_iso),
                )
                created = True
            else:
                role, is_admin = self._role_for_email(email, str(acc["role"]), int(acc["admin"]))
                con.execute(
                    self._sql("UPDATE account SET role=?, admin=?, last_login_at=? WHERE email=?"),
                    (role, 1 if is_admin else 0, now_iso, email),
                )
            if accept_terms:
                con.execute(
                    self._sql("INSERT INTO account_terms (email, version, accepted_at) VALUES (?, ?, ?) "
                              "ON CONFLICT (email) DO UPDATE SET version=excluded.version, accepted_at=excluded.accepted_at"),
                    (email, TERMS_VERSION, now_iso),
                )

        if created and self.on_new_account is not None:
            try:
                self.on_new_account(email)
            except Exception:  # không chặn đăng nhập; tài khoản ở lại là khách, admin thêm vào nhóm sau
                logger.exception("on_new_account %s", email)
        return Identity(mode="otp", email=email, role=role, admin=is_admin)

    def issue_token(self, identity: Identity) -> str:
        now = int(time.time())
        payload = {
            "sub": identity.email or "",
            "role": identity.role,
            "admin": identity.admin,
            "iat": now,
            "exp": now + self.ttl_seconds,
        }
        return jwt.encode(payload, self._secret, algorithm="HS256")

    def resolve(self, headers: Mapping[str, str]) -> Identity:
        raw_cookie = _get_header(headers, "cookie")
        if not raw_cookie:
            raise AuthError("Chưa đăng nhập")
        cookie = SimpleCookie()
        try:
            cookie.load(raw_cookie)
        except Exception as exc:
            raise AuthError("Phiên đăng nhập không hợp lệ") from exc
        morsel = cookie.get(SESSION_COOKIE)
        token = morsel.value.strip() if morsel else ""
        if not token:
            raise AuthError("Chưa đăng nhập")
        try:
            claims = jwt.decode(
                token,
                self._secret,
                algorithms=["HS256"],
                options={"require": ["exp", "iat", "sub", "role"]},
            )
        except jwt.ExpiredSignatureError as exc:
            raise AuthError("Phiên đăng nhập đã hết hạn, vui lòng đăng nhập lại") from exc
        except jwt.InvalidTokenError as exc:
            raise AuthError("Phiên đăng nhập không hợp lệ") from exc
        email = str(claims.get("sub") or "").strip().lower()
        role_claim = str(claims.get("role") or "engineer")
        if not email or role_claim not in ("engineer", "reviewer"):
            raise AuthError("Phiên đăng nhập không hợp lệ")
        stored_role = role_claim
        stored_admin = 1 if claims.get("admin") else 0
        if "@" in email:
            with self._session() as con:
                acc = con.execute(self._sql("SELECT role, admin FROM account WHERE email=?"), (email,)).fetchone()
                if acc is not None:
                    stored_role = str(acc["role"])
                    stored_admin = int(acc["admin"])
        role, is_admin = self._role_for_email(email, stored_role, stored_admin)
        return Identity(mode="otp", email=email, role=role, admin=is_admin)
