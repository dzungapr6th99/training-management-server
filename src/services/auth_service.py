"""Xác định người gọi API (FR7): công tắc vai trò khi phát triển, hoặc đăng nhập qua Cloudflare Access khi đưa ra ngoài.

Vì sao Cloudflare Access: app chạy trên máy GPU của lab và chỉ ra internet qua Cloudflare Tunnel; Access bắt đăng nhập
(mã một lần qua email) trước khi request tới app, rồi gắn JWT đã ký vào header `Cf-Access-Jwt-Assertion`. Backend không
tin header vai trò của trình duyệt nữa mà kiểm chữ ký JWT bằng khóa công khai của nhóm trên Cloudflare
(`https://<team>/cdn-cgi/access/certs`), kiểm `aud` (đúng app), `iss` (đúng nhóm) và hạn, rồi lấy email trong JWT.
"""

from __future__ import annotations

import hmac
import secrets
import time
from collections.abc import Iterable, Mapping
from http.cookies import SimpleCookie
from pathlib import Path

import jwt

from src.models.auth import AuthError, Identity, Role
from src.services.otp_auth import OtpAccountsIdentity, SmtpConfig

JWT_HEADER = "cf-access-jwt-assertion"
ROLE_HEADER = "x-role"
SESSION_COOKIE = "gt_session"


def _get(headers: Mapping[str, str], name: str) -> str:
    # Starlette Headers không phân biệt hoa thường; dict thường (test) thì có thể khác kiểu chữ.
    value = headers.get(name)
    if value is None:
        value = next((v for k, v in headers.items() if k.lower() == name), "")
    return (value or "").strip()


class DevIdentity:
    """Vai trò lấy từ header X-Role (công tắc trên giao diện). Chỉ dùng trong máy / LAN: ai cũng tự đặt được header."""

    mode = "dev"

    def resolve(self, headers: Mapping[str, str]) -> Identity:
        role = "reviewer" if _get(headers, ROLE_HEADER).lower() == "reviewer" else "engineer"
        return Identity(mode="dev", role=role)


class CloudflareAccessIdentity:
    """Người gọi theo JWT của Cloudflare Access; vai trò Người duyệt khi email nằm trong danh sách."""

    mode = "cloudflare"

    def __init__(self, team_domain: str, audience: str, reviewer_emails: Iterable[str], jwks_client=None,
                 admin_emails: Iterable[str] = ()):
        team = team_domain.strip().removeprefix("https://").removeprefix("http://").strip("/")
        if not team or not audience.strip():
            raise ValueError("AUTH_MODE=cloudflare cần CF_ACCESS_TEAM_DOMAIN và CF_ACCESS_AUD")
        self.issuer = f"https://{team}"
        self.audience = audience.strip()
        self.reviewers = {e.strip().lower() for e in reviewer_emails if e.strip()}
        self.admins = {e.strip().lower() for e in admin_emails if e.strip()}
        self.jwks = jwks_client or jwt.PyJWKClient(f"{self.issuer}/cdn-cgi/access/certs", cache_keys=True, lifespan=3600)

    def resolve(self, headers: Mapping[str, str]) -> Identity:
        token = _get(headers, JWT_HEADER)
        if not token:
            raise AuthError("Chưa đăng nhập: mở app qua địa chỉ có Cloudflare Access")
        try:
            key = self.jwks.get_signing_key_from_jwt(token).key
        except jwt.PyJWKClientConnectionError as exc:
            raise AuthError(f"Không lấy được khóa của Cloudflare Access: {exc}", 503) from exc
        except jwt.PyJWKClientError as exc:
            raise AuthError("Phiên đăng nhập không hợp lệ: không khớp khóa của nhóm") from exc
        try:
            claims = jwt.decode(
                token, key, algorithms=["RS256"], audience=self.audience, issuer=self.issuer,
                options={"require": ["exp", "iat", "aud", "iss"]},
            )
        except jwt.ExpiredSignatureError as exc:
            raise AuthError("Phiên đăng nhập đã hết hạn: tải lại trang để đăng nhập lại") from exc
        except jwt.InvalidTokenError as exc:
            raise AuthError("Phiên đăng nhập không hợp lệ") from exc
        email = str(claims.get("email") or "").strip().lower()
        if not email:
            raise AuthError("Phiên đăng nhập không có email (chỉ hỗ trợ đăng nhập của người, không phải service token)")
        admin = email in self.admins
        # Admin làm được cả việc của kỹ sư lẫn người duyệt: việc kỹ sư không giới hạn theo vai trò, nên chỉ cần vai trò
        # reviewer để ghi quyết định duyệt.
        role = "reviewer" if admin or email in self.reviewers else "engineer"
        return Identity(mode="cloudflare", email=email, role=role, admin=admin)


class FixedUsersIdentity:
    """Hai tài khoản cố định (1 kỹ sư, 1 người duyệt) dùng cookie phiên HMAC-SHA256."""

    mode = "fixed"

    def __init__(
        self,
        engineer_username: str,
        engineer_password: str,
        reviewer_username: str,
        reviewer_password: str,
        secret: str = "",
        ttl_seconds: int = 7 * 24 * 3600,
    ):
        eng_u = engineer_username.strip()
        rev_u = reviewer_username.strip()
        if not eng_u or not rev_u or not engineer_password or not reviewer_password:
            raise ValueError(
                "AUTH_MODE=fixed cần AUTH_ENGINEER_USERNAME, AUTH_ENGINEER_PASSWORD, "
                "AUTH_REVIEWER_USERNAME và AUTH_REVIEWER_PASSWORD"
            )
        if eng_u.lower() == rev_u.lower():
            raise ValueError("AUTH_ENGINEER_USERNAME và AUTH_REVIEWER_USERNAME phải khác nhau")
        self._users: list[tuple[str, str, Role]] = [
            (eng_u, engineer_password, "engineer"),
            (rev_u, reviewer_password, "reviewer"),
        ]
        self._secret = secret.strip() or secrets.token_urlsafe(32)
        self.ttl_seconds = ttl_seconds

    def authenticate(self, username: str, password: str) -> Identity:
        user_norm = username.strip().lower()
        for expected_u, expected_p, role in self._users:
            if hmac.compare_digest(user_norm, expected_u.lower()) and hmac.compare_digest(password, expected_p):
                return Identity(mode="fixed", email=expected_u, role=role)
        raise AuthError("Tên đăng nhập hoặc mật khẩu không đúng", 401)

    def issue_token(self, identity: Identity) -> str:
        now = int(time.time())
        payload = {
            "sub": identity.email or "",
            "role": identity.role,
            "iat": now,
            "exp": now + self.ttl_seconds,
        }
        return jwt.encode(payload, self._secret, algorithm="HS256")

    def resolve(self, headers: Mapping[str, str]) -> Identity:
        raw_cookie = _get(headers, "cookie")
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
                token, self._secret, algorithms=["HS256"], options={"require": ["exp", "iat", "sub", "role"]}
            )
        except jwt.ExpiredSignatureError as exc:
            raise AuthError("Phiên đăng nhập đã hết hạn, vui lòng đăng nhập lại") from exc
        except jwt.InvalidTokenError as exc:
            raise AuthError("Phiên đăng nhập không hợp lệ") from exc
        sub = str(claims.get("sub") or "").strip()
        role = claims.get("role")
        if not sub or role not in ("engineer", "reviewer"):
            raise AuthError("Phiên đăng nhập không hợp lệ")
        return Identity(mode="fixed", email=sub, role=role)


def identity_from_settings(
    settings,
) -> DevIdentity | CloudflareAccessIdentity | FixedUsersIdentity | OtpAccountsIdentity:
    if settings.auth_mode == "cloudflare":
        return CloudflareAccessIdentity(
            settings.cf_access_team_domain or "", settings.cf_access_aud or "", settings.reviewer_emails.split(","),
            admin_emails=(getattr(settings, "admin_emails", "") or "").split(","),
        )
    if settings.auth_mode == "fixed":
        return FixedUsersIdentity(
            engineer_username=getattr(settings, "auth_engineer_username", "engineer"),
            engineer_password=getattr(settings, "auth_engineer_password", ""),
            reviewer_username=getattr(settings, "auth_reviewer_username", "reviewer"),
            reviewer_password=getattr(settings, "auth_reviewer_password", ""),
            secret=getattr(settings, "auth_session_secret", ""),
            ttl_seconds=getattr(settings, "auth_session_ttl_seconds", 7 * 24 * 3600),
        )
    if settings.auth_mode == "otp":
        home = getattr(settings, "studio_home", None)
        data_root = getattr(settings, "studio_data_root", None)
        db_file = getattr(settings, "studio_db_path", None)
        if home and str(home).strip():
            accounts_db = Path(str(home).strip()) / "accounts.db"
        elif data_root and str(data_root).strip():
            accounts_db = Path(str(data_root).strip()) / "accounts.db"
        elif db_file and str(db_file).strip():
            accounts_db = Path(str(db_file).strip()).with_name("accounts.db")
        else:
            accounts_db = Path("data") / "accounts.db"
        return OtpAccountsIdentity(
            db_path=accounts_db,
            database_url=getattr(settings, "database_url", None),
            database_url_unpooled=getattr(settings, "database_url_unpooled", None),
            secret=getattr(settings, "auth_session_secret", ""),
            reviewer_emails=(getattr(settings, "reviewer_emails", "") or "").split(","),
            admin_emails=(getattr(settings, "admin_emails", "") or "").split(","),
            password_accounts=[
                (
                    getattr(settings, "auth_admin_username", "admin"),
                    getattr(settings, "auth_admin_password", ""),
                    "reviewer",
                    True,
                ),
                (
                    getattr(settings, "auth_engineer_username", "engineer"),
                    getattr(settings, "auth_engineer_password", ""),
                    "engineer",
                    False,
                ),
                (
                    getattr(settings, "auth_reviewer_username", "reviewer"),
                    getattr(settings, "auth_reviewer_password", ""),
                    "reviewer",
                    False,
                ),
            ],
            smtp=SmtpConfig(
                host=getattr(settings, "smtp_host", None),
                port=int(getattr(settings, "smtp_port", 587)),
                user=getattr(settings, "smtp_user", None),
                password=getattr(settings, "smtp_password", None),
                sender=getattr(settings, "smtp_from", None),
                use_tls=bool(getattr(settings, "smtp_use_tls", True)),
            ),
            otp_ttl_seconds=int(getattr(settings, "auth_otp_ttl_seconds", 600)),
            session_ttl_seconds=int(getattr(settings, "auth_session_ttl_seconds", 7 * 24 * 3600)),
            dev_echo=bool(getattr(settings, "auth_otp_dev_echo", False)),
        )
    return DevIdentity()
