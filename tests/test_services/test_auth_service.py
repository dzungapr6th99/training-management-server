"""Đăng nhập qua Cloudflare Access (FR7): kiểm chữ ký, aud, iss, hạn của JWT; vai trò theo email; chế độ dev giữ X-Role.

JWT ký thật bằng khóa RSA sinh trong test; chỉ thay chỗ tải khóa công khai của Cloudflare (không gọi mạng).
"""

import time

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from src.models.auth import AuthError
from src.services.auth_service import (
    CloudflareAccessIdentity,
    DevIdentity,
    FixedUsersIdentity,
    identity_from_settings,
)

TEAM = "nhom.cloudflareaccess.com"
AUD = "aud-tag-123"
KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
OTHER_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)


class _Signing:
    def __init__(self, key):
        self.key = key


class FakeJwks:
    """Thay PyJWKClient: trả khóa công khai của nhóm cho mọi token."""

    def get_signing_key_from_jwt(self, token):
        return _Signing(KEY.public_key())


def token(email="long@example.com", *, aud=AUD, iss=f"https://{TEAM}", exp_in=600, key=KEY, **extra):
    now = int(time.time())
    claims = {"aud": [aud], "iss": iss, "iat": now, "exp": now + exp_in, **extra}
    if email is not None:
        claims["email"] = email
    return jwt.encode(claims, key, algorithm="RS256")


def resolver(reviewers=("dat@example.com",)):
    return CloudflareAccessIdentity(TEAM, AUD, reviewers, jwks_client=FakeJwks())


def headers(tok):
    return {"Cf-Access-Jwt-Assertion": tok}


def test_reviewer_and_engineer_by_email_case_insensitive():
    r = resolver(["Dat@Example.com"])
    rev = r.resolve(headers(token("DAT@example.com")))
    assert (rev.mode, rev.email, rev.role) == ("cloudflare", "dat@example.com", "reviewer")
    eng = r.resolve(headers(token("long@example.com")))
    assert (eng.email, eng.role) == ("long@example.com", "engineer")


def test_role_header_is_ignored_when_logged_in():
    ident = resolver().resolve({**headers(token("long@example.com")), "X-Role": "reviewer"})
    assert ident.role == "engineer"


@pytest.mark.parametrize(
    "bad, message",
    [
        (lambda: {}, "Chưa đăng nhập"),
        (lambda: headers(token(aud="app-khac")), "không hợp lệ"),
        (lambda: headers(token(iss="https://nhom-khac.cloudflareaccess.com")), "không hợp lệ"),
        (lambda: headers(token(exp_in=-60)), "hết hạn"),
        (lambda: headers(token(key=OTHER_KEY)), "không hợp lệ"),  # chữ ký không phải của nhóm
        (lambda: headers(token(email=None)), "không có email"),
        (lambda: headers("khong-phai-jwt"), "không hợp lệ"),
    ],
)
def test_rejects_missing_or_invalid_tokens(bad, message):
    with pytest.raises(AuthError) as err:
        resolver().resolve(bad())
    assert err.value.status_code == 401 and message in err.value.detail


def test_dev_mode_keeps_the_role_switch():
    assert DevIdentity().resolve({"X-Role": "reviewer"}).role == "reviewer"
    assert DevIdentity().resolve({"x-role": "Engineer"}).role == "engineer"
    ident = DevIdentity().resolve({})
    assert (ident.mode, ident.email, ident.role) == ("dev", None, "engineer")


def test_cloudflare_mode_refuses_to_start_without_config():
    class S:
        auth_mode = "cloudflare"
        cf_access_team_domain = None
        cf_access_aud = "x"
        reviewer_emails = ""

    with pytest.raises(ValueError, match="CF_ACCESS_TEAM_DOMAIN"):
        identity_from_settings(S())


def test_team_domain_accepts_url_form():
    r = CloudflareAccessIdentity(f"https://{TEAM}/", AUD, [], jwks_client=FakeJwks())
    assert r.issuer == f"https://{TEAM}"
    assert r.resolve(headers(token())).email == "long@example.com"


def test_admin_is_also_reviewer():
    r = CloudflareAccessIdentity(TEAM, AUD, ["dat@example.com"], jwks_client=FakeJwks(), admin_emails=["Long@Example.com"])
    admin = r.resolve(headers(token("long@example.com")))
    assert (admin.role, admin.admin) == ("reviewer", True)
    rev = r.resolve(headers(token("dat@example.com")))
    assert (rev.role, rev.admin) == ("reviewer", False)


def test_fixed_users_authenticate_and_resolve_cookie():
    r = FixedUsersIdentity("eng", "eng-pass", "rev", "rev-pass", secret="test-secret")
    eng = r.authenticate("ENG", "eng-pass")
    assert (eng.mode, eng.email, eng.role) == ("fixed", "eng", "engineer")
    rev = r.authenticate("rev", "rev-pass")
    assert (rev.mode, rev.email, rev.role) == ("fixed", "rev", "reviewer")

    tok = r.issue_token(rev)
    resolved = r.resolve({"Cookie": f"gt_session={tok}; other=1"})
    assert (resolved.mode, resolved.email, resolved.role) == ("fixed", "rev", "reviewer")

    with pytest.raises(AuthError) as bad_pw:
        r.authenticate("eng", "wrong")
    assert bad_pw.value.status_code == 401

    with pytest.raises(AuthError) as missing_cookie:
        r.resolve({})
    assert missing_cookie.value.status_code == 401


def test_fixed_mode_refuses_to_start_without_passwords():
    class S:
        auth_mode = "fixed"
        auth_engineer_username = "engineer"
        auth_engineer_password = ""
        auth_reviewer_username = "reviewer"
        auth_reviewer_password = "secret"

    with pytest.raises(ValueError, match="AUTH_ENGINEER_PASSWORD"):
        identity_from_settings(S())
