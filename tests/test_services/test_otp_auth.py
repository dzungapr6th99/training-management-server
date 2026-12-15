from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.main import app
from src.models.auth import AuthError
from src.services.otp_auth import SESSION_COOKIE, OtpAccountsIdentity


def test_otp_auto_creates_account_and_issues_session(tmp_path: Path) -> None:
    sent: list[tuple[str, str, int]] = []
    auth = OtpAccountsIdentity(
        db_path=tmp_path / "accounts.db",
        secret="test-secret-key",
        reviewer_emails=["rev@lab.vn"],
        admin_emails=["admin@lab.vn"],
        sender=lambda email, code, ttl: sent.append((email, code, ttl)),
    )

    resp = auth.request_otp("Alice@Lab.VN")
    assert resp.ok is True
    assert resp.email == "alice@lab.vn"
    assert resp.delivery == "smtp"
    assert resp.dev_code is None
    assert len(sent) == 1
    _, code, _ = sent[0]
    assert len(code) == 6 and code.isdigit()

    # Sai OTP -> 401
    with pytest.raises(AuthError):
        auth.verify_otp("alice@lab.vn", "000000" if code != "000000" else "999999")

    # Đúng OTP -> tự tạo tài khoản trong accounts.db và trả Identity
    ident = auth.verify_otp("alice@lab.vn", code, accept_terms=True)
    assert ident.mode == "otp"
    assert ident.email == "alice@lab.vn"
    assert ident.role == "engineer"
    assert ident.admin is False

    # Dùng lại mã cũ -> bị từ chối
    with pytest.raises(AuthError):
        auth.verify_otp("alice@lab.vn", code)

    # Kiểm tra account đã được lưu
    con = sqlite3.connect(tmp_path / "accounts.db")
    row = con.execute("SELECT email, role, admin FROM account WHERE email=?", ("alice@lab.vn",)).fetchone()
    con.close()
    assert row == ("alice@lab.vn", "engineer", 0)

    # Cookie phiên giải mã lại đúng Identity
    token = auth.issue_token(ident)
    resolved = auth.resolve({"cookie": f"gt_session={token}"})
    assert resolved.email == "alice@lab.vn"
    assert resolved.mode == "otp"


def test_otp_api_flow_with_dev_echo(tmp_path: Path) -> None:
    auth = OtpAccountsIdentity(
        db_path=tmp_path / "accounts.db",
        secret="api-test-secret",
        admin_emails=["boss@lab.vn"],
        dev_echo=True,
    )
    prev = getattr(app.state, "identity", None)
    app.state.identity = auth
    try:
        client = TestClient(app)

        # Chưa đăng nhập -> /api/me trả 401
        assert client.get("/api/me").status_code == 401

        # Yêu cầu OTP (không cấu hình SMTP, dev_echo=True -> trả dev_code)
        req = client.post("/api/auth/otp/request", json={"email": "boss@lab.vn"})
        assert req.status_code == 200
        data = req.json()
        assert data["delivery"] == "dev_log"
        assert data["dev_code"] and len(data["dev_code"]) == 6

        # Xác thực OTP -> nhận cookie gt_session + admin=True
        ver = client.post("/api/auth/otp/verify", json={"email": "boss@lab.vn", "code": data["dev_code"], "accept_terms": True})
        assert ver.status_code == 200
        assert ver.json()["email"] == "boss@lab.vn"
        assert ver.json()["admin"] is True
        assert ver.json()["role"] == "reviewer"

        # Gọi lại /api/me có cookie -> 200
        me = client.get("/api/me")
        assert me.status_code == 200
        assert me.json()["email"] == "boss@lab.vn"

        # Đăng xuất -> /api/me quay về 401
        assert client.post("/api/auth/logout").status_code == 200
        assert client.get("/api/me").status_code == 401
    finally:
        app.state.identity = prev


def test_otp_password_backdoor_and_admin_role_assignment(tmp_path: Path) -> None:
    auth = OtpAccountsIdentity(
        db_path=tmp_path / "accounts.db",
        secret="a-very-long-test-secret-key-at-least-32-bytes!",
        password_accounts=[
            ("admin", "admin-pass", "reviewer", True),
            ("engineer", "eng-pass", "engineer", False),
            ("reviewer", "rev-pass", "reviewer", False),
        ],
        dev_echo=True,
    )
    prev = getattr(app.state, "identity", None)
    app.state.identity = auth
    try:
        alice_client = TestClient(app)
        req = alice_client.post("/api/auth/otp/request", json={"email": "alice@lab.vn"})
        code = req.json()["dev_code"]
        ver = alice_client.post("/api/auth/otp/verify", json={"email": "alice@lab.vn", "code": code, "accept_terms": True})
        assert ver.status_code == 200
        assert ver.json()["role"] == "engineer"
        assert ver.json()["admin"] is False

        # Alice không phải admin -> không xem/sửa được danh sách account
        assert alice_client.get("/api/auth/accounts").status_code == 403
        assert alice_client.patch("/api/auth/accounts/alice@lab.vn", json={"role": "reviewer", "admin": False}).status_code == 403

        # Admin đăng nhập bằng cửa sau password
        admin_client = TestClient(app)
        assert admin_client.post("/api/auth/login", json={"username": "admin", "password": "wrong"}).status_code == 401
        login = admin_client.post("/api/auth/login", json={"username": "admin", "password": "admin-pass"})
        assert login.status_code == 200
        assert login.json()["admin"] is True

        # Admin xem danh sách và nâng Alice lên reviewer
        listed = admin_client.get("/api/auth/accounts")
        assert listed.status_code == 200
        assert any(a["email"] == "alice@lab.vn" and a["role"] == "engineer" for a in listed.json())

        upd = admin_client.patch("/api/auth/accounts/alice@lab.vn", json={"role": "reviewer", "admin": False})
        assert upd.status_code == 200
        assert upd.json()["role"] == "reviewer"

        # Phiên hiện tại của Alice nhận ngay role mới của tài khoản (không cần đăng nhập lại). `GET /api/me` không dùng
        # để kiểm ở đây: từ spec 010 (luật 7) role ở đó lấy theo nhóm của người gọi, không theo role của tài khoản.
        session = alice_client.cookies.get(SESSION_COOKIE)
        assert session
        assert auth.resolve({"cookie": f"{SESSION_COOKIE}={session}"}).role == "reviewer"
        assert alice_client.get("/api/me").status_code == 200
    finally:
        app.state.identity = prev
