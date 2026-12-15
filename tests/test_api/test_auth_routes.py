"""Chế độ cloudflare qua HTTP: lệnh ghi không có JWT bị chặn ở middleware; đọc danh sách cũng cần đăng nhập vì danh sách lọc
theo người xem (spec 010); quyền duyệt lấy từ nhóm, tên người duyệt lấy từ đăng nhập. Desk giả để không đụng DB thật."""

import pytest
from fastapi.testclient import TestClient

from src.api.deps import get_gate1_checker, get_review_desk
from src.main import app
from tests.test_api.test_review_routes import FakeDesk
from tests.test_services.test_auth_service import headers, resolver, token


@pytest.fixture
def cloudflare():
    previous = app.state.identity
    app.state.identity = resolver(["dat@example.com"])
    # Spec 010: người duyệt là quyền trong nhóm. Lúc khởi động REVIEWER_EMAILS vào nhóm `lab`; ở đây thêm tay.
    app.state.access_guard.ensure_defaults(members={"dat@example.com": "reviewer"})
    desk = FakeDesk()
    app.dependency_overrides[get_review_desk] = lambda: desk
    app.dependency_overrides[get_gate1_checker] = lambda: desk
    try:
        yield TestClient(app), desk
    finally:
        app.state.identity = previous
        app.dependency_overrides.pop(get_review_desk, None)
        app.dependency_overrides.pop(get_gate1_checker, None)


BODY = {"model_id": "run-0715/ckpt-15", "decision": "approve", "reviewer": "ai cũng gõ được"}


def test_writes_and_reads_need_a_login(cloudflare):
    client, desk = cloudflare
    blocked = client.post("/api/reviews/decisions", json=BODY, headers={"X-Role": "reviewer"})
    assert blocked.status_code == 401 and "Chưa đăng nhập" in blocked.json()["detail"]
    assert desk.calls == []  # bị chặn trước khi tới route
    assert client.post("/api/reindex").status_code == 401  # mọi lệnh ghi, không chỉ duyệt
    assert client.get("/api/reviews").status_code == 401  # danh sách lọc theo người xem nên cần biết ai đang xem
    assert client.get("/api/reviews", headers=headers(token("dat@example.com"))).status_code == 200


def test_reviewer_from_login_and_name_recorded_as_email(cloudflare):
    client, desk = cloudflare
    ok = client.post("/api/reviews/decisions", json=BODY, headers=headers(token("dat@example.com")))
    assert ok.status_code == 200 and ok.json()["reviewer"] == "dat@example.com"
    request, role = desk.calls[-1]
    assert role == "reviewer" and request.reviewer == "dat@example.com"


def test_engineer_login_cannot_decide_even_with_role_header(cloudflare):
    client, _ = cloudflare
    r = client.post(
        "/api/reviews/decisions", json=BODY, headers={**headers(token("long@example.com")), "X-Role": "reviewer"}
    )
    assert r.status_code == 403


def test_me(cloudflare):
    client, _ = cloudflare
    assert client.get("/api/me").status_code == 401
    me = client.get("/api/me", headers=headers(token("dat@example.com"))).json()
    assert me == {"mode": "cloudflare", "email": "dat@example.com", "role": "reviewer", "admin": False,
                  "groups": [{"id": "lab", "name": "Lab", "role": "reviewer"}]}


def test_dev_mode_me_reads_role_header():
    me = TestClient(app).get("/api/me", headers={"X-Role": "reviewer"}).json()
    assert me == {"mode": "dev", "email": None, "role": "reviewer", "admin": False, "groups": []}
