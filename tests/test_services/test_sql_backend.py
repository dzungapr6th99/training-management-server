"""Một chỗ lưu cho dữ liệu nhiều người cùng ghi (`src/services/sql_backend.py`): SQLite cục bộ hoặc Neon Postgres.

Phần Postgres thật chỉ chạy khi đặt `TEST_DATABASE_URL` (nên là một nhánh Neon riêng cho test, không phải nhánh chính):
cùng bộ test của quyền sở hữu và quyết định duyệt chạy trên cả hai nơi lưu.
"""

from __future__ import annotations

import os
import uuid

import pytest

from src.models.auth import Identity
from src.services.access_service import AccessService
from src.services.review_service import ReviewStore
from src.services.sql_backend import SqlBackend, SqlSession

PG_URL = os.environ.get("TEST_DATABASE_URL", "").strip()


class _FakeCon:
    def __init__(self):
        self.seen: list[tuple[str, tuple]] = []

    def execute(self, query, args):
        self.seen.append((query, args))
        return self

    def cursor(self):
        return self

    def executemany(self, query, rows):
        self.seen.append((query, tuple(rows)))


def test_placeholders_become_psycopg_style_only_on_postgres():
    pg, lite = _FakeCon(), _FakeCon()
    SqlSession(pg, postgres=True).execute("SELECT * FROM t WHERE a=? AND b=?", ["x", 1])
    SqlSession(lite, postgres=False).execute("SELECT * FROM t WHERE a=? AND b=?", ["x", 1])
    SqlSession(pg, postgres=True).executemany("INSERT INTO t VALUES (?, ?)", [("a", 1), ("b", 2)])
    assert pg.seen[0] == ("SELECT * FROM t WHERE a=%s AND b=%s", ("x", 1))
    assert lite.seen[0] == ("SELECT * FROM t WHERE a=? AND b=?", ("x", 1))
    assert pg.seen[1] == ("INSERT INTO t VALUES (%s, %s)", (("a", 1), ("b", 2)))


def test_explicit_sqlite_path_wins_over_database_url(tmp_path):
    db = SqlBackend(tmp_path / "x.db", sqlite_schema="", postgres_schema="", database_url="postgresql://ignored")
    assert not db.is_postgres
    assert SqlBackend(None, sqlite_schema="", postgres_schema="", database_url="postgresql://h/db").is_postgres
    with pytest.raises(ValueError):
        SqlBackend(None, sqlite_schema="", postgres_schema="")


def test_email_login_turns_permission_checks_on(tmp_path):
    svc = AccessService(tmp_path / "access.db")
    assert svc.enforced(Identity(mode="otp", email="a@lab.vn", role="engineer"))
    assert svc.enforced(Identity(mode="cloudflare", email="a@lab.vn", role="engineer"))
    assert not svc.enforced(Identity(mode="dev", role="engineer"))
    assert not svc.enforced(Identity(mode="otp", email=None, role="engineer"))


# ---------------------------------------------------------------------------------------- cùng luật trên hai nơi lưu
@pytest.fixture(params=["sqlite", "postgres"])
def where(request, tmp_path):
    if request.param == "postgres" and not PG_URL:
        pytest.skip("đặt TEST_DATABASE_URL (một nhánh Neon cho test) để chạy phần Postgres")
    return {"db_path": tmp_path / "x.db"} if request.param == "sqlite" else {"database_url": PG_URL}


def test_ownership_claim_is_first_writer_wins_and_audit_round_trips(where):
    svc = AccessService(where.get("db_path"), database_url=where.get("database_url"))
    alice = Identity(mode="otp", email="alice@lab.vn", role="engineer")
    bob = Identity(mode="otp", email="bob@lab.vn", role="engineer")
    job = f"job-{uuid.uuid4().hex[:8]}"  # Postgres dùng chung giữa các lần chạy test: id riêng mỗi lần
    svc.claim(alice, "job", job)
    svc.claim(bob, "job", job)  # đã có chủ thì giữ nguyên
    assert svc.describe(bob, "job", job).owner == "alice@lab.vn"
    assert not svc.describe(bob, "job", job).can_change
    svc.record(actor="alice@lab.vn", action="cancel", outcome="ok", kind="job", target=job, detail={"n": 1})
    svc.flush()
    events = svc.list_audit(alice, target=job)
    assert [e.action for e in events] == ["cancel"] and events[0].detail == {"n": 1}


def test_review_decisions_and_notes_return_the_inserted_row(where):
    store = ReviewStore(where.get("db_path"), database_url=where.get("database_url"))
    model = f"run-{uuid.uuid4().hex[:8]}/ckpt-1"
    first = store.add(model, "reject", "trượt vòng 1", "rev@lab.vn", "2026-12-10T09:00:00", False)
    second = store.add(model, "override", "chấp nhận rủi ro", "rev@lab.vn", "2026-12-10T10:00:00", True)
    assert first.id < second.id and second.gate1_passed is True
    assert [d.decision for d in store.history(model)] == ["override", "reject"]
    assert store.latest_by_model()[model].decision == "override"
    note = store.add_note(model, "rev@lab.vn", "xem lại camera", "2026-12-10T11:00:00")
    assert note["model_id"] == model and store.list_notes(model)[0]["note"] == "xem lại camera"
