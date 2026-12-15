"""`scripts/migrate_sqlite_to_neon.py`: chép quyền sở hữu, nhật ký và quyết định duyệt từ SQLite lên nơi lưu dùng chung.

Đích trong test là SQLite (luôn chạy) và Postgres thật khi đặt `TEST_DATABASE_URL`. Kiểm ba điều: mặc định không ghi gì,
`--apply` chép đủ và giữ thứ tự quyết định duyệt, bảng tự tăng đã có dòng thì không bị chép chồng.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import uuid
from pathlib import Path

import pytest

from src.models.auth import Identity
from src.services import access_service, review_service
from src.services.access_service import AccessService
from src.services.review_service import ReviewStore
from src.services.sql_backend import SqlBackend

ROOT = Path(__file__).resolve().parents[2]
PG_URL = os.environ.get("TEST_DATABASE_URL", "").strip()


def load():
    spec = importlib.util.spec_from_file_location("migrate_sqlite_to_neon", ROOT / "scripts" / "migrate_sqlite_to_neon.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    # @dataclass cần module có trong sys.modules (chú thích dạng chuỗi do `from __future__ import annotations`)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def source(tmp_path):
    access, review = AccessService(tmp_path / "src-access.db"), ReviewStore(tmp_path / "src-review.db")
    alice = Identity(mode="otp", email="alice@lab.vn", role="engineer")
    access.claim(alice, "job", "7")
    access.record(actor="alice@lab.vn", action="cancel", outcome="ok", kind="job", target="7")
    review.add("run-1/ckpt-1", "reject", "trượt", "rev@lab.vn", "2026-12-01T09:00:00", False)
    review.add("run-1/ckpt-1", "override", "chấp nhận", "rev@lab.vn", "2026-12-02T09:00:00", True)
    review.add_note("run-1/ckpt-1", "rev@lab.vn", "xem camera", "2026-12-02T10:00:00")
    return tmp_path / "src-access.db", tmp_path / "src-review.db"


@pytest.fixture(params=["sqlite", "postgres"])
def targets(request, tmp_path):
    if request.param == "postgres":
        if not PG_URL:
            pytest.skip("đặt TEST_DATABASE_URL (một Postgres trống cho test) để chạy phần Postgres")
        # Postgres dùng chung giữa các lần chạy: mỗi lần một schema riêng qua search_path.
        schema = f"t_{uuid.uuid4().hex[:8]}"
        url = f"{PG_URL}{'&' if '?' in PG_URL else '?'}options=-csearch_path%3D{schema}"
        import psycopg  # noqa: PLC0415

        with psycopg.connect(PG_URL, autocommit=True) as con:
            con.execute(f"CREATE SCHEMA {schema}")
        make = lambda m: SqlBackend(None, sqlite_schema=m._SCHEMA, postgres_schema=m._PG_SCHEMA, database_url=url)  # noqa: E731
    else:
        make = lambda m: SqlBackend(tmp_path / f"dst-{m.__name__.rsplit('.', 1)[-1]}.db",  # noqa: E731
                                    sqlite_schema=m._SCHEMA, postgres_schema=m._PG_SCHEMA)
    return {"access": make(access_service), "review": make(review_service)}


def counts(results):
    return {r.table: (r.source_rows, r.copied, r.skipped_reason) for r in results}


def test_dry_run_writes_nothing(source, targets):
    m = load()
    res = counts(m.migrate(*source, targets, apply=False))
    assert res["review_decision"] == (2, 0, None) and res["ownership"] == (1, 0, None)
    with targets["review"].session() as con:
        assert con.execute("SELECT COUNT(*) AS n FROM review_decision").fetchone()["n"] == 0


def test_apply_copies_everything_and_keeps_decision_order(source, targets):
    m = load()
    res = counts(m.migrate(*source, targets, apply=True))
    assert res == {"ownership": (1, 1, None), "share": (0, 0, None), "audit": (1, 1, None),
                   "review_decision": (2, 2, None), "model_note": (1, 1, None)}
    with targets["review"].session() as con:
        latest = con.execute("SELECT decision FROM review_decision ORDER BY id DESC").fetchone()["decision"]
        assert latest == "override"
        # Dòng mới sau khi chép phải nhận id lớn hơn (Postgres: sequence đã được đặt lại).
        new_id = con.execute(
            "INSERT INTO review_decision (model_id, decision, reason, reviewer, at, gate1_passed) "
            "VALUES ('run-2/ckpt-1', 'reject', NULL, 'rev@lab.vn', '2026-12-10T09:00:00', 0) RETURNING id"
        ).fetchone()["id"]
        assert new_id == 3


def test_serial_table_with_rows_is_not_overwritten(source, targets):
    m = load()
    with targets["review"].session() as con:
        con.execute("INSERT INTO review_decision (model_id, decision, reason, reviewer, at, gate1_passed) "
                    "VALUES ('run-9/ckpt-1', 'approve', NULL, 'rev@lab.vn', '2026-12-10T09:00:00', 1)")
    res = counts(m.migrate(*source, targets, apply=True))
    assert res["review_decision"] == (2, 0, "đích đã có dòng: không chép chồng")
    assert res["model_note"] == (1, 1, None)  # bảng khác vẫn chép
