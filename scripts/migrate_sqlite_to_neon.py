"""Chép quyền sở hữu, nhật ký thao tác (`access.db`) và quyết định duyệt (`review.db`) từ SQLite cục bộ lên Neon.

Dùng một lần khi chuyển server sang lưu hai thứ này trên Neon (đợt 1, ADR-021). Mặc định chỉ đếm, không ghi gì:

    python scripts/migrate_sqlite_to_neon.py                 # đếm dòng nguồn và đích
    python scripts/migrate_sqlite_to_neon.py --apply         # chép thật

Đường dẫn nguồn lấy từ cấu hình như server (`ACCESS_DB_PATH`, `REVIEW_DB_PATH`, `STUDIO_HOME`), ghi đè bằng `--access`,
`--review`; đích là `DATABASE_URL` (hoặc `--database-url`).

Luật:
- `ownership`, `share`: chép, dòng đã có ở đích thì giữ bản ở đích.
- `audit`, `review_decision`, `model_note`: giữ nguyên `id`, vì thứ tự `id` là thứ tự thời gian (quyết định duyệt mới
  nhất là `id` lớn nhất). Đích đã có dòng thì KHÔNG chép bảng đó: chép chồng sẽ làm quyết định cũ thành "mới nhất".
  Vì vậy chạy script TRƯỚC khi server mới bắt đầu ghi lên Neon.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.services import access_service, review_service  # noqa: E402
from src.services.sql_backend import SqlBackend  # noqa: E402


@dataclass(frozen=True)
class Table:
    source: str  # "access" | "review"
    name: str
    columns: tuple[str, ...]
    serial: bool  # có cột id tự tăng: giữ id, không chép chồng
    conflict: str = ""  # khóa cho ON CONFLICT DO NOTHING khi không phải bảng tự tăng


TABLES = (
    Table("access", "ownership", ("kind", "id", "owner", "created", "request_id"), False, "(kind, id)"),
    Table("access", "share", ("kind", "id", "email"), False, "(kind, id, email)"),
    Table("access", "audit", ("id", "at", "request_id", "actor", "role", "action", "method", "path", "kind", "target",
                              "outcome", "status_code", "duration_ms", "detail"), True),
    Table("review", "review_decision", ("id", "model_id", "decision", "reason", "reviewer", "at", "gate1_passed"), True),
    Table("review", "model_note", ("id", "model_id", "author", "note", "at"), True),
)


@dataclass
class Result:
    table: str
    source_rows: int
    target_rows_before: int
    copied: int
    skipped_reason: str | None = None


def _read(path: Path, table: Table) -> list[tuple]:
    if not path.exists():
        return []
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        exists = con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table.name,)).fetchone()
        if not exists:
            return []
        return con.execute(f"SELECT {', '.join(table.columns)} FROM {table.name} ORDER BY rowid").fetchall()
    finally:
        con.close()


def migrate(access_db: Path, review_db: Path, targets: dict[str, SqlBackend], *, apply: bool) -> list[Result]:
    """Chép từng bảng; `targets` là nơi lưu đích của "access" và "review" (Neon thật, hoặc SQLite / Postgres trong test)."""
    sources = {"access": access_db, "review": review_db}
    out: list[Result] = []
    for table in TABLES:
        rows = _read(sources[table.source], table)
        target = targets[table.source]
        with target.session() as con:
            before = con.execute(f"SELECT COUNT(*) AS n FROM {table.name}").fetchone()["n"]
            if table.serial and before:
                out.append(Result(table.name, len(rows), before, 0, "đích đã có dòng: không chép chồng"))
                continue
            if not apply or not rows:
                out.append(Result(table.name, len(rows), before, 0))
                continue
            marks = ", ".join("?" for _ in table.columns)
            conflict = "(id)" if table.serial else table.conflict
            con.executemany(
                f"INSERT INTO {table.name} ({', '.join(table.columns)}) VALUES ({marks}) "
                f"ON CONFLICT {conflict} DO NOTHING",
                rows,
            )
            if table.serial and target.is_postgres:  # dòng mới sau này nhận id lớn hơn dòng vừa chép
                con.execute(f"SELECT setval(pg_get_serial_sequence('{table.name}', 'id'), "
                            f"(SELECT MAX(id) FROM {table.name}))")
            after = con.execute(f"SELECT COUNT(*) AS n FROM {table.name}").fetchone()["n"]
            out.append(Result(table.name, len(rows), before, after - before))
    return out


def neon_targets(database_url: str, unpooled: str | None) -> dict[str, SqlBackend]:
    def backend(module) -> SqlBackend:
        return SqlBackend(None, sqlite_schema=module._SCHEMA, postgres_schema=module._PG_SCHEMA,
                          database_url=database_url, database_url_unpooled=unpooled)

    return {"access": backend(access_service), "review": backend(review_service)}


def main(argv: list[str] | None = None) -> int:
    from src.config import get_settings  # noqa: PLC0415

    s = get_settings()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--access", type=Path, default=s.resolved_access_db_path(), help="access.db nguồn")
    p.add_argument("--review", type=Path, default=Path(s.resolved_review_db_path()), help="review.db nguồn")
    p.add_argument("--database-url", default=s.database_url, help="đích (mặc định DATABASE_URL)")
    p.add_argument("--apply", action="store_true", help="chép thật; không có cờ này thì chỉ đếm")
    a = p.parse_args(argv)
    if not (a.database_url or "").strip():
        print("Chưa có DATABASE_URL (hoặc --database-url): không có đích để chép.", file=sys.stderr)
        return 2
    results = migrate(a.access, a.review, neon_targets(a.database_url, s.database_url_unpooled), apply=a.apply)
    print(f"Nguồn: {a.access} , {a.review}")
    print(f"{'Bảng':<16} {'Nguồn':>7} {'Đích trước':>11} {'Đã chép':>8}  Ghi chú")
    for r in results:
        print(f"{r.table:<16} {r.source_rows:>7} {r.target_rows_before:>11} {r.copied:>8}  {r.skipped_reason or ''}")
    if not a.apply:
        print("Chưa ghi gì. Chạy lại với --apply để chép.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
