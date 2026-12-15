"""Một chỗ lưu cho dữ liệu nhiều người cùng ghi: Neon Postgres khi có `DATABASE_URL`, không thì SQLite cục bộ.

Vì sao tồn tại: quyền sở hữu, nhật ký thao tác (spec 006) và quyết định duyệt phải còn nguyên khi deploy lại server và
dùng chung giữa các máy, nên lên Neon như tài khoản và runner (PR #98). Máy dev và test vẫn chạy với file SQLite.

Câu SQL viết một lần theo cú pháp chung của hai bên (`?` cho tham số, `ON CONFLICT`, `RETURNING`; SQLite từ 3.35);
lớp này đổi `?` thành `%s` cho psycopg. Schema khác nhau ở cột tự tăng nên mỗi service truyền hai bản.
Không viết `%` trong câu SQL: psycopg hiểu nó là chỗ tham số.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from src.services.pg_store import PostgresStore


class SqlSession:
    """Kết nối đang mở; `execute` nhận câu SQL dạng `?` cho cả hai bên và trả cursor (fetchone / fetchall / lặp)."""

    def __init__(self, con: Any, *, postgres: bool):
        self._con = con
        self._postgres = postgres

    def _sql(self, query: str) -> str:
        return query.replace("?", "%s") if self._postgres else query

    def execute(self, query: str, args: Sequence[Any] = ()) -> Any:
        return self._con.execute(self._sql(query), tuple(args))

    def executemany(self, query: str, rows: Iterable[Sequence[Any]]) -> Any:
        cur = self._con.cursor()
        cur.executemany(self._sql(query), [tuple(r) for r in rows])
        return cur


class SqlBackend:
    """Chọn nơi lưu lúc tạo: có `sqlite_path` thì dùng file đó (ưu tiên, để máy dev / test ghi đè được); không có mà có
    `database_url` thì dùng Neon. Thiếu cả hai là lỗi cấu hình."""

    def __init__(
        self,
        sqlite_path: str | Path | None,
        *,
        sqlite_schema: str,
        postgres_schema: str,
        database_url: str | None = None,
        database_url_unpooled: str | None = None,
    ):
        self.sqlite_path = Path(sqlite_path) if sqlite_path else None
        self._sqlite_schema = sqlite_schema
        url = (database_url or "").strip()
        self._pg = (
            PostgresStore(url, unpooled_url=database_url_unpooled, schema_sql=postgres_schema)
            if self.sqlite_path is None and url
            else None
        )
        if self.sqlite_path is None and self._pg is None:
            raise ValueError("Cần đường dẫn SQLite hoặc DATABASE_URL")

    @property
    def is_postgres(self) -> bool:
        return self._pg is not None

    @contextmanager
    def session(self) -> Iterator[SqlSession]:
        if self._pg is not None:
            with self._pg.connection() as con:
                yield SqlSession(con, postgres=True)
            return
        assert self.sqlite_path is not None
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(self.sqlite_path, timeout=10)
        con.row_factory = sqlite3.Row
        try:
            con.executescript(self._sqlite_schema)
            yield SqlSession(con, postgres=False)
            con.commit()
        finally:
            con.close()
