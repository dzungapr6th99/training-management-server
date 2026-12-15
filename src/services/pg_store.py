"""Kết nối Neon Postgres bằng `psycopg` (pooled `DATABASE_URL` cho query, direct `DATABASE_URL_UNPOOLED` cho DDL)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any


def _import_psycopg():
    try:
        import psycopg  # noqa: PLC0415
        from psycopg.rows import dict_row  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError("Cần cài `psycopg[binary]` khi cấu hình DATABASE_URL (Neon Postgres).") from exc
    return psycopg, dict_row


class PostgresStore:
    """Wrapper gọn cho Neon Postgres: DDL chạy 1 lần qua direct connection, runtime query qua pooled connection."""

    def __init__(self, database_url: str, *, unpooled_url: str | None = None, schema_sql: str = ""):
        self.database_url = database_url.strip()
        self.unpooled_url = (unpooled_url or "").strip() or self.database_url
        self._schema_sql = schema_sql
        self._schema_ready = False

    def ensure_schema(self) -> None:
        if self._schema_ready or not self._schema_sql:
            return
        psycopg, _ = _import_psycopg()
        # Theo best practice của Neon: chạy DDL/migration qua direct (unpooled) connection.
        with psycopg.connect(self.unpooled_url, connect_timeout=15) as con:
            with con.cursor() as cur:
                for stmt in (s.strip() for s in self._schema_sql.split(";") if s.strip()):
                    cur.execute(stmt)
            con.commit()
        self._schema_ready = True

    @contextmanager
    def connection(self) -> Iterator[Any]:
        self.ensure_schema()
        psycopg, dict_row = _import_psycopg()
        con = psycopg.connect(self.database_url, row_factory=dict_row, connect_timeout=15)
        try:
            yield con
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()
