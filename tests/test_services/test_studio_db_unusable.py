"""DB riêng có file nhưng không dùng được (hỏng / không phải SQLite / thiếu schema) → `StudioUnavailableError` (503).

Không tạo, không sửa DB (spec FR-016); lỗi lập trình khác không bị đổi thành 503.
"""

import hashlib
import sqlite3

import pytest

from src.models.training import StudioUnavailableError
from src.services.studio_db import SCHEMA, StudioPaths, unusable_db_as_unavailable
from src.services.studio_episodes import StudioEpisodes
from src.services.studio_repository import SqliteStudioRepository
from tests.studio_sample import make_db


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _not_sqlite(tmp_path):
    p = tmp_path / "bad.db"
    p.write_bytes(b"day khong phai file sqlite " * 40)
    return p


def _wrong_schema(tmp_path):
    p = tmp_path / "other.db"
    con = sqlite3.connect(p)
    con.execute("CREATE TABLE something_else (a)")
    con.commit()
    con.close()
    return p


def _missing_column(tmp_path):
    """Đủ bảng nhưng `dataset` thiếu cột `stats`."""
    p = tmp_path / "old_schema.db"
    con = sqlite3.connect(p)
    con.executescript(SCHEMA.replace(", video_files INTEGER, stats TEXT", ", video_files INTEGER"))
    con.close()
    return p


def _empty_file(tmp_path):
    p = tmp_path / "zero.db"
    p.write_bytes(b"")
    return p


def _corrupt_pages(tmp_path):
    """Đầu file hợp lệ nhưng trang dữ liệu bị ghi đè: lỗi nổi lên giữa truy vấn."""
    p = make_db(tmp_path / "corrupt.db")
    con = sqlite3.connect(p)
    con.executemany("INSERT INTO dataset (id, note) VALUES (?, ?)", [(f"d{i}", "x" * 500) for i in range(400)])
    con.commit()
    con.close()
    raw = bytearray(p.read_bytes())
    page = 4096
    for off in range(page * 3, len(raw), page):  # giữ trang 1 (header + sqlite_master), phá các trang dữ liệu
        raw[off : off + 64] = b"\xff" * 64
    p.write_bytes(bytes(raw))
    return p


UNUSABLE = {
    "not_sqlite": (_not_sqlite, "bị hỏng hoặc không phải file SQLite"),
    "wrong_schema": (_wrong_schema, "thiếu bảng"),
    "missing_column": (_missing_column, "thiếu cột dataset.stats"),
    "zero_bytes": (_empty_file, "thiếu bảng"),
}


@pytest.mark.parametrize("case", sorted(UNUSABLE))
def test_unusable_db_is_unavailable_names_variable_and_is_untouched(tmp_path, case):
    make, phrase = UNUSABLE[case]
    db = make(tmp_path)
    before = _digest(db)
    repo = SqliteStudioRepository(StudioPaths(db=db))
    with pytest.raises(StudioUnavailableError) as exc:
        repo.list_datasets()
    msg = str(exc.value)
    assert "STUDIO_DB_PATH" in msg and phrase in msg and "không tự tạo hay sửa DB" in msg
    assert _digest(db) == before  # không tạo bảng, không sửa file
    assert sorted(p.name for p in tmp_path.iterdir()) == [db.name]  # không sinh file -journal / -wal


@pytest.mark.parametrize("case", sorted(UNUSABLE))
def test_write_connection_also_refuses_unusable_db(tmp_path, case):
    db = UNUSABLE[case][0](tmp_path)
    before = _digest(db)
    with pytest.raises(StudioUnavailableError, match="STUDIO_DB_PATH"):
        StudioPaths(db=db).connect_rw()
    assert _digest(db) == before


def test_corruption_found_mid_query_is_unavailable(tmp_path):
    db = _corrupt_pages(tmp_path)
    with pytest.raises(StudioUnavailableError, match="bị hỏng"):
        SqliteStudioRepository(StudioPaths(db=db)).list_datasets()


def test_episode_reader_also_reports_unusable_db(tmp_path):
    paths = StudioPaths(db=_not_sqlite(tmp_path), data_root=tmp_path)
    with pytest.raises(StudioUnavailableError, match="STUDIO_DB_PATH"):
        StudioEpisodes(paths).list_episodes("x", 0, 50, None)


def test_valid_empty_db_lists_nothing_and_is_not_written(tmp_path):
    db = make_db(tmp_path / "empty.db")
    before = _digest(db)
    repo = SqliteStudioRepository(StudioPaths(db=db))
    assert repo.list_datasets() == [] and repo.get_dataset("x") is None
    assert _digest(db) == before


def test_programming_errors_are_not_masked(tmp_path):
    """SQL sai / bảng không có trong truy vấn là lỗi lập trình: nổi lên nguyên vẹn, không thành 503."""
    db = make_db(tmp_path / "ok.db")
    con = StudioPaths(db=db).connect_ro()
    try:
        with pytest.raises(sqlite3.OperationalError), unusable_db_as_unavailable(db):
            con.execute("SELECT * FROM khong_co_bang_nay")
        with pytest.raises(sqlite3.OperationalError), unusable_db_as_unavailable(db):
            con.execute("SELEC 1")
    finally:
        con.close()
    with pytest.raises(ZeroDivisionError), unusable_db_as_unavailable(db):
        1 / 0  # noqa: B018
