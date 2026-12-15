"""Script tạo DB riêng mới (`python -m src.services.studio_init_db`) và câu hướng dẫn kèm 503."""

import hashlib
import sqlite3

import pytest

from src.models.training import StudioUnavailableError
from src.services import studio_init_db
from src.services.studio_db import INIT_HINT, OLD_DEFAULT_DB, StudioPaths
from src.services.studio_init_db import InitError, create_db
from src.services.studio_repository import SqliteStudioRepository
from tests.studio_sample import make_sample_tree, old_backend


def schema_of(db):
    con = sqlite3.connect(db)
    try:
        # cột catalog chỉ bản mới có (robot.sensors, dataset.features / sensors): indexer cũng tự thêm vào DB cũ
        new_only = (", sensors TEXT", ", features TEXT")
        objects = sorted((t, n, tb, sql if sql is None else _strip(sql, new_only))
                         for t, n, tb, sql in con.execute("SELECT type, name, tbl_name, sql FROM sqlite_master"))
        return objects, con.execute("PRAGMA user_version").fetchone()[0]
    finally:
        con.close()


def _strip(sql, parts):
    for p in parts:
        sql = sql.replace(p, "")
    return sql


@pytest.mark.parity
def test_created_db_matches_old_backend_db_init(tmp_path, monkeypatch):
    """Cùng bảng, cột, khóa, chỉ mục và user_version với DB mà `db.init()` của bản cũ tạo."""
    tree = make_sample_tree(tmp_path / "sample")
    old_db = tmp_path / "old.db"
    old = old_backend(monkeypatch, tree, old_db)
    old.db.init()
    new_db = create_db(tmp_path / "new.db")
    assert schema_of(new_db) == schema_of(old_db)
    assert schema_of(new_db)[1] == 3


def test_new_db_is_usable_and_empty(tmp_path):
    db = create_db(tmp_path / "sub" / "dir" / "studio.db")  # tạo cả thư mục cha
    repo = SqliteStudioRepository(StudioPaths(db=db))
    assert repo.list_datasets() == []
    assert not list(db.parent.glob("*.init-tmp"))


def test_refuses_existing_file_and_never_touches_it(tmp_path):
    for content in (b"not a sqlite file", b""):
        db = tmp_path / "exists.db"
        db.write_bytes(content)
        digest = hashlib.sha256(db.read_bytes()).hexdigest()
        with pytest.raises(InitError, match="đã tồn tại; script không ghi đè"):
            create_db(db)
        assert hashlib.sha256(db.read_bytes()).hexdigest() == digest


def test_refuses_old_backend_default_db(tmp_path):
    with pytest.raises(InitError, match="DB của backend cũ"):
        create_db(OLD_DEFAULT_DB)
    assert not OLD_DEFAULT_DB.with_name(OLD_DEFAULT_DB.name + ".init-tmp").exists()


def test_main_creates_and_reindexes(tmp_path, monkeypatch, capsys):
    tree = make_sample_tree(tmp_path / "sample")
    monkeypatch.setattr(
        studio_init_db.StudioPaths,
        "from_settings",
        classmethod(lambda cls, s: StudioPaths(data_root=tree.data_root, assets_root=tree.assets_root)),
    )
    db = tmp_path / "studio.db"
    assert studio_init_db.main(["--db", str(db), "--reindex"]) == 0
    out = capsys.readouterr().out
    assert "đã tạo" in out and "'dataset': 3" in out
    assert {d.id for d in SqliteStudioRepository(tree.paths(db)).list_datasets()} >= {"yellowarm_pallet_l1"}
    assert studio_init_db.main(["--db", str(db)]) == 1  # chạy lại: không ghi đè
    assert "đã tồn tại" in capsys.readouterr().err


def test_main_without_path_and_reindex_without_roots(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(studio_init_db.StudioPaths, "from_settings", classmethod(lambda cls, s: StudioPaths()))
    assert studio_init_db.main([]) == 2
    assert "STUDIO_DB_PATH" in capsys.readouterr().err
    db = tmp_path / "x.db"
    assert studio_init_db.main(["--db", str(db), "--reindex"]) == 1  # DB đã tạo, thiếu thư mục dữ liệu
    err = capsys.readouterr().err
    assert db.exists() and "DB đã tạo nhưng chưa lập chỉ mục" in err and "STUDIO_" in err


@pytest.mark.parametrize("kind", ["chua_cau_hinh", "khong_co_file", "hong", "sai_schema"])
def test_503_messages_tell_how_to_create_db(tmp_path, kind):
    db = tmp_path / "studio.db"
    if kind == "hong":
        db.write_bytes(b"not a sqlite file " * 40)
    elif kind == "sai_schema":
        sqlite3.connect(db).execute("CREATE TABLE x (a)").connection.close()
    paths = StudioPaths(db=None if kind == "chua_cau_hinh" else db)
    with pytest.raises(StudioUnavailableError) as exc:
        SqliteStudioRepository(paths).list_datasets()
    want = "STUDIO_HOME" if kind == "chua_cau_hinh" else "STUDIO_DB_PATH"  # chưa cấu hình: chỉ cần điền STUDIO_HOME
    assert want in str(exc.value) and INIT_HINT in str(exc.value)
    assert db.exists() == (kind in ("hong", "sai_schema"))  # không tạo file khi chưa có


def test_503_for_old_backend_db_also_tells_how_to_create_db():
    """FR-016: trỏ vào DB mặc định của backend cũ → 503 kèm hướng dẫn tạo DB riêng; không mở, không tạo file."""
    existed = OLD_DEFAULT_DB.exists()
    with pytest.raises(StudioUnavailableError) as exc:
        SqliteStudioRepository(StudioPaths(db=OLD_DEFAULT_DB)).list_datasets()
    msg = str(exc.value)
    assert "DB của backend cũ" in msg and "STUDIO_DB_PATH" in msg and INIT_HINT in msg
    assert OLD_DEFAULT_DB.exists() == existed


# ---------------------------------------------------------------- tạo DB đồng thời: không bao giờ ghi đè


def test_concurrent_create_same_path_exactly_one_wins(tmp_path):
    import threading

    db = tmp_path / "race.db"
    barrier = threading.Barrier(8)
    ok, refused, other = [], [], []

    def worker():
        barrier.wait()
        try:
            ok.append(create_db(db))
        except InitError:
            refused.append(1)
        except BaseException as exc:  # lỗi lạ: test phải fail
            other.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert other == [] and len(ok) == 1 and len(refused) == 7
    assert schema_of(db)[1] == 3
    assert not list(tmp_path.glob("*.init-tmp"))


def test_file_created_by_other_process_midway_is_never_overwritten(tmp_path, monkeypatch):
    """Tiến trình khác tạo đúng đường dẫn sau lúc kiểm `exists()` và trước lúc đặt file: script dừng, không ghi đè."""
    db = tmp_path / "studio.db"
    original = studio_init_db.check_schema

    def check_then_other_process_creates(con, path):
        original(con, path)
        db.write_bytes(b"db cua tien trinh khac")

    monkeypatch.setattr(studio_init_db, "check_schema", check_then_other_process_creates)
    with pytest.raises(InitError, match="đã tồn tại"):
        create_db(db)
    assert db.read_bytes() == b"db cua tien trinh khac"
    assert not list(tmp_path.glob("*.init-tmp"))


def test_fallback_without_hard_links_still_never_overwrites(tmp_path, monkeypatch):
    def no_links(src, dst):
        raise OSError("hệ thống file không hỗ trợ hard link")

    monkeypatch.setattr(studio_init_db.os, "link", no_links)
    db = create_db(tmp_path / "a.db")
    assert schema_of(db)[1] == 3 and not list(tmp_path.glob("*.init-tmp"))

    other = tmp_path / "b.db"
    original = studio_init_db.check_schema

    def check_then_other_process_creates(con, path):
        original(con, path)
        other.write_bytes(b"khac")

    monkeypatch.setattr(studio_init_db, "check_schema", check_then_other_process_creates)
    with pytest.raises(InitError, match="đã tồn tại"):
        create_db(other)
    assert other.read_bytes() == b"khac" and not list(tmp_path.glob("*.init-tmp"))
