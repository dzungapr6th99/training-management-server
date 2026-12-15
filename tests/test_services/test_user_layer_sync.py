"""Đồng bộ phần người dùng nhập trong studio.db qua Neon (`src/services/user_layer_sync.py`); một file SQLite đứng thay
Neon, hai studio.db là hai máy."""

from __future__ import annotations

import sqlite3

import pytest

from src.services.studio_db import SCHEMA, StudioPaths
from src.services.user_layer_sync import UserLayerSync


def _machine(tmp_path, name, neon, applied=None):
    root = tmp_path / name
    root.mkdir()
    db = root / "studio.db"
    con = sqlite3.connect(db)
    con.executescript(SCHEMA)
    con.commit()
    con.close()
    paths = StudioPaths(db=db, data_root=root)
    hook = (lambda: applied.append(name)) if applied is not None else None
    return paths, UserLayerSync(paths, db_path=neon, origin=name, on_applied=hook)


def _q(paths, sql, args=()):
    with paths.session() as con:
        return [tuple(r) for r in con.execute(sql, args).fetchall()]


@pytest.fixture
def pair(tmp_path):
    neon = tmp_path / "neon.db"
    applied: list[str] = []
    a, sa = _machine(tmp_path, "gpu", neon, applied)
    b, sb = _machine(tmp_path, "prod", neon, applied)
    return a, sa, b, sb, applied


def test_new_server_gets_user_rows_back(pair):
    a, sa, b, sb, applied = pair
    _q(a, "INSERT INTO model_user VALUES ('m1', '{\"name\": \"Bản tốt\"}', 0, 0, '2026-12-11T10:00:00')")
    _q(a, "INSERT INTO assignment VALUES ('r1', 'model', 'm1', 'demo', '2026-12-11T10:00:00')")
    _q(a, "INSERT INTO assignment_history (robot_id, slot, ref_id, note, at) VALUES ('r1','model','m1','demo','t1')")
    assert len(sa.sync().pushed) == 3
    rep = sb.sync()
    assert len(rep.applied) == 3 and applied == ["prod"]
    assert _q(b, "SELECT id, data FROM model_user") == [("m1", '{"name": "Bản tốt"}')]
    assert _q(b, "SELECT robot_id, slot, ref_id FROM assignment") == [("r1", "model", "m1")]
    assert _q(b, "SELECT robot_id, ref_id, at FROM assignment_history") == [("r1", "m1", "t1")]
    assert sa.sync().pushed == [] and sb.sync().applied == []  # đã thống nhất: lượt sau không làm gì


def test_edit_and_delete_move_between_machines(pair):
    a, sa, b, sb, _ = pair
    _q(a, "INSERT INTO robot_user VALUES ('r1', '{}', 0, 1, '2026-12-11T10:00:00')")
    _q(a, "INSERT INTO assignment VALUES ('r1', 'dataset', 'd1', NULL, '2026-12-11T10:00:00')")
    sa.sync()
    sb.sync()
    _q(b, "UPDATE robot_user SET hidden=1, updated='2026-12-11T11:00:00' WHERE id='r1'")
    _q(b, "DELETE FROM assignment WHERE robot_id='r1'")
    sb.sync()
    rep = sa.sync()
    assert _q(a, "SELECT hidden FROM robot_user") == [(1,)]
    assert _q(a, "SELECT * FROM assignment") == [] and len(rep.deleted_here) == 1


def test_wiped_neon_never_deletes_local_rows(pair, tmp_path):
    a, sa, _, _, _ = pair
    _q(a, "INSERT INTO model_user VALUES ('m1', '{}', 0, 1, 't')")
    sa.sync()
    con = sqlite3.connect(tmp_path / "neon.db")
    con.execute("DELETE FROM studio_user_row")
    con.commit()
    con.close()
    assert len(sa.sync().pushed) == 1
    assert _q(a, "SELECT id FROM model_user") == [("m1",)]


def test_both_edited_newer_timestamp_wins(pair):
    a, sa, b, sb, _ = pair
    _q(a, "INSERT INTO model_user VALUES ('m1', '{}', 0, 0, '2026-12-11T10:00:00')")
    sa.sync()
    sb.sync()
    _q(a, "UPDATE model_user SET data='{\"name\": \"cũ\"}', updated='2026-12-11T10:05:00'")
    _q(b, "UPDATE model_user SET data='{\"name\": \"mới\"}', updated='2026-12-11T10:09:00'")
    sa.sync()
    sb.sync()  # cả hai cùng sửa: bản của prod mới hơn nên được đẩy
    sa.sync()
    assert _q(a, "SELECT data FROM model_user") == [('{"name": "mới"}',)]
    assert _q(b, "SELECT data FROM model_user") == [('{"name": "mới"}',)]


def test_history_ids_differ_between_machines(pair):
    a, sa, b, sb, _ = pair
    _q(b, "INSERT INTO assignment_history (robot_id, slot, ref_id, note, at) VALUES ('r2','model','m2',NULL,'t0')")
    _q(a, "INSERT INTO assignment_history (robot_id, slot, ref_id, note, at) VALUES ('r1','model','m1',NULL,'t1')")
    sa.sync()
    sb.sync()
    sa.sync()
    want = [("r1", "m1"), ("r2", "m2")]
    assert sorted(_q(a, "SELECT robot_id, ref_id FROM assignment_history")) == want
    assert sorted(_q(b, "SELECT robot_id, ref_id FROM assignment_history")) == want
