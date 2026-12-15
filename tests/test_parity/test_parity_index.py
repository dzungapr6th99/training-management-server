"""Đối chiếu bộ lập chỉ mục: bản cũ và bản mới quét cùng cây mẫu phải ghi ra cùng nội dung bảng chỉ mục.

Vì sao có: test parity của route đọc dùng chung một DB do bản cũ dựng, nên không bắt được chỗ hai bộ lập chỉ mục ghi khác
nhau. Gộp dev 17/11 phát hiện đúng loại lệch này (bản cũ sau PR #27 của Dũng đổi đường dẫn asset của robot, `design_dir`,
`sim_script`), nên thêm test so trực tiếp bảng chỉ mục.

Khác biệt có chủ đích (`index_row_for_parity`): bản mới chỉ nhận robot có trên đĩa (054bf18), nên cây mẫu khai báo thêm
các robot bản cũ lấy từ registry (`declare_old_registry_robots`) và cột `source` ghi `disk` thay `registry`; tác vụ
franka_shelf_pick đã gộp sang shelfpicking_local_data (89cb88a).
"""

import sqlite3

import pytest

from src.services.studio_indexer import StudioIndex
from tests.studio_sample import (
    RETIRED_TASKS,
    declare_old_registry_robots,
    index_row_for_parity,
    make_db,
    make_sample_tree,
    old_backend,
)

pytestmark = pytest.mark.parity

INDEX_TABLES = ("robot", "task", "dataset", "train_run", "model", "eval_run")


def _rows(db, table):
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    try:
        rows = (index_row_for_parity(table, dict(r)) for r in con.execute(f"SELECT * FROM {table}"))
        return sorted(rows, key=lambda r: str(next(iter(r.values()))))
    finally:
        con.close()


def test_new_indexer_writes_same_index_as_old_backend(tmp_path, monkeypatch):
    tree = make_sample_tree(tmp_path / "sample")
    declare_old_registry_robots(tree)
    old_db, new_db = make_db(tmp_path / "old.db"), make_db(tmp_path / "new.db")
    old_backend(monkeypatch, tree, old_db).indexer.reindex()
    StudioIndex(tree.paths(new_db)).reindex()
    for table in INDEX_TABLES:
        assert _rows(new_db, table) == _rows(old_db, table), table


def test_retired_tasks_are_deprecated_in_new_index(tmp_path):
    """Ngoại lệ RETIRED_TASKS chỉ bỏ qua tên / mô tả / trạng thái vì tác vụ đã gộp: trạng thái phải là deprecated."""
    db = make_db(tmp_path / "new.db")
    StudioIndex(make_sample_tree(tmp_path / "sample").paths(db)).reindex()
    con = sqlite3.connect(db)
    try:
        status = dict(con.execute("SELECT id, status FROM task").fetchall())
    finally:
        con.close()
    assert all(status[t] == "deprecated" for t in RETIRED_TASKS)
