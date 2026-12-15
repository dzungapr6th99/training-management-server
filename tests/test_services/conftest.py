"""Fixture cho test service của Training app (spec 001).

`studio`: cây dữ liệu mẫu + DB riêng đã lập chỉ mục. Tạm thời DB do indexer của bản cũ dựng (chuẩn đối chiếu);
khi có reindex của bản mới (US2) thì test reindex kiểm riêng (tasks T028).
"""

from dataclasses import dataclass
from pathlib import Path

import pytest

from src.services.studio_db import StudioPaths
from tests.studio_sample import SampleTree, index_with_old_backend, make_db, make_sample_tree


@dataclass
class Studio:
    tree: SampleTree
    paths: StudioPaths
    db: Path


@pytest.fixture
def studio(tmp_path, monkeypatch) -> Studio:
    tree = make_sample_tree(tmp_path / "sample")
    db = index_with_old_backend(monkeypatch, tree, tmp_path / "studio.db")
    return Studio(tree, tree.paths(db), db)


@pytest.fixture
def empty_studio(tmp_path) -> Studio:
    """DB đúng schema nhưng chưa có hàng nào (spec FR-014: danh sách rỗng, không 503)."""
    tree = make_sample_tree(tmp_path / "sample")
    db = make_db(tmp_path / "empty.db")
    return Studio(tree, tree.paths(db), db)
