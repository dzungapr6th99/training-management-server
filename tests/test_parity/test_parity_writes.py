"""Đối chiếu 10 endpoint ghi #23–32 giữa backend cũ và backend mới (spec SC-002, tasks T031).

Mỗi bản: DB riêng (bản sao của cùng một DB gốc) và cây dữ liệu mẫu riêng. Chạy cùng một chuỗi thao tác rồi so:
response từng bước, nội dung bảng người dùng (bỏ cột thời gian) và toàn bộ bảng chỉ mục sau reindex.
Ngoại lệ: FR-007a.1 (so status 400 + `detail` là chuỗi, câu mới kiểm riêng); `reindex.seconds`, `meta.indexed_at`;
các khác biệt có chủ đích của bảng chỉ mục (`index_row_for_parity`, xem test_parity_index).
"""

import sqlite3
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from src.main import app as new_app
from src.main import wire_training
from src.services.studio_manage import MODEL_PATH_OUTSIDE_ROOT
from tests.studio_sample import (
    copy_db,
    declare_old_registry_robots,
    index_row_for_parity,
    index_with_old_backend,
    make_sample_tree,
    old_backend,
)
from tests.test_parity.conftest import assert_same_json

pytestmark = pytest.mark.parity

URDF = "urdf_usd/yellowarm_description/robots/yellow_arm.urdf"
USD = "urdf_usd/yellowarm_description/robots/yellow_arm/yellow_arm.usd"
CKPT = "outputs/smolvla_pallet_l1/checkpoints/000200/pretrained_model"
NEW_ROBOT = {"id": "new_arm", "name": "Tay mới", "design_dir": "yellowarm", "urdf": URDF, "usd": USD}
OUTSIDE = {"name": "ngoài gốc", "path": "../../../somewhere/pretrained_model"}

# (method, url, json body) — thứ tự quan trọng: các bước sau dựa vào trạng thái các bước trước
STEPS = [
    ("POST", "/api/reindex", None),
    ("POST", "/api/robots", NEW_ROBOT),
    ("POST", "/api/robots", NEW_ROBOT),  # 409 trùng
    ("POST", "/api/robots", {**NEW_ROBOT, "id": "A"}),  # 400 id
    ("POST", "/api/robots", {**NEW_ROBOT, "id": "arm2", "urdf": "nope.urdf"}),  # 400 file
    ("POST", "/api/robots", {**NEW_ROBOT, "id": "arm3", "design_dir": "../x"}),  # 400 design_dir
    ("PUT", "/api/robots/new_arm", {"notes": "ghi chú", "cameras": ["camera1"]}),
    ("PUT", "/api/robots/yellowarm", {"description": "mô tả mới", "id": "bỏ qua"}),
    ("PUT", "/api/robots/yellowarm", {"urdf": ""}),  # 400
    ("PUT", "/api/robots/nope", {"name": "x"}),  # 404
    ("DELETE", "/api/robots/humanoid_yellowarm", None),
    ("POST", "/api/robots/humanoid_yellowarm/restore", None),
    ("POST", "/api/robots/humanoid_yellowarm/restore", None),  # 404 không còn ẩn
    ("DELETE", "/api/robots/nope", None),
    ("POST", "/api/robots/yellowarm/assign", {"slot": "policy", "ref_id": "x"}),  # 400 slot
    ("POST", "/api/robots/yellowarm/assign", {"slot": "model", "ref_id": "smolvla_pallet_l1/000200"}),  # 409
    ("POST", "/api/robots/humanoid_yellowarm/assign", {"slot": "model", "ref_id": "smolvla_pallet_l1/000200"}),  # 409 cam
    ("POST", "/api/robots/yellowarm_orca_dual/assign", {"slot": "dataset", "ref_id": "dual_orca_pick_v1", "note": "n"}),
    ("POST", "/api/robots/yellowarm_orca_dual/assign", {"slot": "dataset", "ref_id": None}),
    ("POST", "/api/robots/nope/assign", {"slot": "model", "ref_id": None}),  # 404
    ("POST", "/api/robots/yellowarm/assign", {"slot": "model"}),  # 422 thiếu ref_id
    ("POST", "/api/models", {"name": "Bản thử", "path": CKPT, "robot_id": "humanoid_yellowarm"}),
    ("POST", "/api/models", {"name": "bản thử", "path": CKPT}),  # 409
    ("POST", "/api/models", {"name": "", "path": CKPT}),  # 400
    ("POST", "/api/models", {"name": "x", "path": "outputs"}),  # 400 không có config.json
    ("POST", "/api/models", {"name": "y", "path": CKPT, "dataset_id": "nope"}),  # 400 ref
    ("PUT", "/api/model-edit?id=smolvla_pallet_l1/000200", {"notes": "tốt", "path": "bỏ qua"}),
    ("PUT", "/api/model-edit?id=smolvla_pallet_l1/000200", {"status": "x"}),  # 400
    ("PUT", "/api/model-edit?id=nope", {"name": "x"}),  # 404
    ("DELETE", "/api/model-edit?id=smolvla_pallet_l1/000100", None),
    ("POST", "/api/model-restore?id=smolvla_pallet_l1/000100", None),
    ("POST", "/api/model-restore?id=nope", None),  # 404
    ("DELETE", "/api/model-edit?id=custom/b-n-th", None),
    ("DELETE", "/api/model-edit?id=nope", None),  # 404
    ("DELETE", "/api/robots/new_arm", None),
    ("DELETE", "/api/robots/openarm", None),
    ("GET", "/api/robots?include_hidden=true", None),
    ("GET", "/api/models?include_hidden=true", None),
    ("GET", "/api/robots/humanoid_yellowarm", None),
    ("GET", "/api/overview", None),
]

TIME_COLUMNS = {"updated", "at", "created", "started", "ended"}
USER_TABLES = ("robot_user", "model_user", "assignment", "assignment_history", "job")
INDEX_TABLES = ("robot", "task", "dataset", "train_run", "model", "eval_run")


@dataclass
class WritePair:
    old: AsyncClient
    new: AsyncClient
    db_old: Path
    db_new: Path


@pytest_asyncio.fixture
async def write_pair(monkeypatch, tmp_path) -> AsyncIterator[WritePair]:
    tree_old = make_sample_tree(tmp_path / "tree_old")
    tree_new = make_sample_tree(tmp_path / "tree_new")
    declare_old_registry_robots(tree_new)
    base = index_with_old_backend(monkeypatch, tree_old, tmp_path / "base.db")
    db_old, db_new = copy_db(base, tmp_path / "old.db"), copy_db(base, tmp_path / "new.db")
    old = old_backend(monkeypatch, tree_old, db_old)
    previous = new_app.state.studio_paths
    wire_training(new_app, tree_new.paths(db_new))
    try:
        async with (
            AsyncClient(transport=ASGITransport(app=old.app), base_url="http://old") as c_old,
            AsyncClient(transport=ASGITransport(app=new_app), base_url="http://new") as c_new,
        ):
            yield WritePair(c_old, c_new, db_old, db_new)
    finally:
        wire_training(new_app, previous)


def dump(db: Path, tables) -> dict:
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    try:
        out = {}
        for t in tables:
            rows = (index_row_for_parity(t, dict(r)) for r in con.execute(f"SELECT * FROM {t}"))
            out[t] = sorted(tuple((k, v) for k, v in r.items() if k not in TIME_COLUMNS) for r in rows)
        out["meta"] = [tuple(r) for r in con.execute("SELECT * FROM meta WHERE key != 'indexed_at'")]
        return out
    finally:
        con.close()


# Status dự định của từng bước: phép so chỉ có nghĩa khi chuỗi thao tác đi qua cả nhánh thành công lẫn từng loại lỗi.
EXPECTED_STATUS = [200, 200, 409, 400, 400, 400, 200, 200, 400, 404, 200, 200, 404, 404, 400, 409, 409, 200, 200, 404]
EXPECTED_STATUS += [422, 200, 409, 400, 400, 400, 200, 400, 404, 200, 200, 404, 200, 404, 200, 200, 200, 200, 200, 200]


async def test_write_sequence_matches_old_backend(write_pair):
    statuses = []
    for method, url, body in STEPS:
        kwargs = {"json": body} if body is not None else {}
        old = await write_pair.old.request(method, url, **kwargs)
        new = await write_pair.new.request(method, url, **kwargs)
        assert new.status_code == old.status_code, (method, url, old.text, new.text)
        assert_same_json(old.json(), new.json(), (method, url, old.text, new.text))
        statuses.append(new.status_code)
    assert statuses == EXPECTED_STATUS
    assert dump(write_pair.db_new, USER_TABLES + INDEX_TABLES) == dump(write_pair.db_old, USER_TABLES + INDEX_TABLES)


async def test_model_path_outside_root_is_the_only_reworded_message(write_pair):
    """FR-007a.1: cùng status 400, `detail` là chuỗi; câu chữ mới kiểm theo spec."""
    old = await write_pair.old.post("/api/models", json=OUTSIDE)
    new = await write_pair.new.post("/api/models", json=OUTSIDE)
    assert old.status_code == new.status_code == 400
    assert isinstance(old.json()["detail"], str) and isinstance(new.json()["detail"], str)
    # Bản cũ sau PR #27 (Dũng, `d488ae9`) đổi câu này; bản mới vẫn dùng câu riêng theo FR-007a.1.
    assert old.json()["detail"] == "path phải nằm trong training-management-server/ hoặc thư mục outputs/models đã cấu hình"
    assert new.json()["detail"] == MODEL_PATH_OUTSIDE_ROOT
    assert dump(write_pair.db_new, USER_TABLES) == dump(write_pair.db_old, USER_TABLES)
