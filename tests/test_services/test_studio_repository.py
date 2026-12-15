"""SqliteStudioRepository đọc đúng chỉ mục của Training app (ADR-012).

Dựng một studio.db nhỏ cùng schema với `apps/Training-Management-Server/backend/app/db.py`
(chỉ hai bảng cần), không cần dữ liệu thật ~200 GB.
"""

import json
import sqlite3

import pytest

from src.models.training import StudioUnavailableError
from src.services.studio_db import SCHEMA, StudioPaths
from src.services.studio_repository import SqliteStudioRepository


def make_studio_db(path) -> None:
    # Schema đầy đủ v3: backend mới từ chối DB thiếu bảng / cột (503), nên fixture không còn dựng riêng 2 bảng.
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    rows = [
        (
            "arm_pick_v1",
            "datasets/lerobot/arm_pick_v1",
            "yellowarm",
            "pick_cube",
            "ok",
            50,
            15000,
            ["front", "wrist"],
            {"action": {"mean": [0.0]}},
        ),
        (
            "arm_pick_v0",
            "datasets/lerobot/arm_pick_v0",
            "yellowarm",
            "pick_cube",
            "superseded",
            20,
            6000,
            ["front"],
            None,
        ),
        ("pallet_v3", "datasets/lerobot/pallet_v3", "humanoid", "humanoid_pallet", "ok", 200, 90000, ["head"], None),
    ]
    for did, path_, robot, task, status, eps, frames, cams, stats in rows:
        con.execute(
            "INSERT INTO dataset (id, path, robot_id, task_id, status, episodes, frames, fps, state_dim, action_dim, cameras, stats) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, 30.0, 8, 8, ?, ?)",
            (did, path_, robot, task, status, eps, frames, json.dumps(cams), json.dumps(stats) if stats else None),
        )
    con.execute(
        "INSERT INTO train_run (id, model_type, dataset_id, steps, final_loss) "
        "VALUES ('smolvla_arm_pick', 'smolvla', 'arm_pick_v1', 20000, 0.031)"
    )
    con.commit()
    con.close()


@pytest.fixture
def repo(tmp_path):
    db = tmp_path / "studio.db"
    make_studio_db(db)
    return SqliteStudioRepository(StudioPaths(db=db))


def test_list_puts_current_datasets_first_and_decodes_json(repo):
    datasets = repo.list_datasets()
    assert [d.id for d in datasets] == ["arm_pick_v1", "pallet_v3", "arm_pick_v0"]
    assert datasets[0].cameras == ["front", "wrist"]


def test_list_filters_by_robot_task_and_status(repo):
    assert [d.id for d in repo.list_datasets(robot="yellowarm")] == ["arm_pick_v1", "arm_pick_v0"]
    assert [d.id for d in repo.list_datasets(task="humanoid_pallet")] == ["pallet_v3"]
    assert [d.id for d in repo.list_datasets(robot="yellowarm", include_old=False)] == ["arm_pick_v1"]


def test_detail_includes_stats_and_trained_runs(repo):
    detail = repo.get_dataset("arm_pick_v1")
    assert detail is not None
    assert detail.stats == {"action": {"mean": [0.0]}}
    assert [r.id for r in detail.trained_runs] == ["smolvla_arm_pick"]


def test_detail_missing_dataset_returns_none(repo):
    assert repo.get_dataset("nope") is None


def test_missing_db_file_says_no_index_yet(tmp_path):
    """Chưa có DB riêng: báo chưa có chỉ mục, nêu STUDIO_DB_PATH, không tạo file (spec FR-014, FR-016)."""
    absent = tmp_path / "absent.db"
    with pytest.raises(StudioUnavailableError, match="STUDIO_DB_PATH") as exc:
        SqliteStudioRepository(StudioPaths(db=absent)).list_datasets()
    assert "chưa có chỉ mục" in str(exc.value).lower()
    assert "backend cũ một lần" not in str(exc.value)
    assert not absent.exists()


def test_unconfigured_db_path_says_which_variable(tmp_path):
    with pytest.raises(StudioUnavailableError, match="STUDIO_HOME"):
        SqliteStudioRepository(StudioPaths()).list_datasets()


def test_empty_db_with_schema_returns_empty_list(tmp_path):
    """DB đúng schema nhưng chưa có dữ liệu → danh sách rỗng, không phải lỗi (spec FR-014)."""
    from src.services.studio_db import SCHEMA

    db = tmp_path / "empty.db"
    con = sqlite3.connect(db)
    con.executescript(SCHEMA)
    con.close()
    assert SqliteStudioRepository(StudioPaths(db=db)).list_datasets() == []


def test_repository_never_writes(repo):
    with repo._connect() as con, pytest.raises(sqlite3.OperationalError):
        con.execute("DELETE FROM dataset")
