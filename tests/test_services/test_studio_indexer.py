"""Reindex của backend mới (US2, tasks T028): chỉ ghi DB riêng, không đụng thư mục dữ liệu, giữ chỉnh sửa người dùng."""

import hashlib
import json
import sqlite3

import pytest

from src.models.training import StudioUnavailableError
from src.services.studio_db import StudioPaths
from src.services.studio_indexer import StudioIndex, wilson
from tests.studio_sample import _lerobot_dataset, make_db, make_sample_tree, seed_user_rows

USER_TABLES = ("robot_user", "model_user", "assignment", "assignment_history", "job")


def tree_digest(*roots):
    """Hash đường dẫn + nội dung + mtime của mọi file dưới các thư mục (SC-006)."""
    h = hashlib.sha256()
    for root in roots:
        for p in sorted(root.rglob("*")):
            h.update(str(p.relative_to(root)).encode())
            if p.is_file():
                h.update(p.read_bytes())
                h.update(str(p.stat().st_mtime_ns).encode())
    return h.hexdigest()


def table(db, name):
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute(f"SELECT * FROM {name} ORDER BY 1")]
    finally:
        con.close()


@pytest.fixture
def setup(tmp_path):
    tree = make_sample_tree(tmp_path / "sample")
    # dataset của task đã bỏ (cube_in_box) → status "deprecated"
    _lerobot_dataset(tree.data_root, "yellowarm_cube_in_box_v2", "yellowarm_isaac", 8, ["camera1"], [("pick", 2)])
    db = make_db(tmp_path / "studio.db")
    seed_user_rows(db)
    return tree, db, StudioIndex(tree.paths(db))


def test_counts_match_sample_tree(setup):
    tree, db, index = setup
    result = index.reindex()
    # robot: 3 từ design/ (humanoid_yellowarm và yellowarm cùng thư mục yellowarm, yellowarm_orca_dual) + 1 tự tạo (my_arm);
    # task: 9 (có shop2); model: 2 checkpoint + 1 đăng ký tay
    assert result.counts == {"robot": 4, "task": 9, "dataset": 4, "train_run": 1, "model": 3, "eval_run": 4}
    assert result.seconds >= 0
    meta = {r["key"]: r["value"] for r in table(db, "meta")}
    assert json.loads(meta["counts"]) == result.counts and meta["indexed_at"]


def test_dataset_status_rules(setup):
    _, db, index = setup
    index.reindex()
    status = {r["id"]: r["status"] for r in table(db, "dataset")}
    assert status == {
        "dual_orca_pick_v1": "ok",
        "yellowarm_cube_in_box_v2": "deprecated",
        "yellowarm_pallet_l1": "ok",
        "yellowarm_pallet_l1_dropframes": "superseded",
    }
    paths = {r["id"]: r["path"] for r in table(db, "dataset")}
    assert paths["yellowarm_pallet_l1"] == "datasets/lerobot/yellowarm_pallet_l1"  # tương đối STUDIO_DATA_ROOT


def test_dataset_stats_come_from_lerobot_meta_stats(setup):
    """`stats` = meta/stats.json của LeRobot (hợp đồng của data_check / cổng 1); độ phủ của bộ pallet chỉ là dự phòng.

    Trước bản sửa: dataset ngoài `yellowarm_pallet_*` luôn có stats rỗng nên bị từ chối huấn luyện dù có meta/stats.json.
    """
    tree, db, index = setup
    lerobot_stats = {"observation.state": {"mean": [0.0], "std": [1.0]}, "action": {"mean": [0.0], "std": [1.0]}}
    (tree.data_root / "datasets" / "lerobot" / "dual_orca_pick_v1" / "meta" / "stats.json").write_text(
        json.dumps(lerobot_stats), encoding="utf-8"
    )
    index.reindex()
    stats = {r["id"]: json.loads(r["stats"]) if r["stats"] else None for r in table(db, "dataset")}
    assert stats["dual_orca_pick_v1"] == lerobot_stats
    assert stats["yellowarm_pallet_l1"] == {"coverage": {"red": 2, "blue": 1}}  # không có meta/stats.json: giữ như cũ
    assert stats["yellowarm_cube_in_box_v2"] is None  # không có cả hai: cổng 1 vẫn chặn


def test_models_per_numeric_checkpoint_last_is_final(setup):
    _, db, index = setup
    index.reindex()
    models = {r["id"]: r for r in table(db, "model")}
    assert models["smolvla_pallet_l1/000100"]["status"] == "intermediate"
    assert models["smolvla_pallet_l1/000200"]["status"] == "final"
    assert models["smolvla_pallet_l1/000100"]["source"] == "disk+user"  # có chỉnh tay trong model_user
    assert models["smolvla_pallet_l1/000100"]["name"] == "checkpoint đầu"
    assert models["custom/ban-dang-ky"]["source"] == "user" and models["custom/ban-dang-ky"]["status"] == "custom"


def test_eval_numbers_copied_and_wilson_flag(setup):
    tree, db, index = setup
    index.reindex()
    evals = {r["tag"]: r for r in table(db, "eval_run")}
    raw = json.loads((tree.data_root / "results" / "eval_l1_short.json").read_text(encoding="utf-8"))
    short = evals["eval_l1_short"]
    assert (short["lo"], short["hi"]) == tuple(raw["wilson95"])  # giữ số gốc dù lệch (FR-004)
    assert short["wilson_ok"] == 0 and evals["eval_l1_color"]["wilson_ok"] == 1
    lo, hi = wilson(15, 20)
    assert abs(evals["eval_l1_color"]["lo"] - lo) < 2e-3 and abs(evals["eval_l1_color"]["hi"] - hi) < 2e-3
    assert evals["expert_l1"]["kind"] == "expert" and evals["expert_l1"]["n"] == 6
    assert "broken" not in evals  # file hỏng bị bỏ qua, lần quét không hỏng


def test_robot_assets_relative_to_design_dir(setup):
    """`design_dir` là tên thư mục trong design/, asset tương đối thư mục đó; `robot.json` cung cấp metadata kèm thư mục."""
    tree, db, index = setup
    (tree.assets_root / "design" / "yellowarm_orca_dual" / "robot.json").write_text(
        json.dumps(
            {
                "id": "yellowarm_orca_dual",
                "name": "Hai YellowArm + hai ORCA Hand",
                "urdf": "YellowArm_Two_ORCA.urdf",
                "usd": "usd/YellowArm_Two_ORCA_sim.usda",
                "usd_ros": "usd/YellowArm_Two_ORCA_ros.usda",
            }
        ),
        encoding="utf-8",
    )
    openarm_dir = tree.assets_root / "design" / "openarm"
    openarm_dir.mkdir(parents=True, exist_ok=True)
    (openarm_dir / "robot.json").write_text(
        json.dumps({"id": "openarm", "name": "OpenArm"}), encoding="utf-8"
    )
    index.reindex()
    robots = {r["id"]: r for r in table(db, "robot")}
    dual = robots["yellowarm_orca_dual"]
    assert dual["design_dir"] == "yellowarm_orca_dual"
    assert dual["urdf"] == "YellowArm_Two_ORCA.urdf"
    assert dual["usd_ros"] == "usd/YellowArm_Two_ORCA_ros.usda"
    assert robots["openarm"]["hidden"] == 1 and robots["my_arm"]["source"] == "user"


def test_registry_robots_sharing_a_design_dir_are_all_indexed(setup):
    """design/yellowarm (không có robot.json) là thư mục của hai robot trong registry: humanoid_yellowarm (robot của tác vụ
    humanoid_pallet) và yellowarm. Cả hai phải có trong chỉ mục, mỗi robot giữ metadata của mình trong registry."""
    _, db, index = setup
    index.reindex()
    robots = {r["id"]: r for r in table(db, "robot")}
    assert robots["humanoid_yellowarm"]["design_dir"] == robots["yellowarm"]["design_dir"] == "yellowarm"
    assert (robots["humanoid_yellowarm"]["state_dim"], robots["yellowarm"]["state_dim"]) == (16, 8)
    assert robots["humanoid_yellowarm"]["urdf"] == "urdf_usd/yellowarm_description/robots/yellow_arm.urdf"


def test_user_rows_survive_reindex(setup):
    _, db, index = setup
    before = {t: table(db, t) for t in USER_TABLES}
    index.reindex()
    index.reindex()
    assert {t: table(db, t) for t in USER_TABLES} == before


def test_reindex_never_touches_data_or_assets(setup):
    tree, _, index = setup
    before = tree_digest(tree.data_root, tree.assets_root)
    index.reindex()
    assert tree_digest(tree.data_root, tree.assets_root) == before


def test_missing_db_is_unavailable_and_not_created(tmp_path):
    tree = make_sample_tree(tmp_path / "sample")
    absent = tmp_path / "absent.db"
    with pytest.raises(StudioUnavailableError, match="STUDIO_DB_PATH"):
        StudioIndex(tree.paths(absent)).reindex()
    assert not absent.exists()


def test_missing_data_root_names_variable(tmp_path):
    db = make_db(tmp_path / "studio.db")
    with pytest.raises(StudioUnavailableError, match="STUDIO_HOME"):
        StudioIndex(StudioPaths(db=db)).reindex()
    assert table(db, "robot") == []  # lỗi giữa chừng: không commit gì


def test_shop_task_registered_in_both_registries():
    """Tác vụ shop (spec 005): dataset `dual_orca_pick_shop_*` và sim shop thuộc `dual_orca_shop`, không phải task khối;
    hai registry (backend mới và app cũ) giống nhau ở phần này."""
    import importlib.util
    from pathlib import Path

    from src.services import studio_registry as new

    path = Path(__file__).resolve().parents[2] / "apps" / "Training-Management-Server" / "backend" / "app" / "registry.py"
    spec = importlib.util.spec_from_file_location("old_registry", path)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    for reg in (new, old):
        assert reg.task_for_dataset("dual_orca_pick_shop_v3_cola") == "dual_orca_shop"
        assert reg.task_for_dataset("dual_orca_pick_v1_all") == "dual_orca_pick"
        assert reg.SIM_TO_TASK["dual_orca_shop_sim.py"] == "dual_orca_shop"
        assert reg.TASKS["dual_orca_shop"]["robot_id"] == "yellowarm_orca_dual"
    assert new.TASKS["dual_orca_shop"] == old.TASKS["dual_orca_shop"]
