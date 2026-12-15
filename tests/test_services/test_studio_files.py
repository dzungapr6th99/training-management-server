"""Phần đọc file, không cần DB (US1, tasks T016): thư mục design, đường loss, log job."""

import pytest

from src.models.training import StudioUnavailableError
from src.services.studio_db import StudioPaths
from src.services.studio_indexer import StudioLossCurves
from src.services.studio_jobs import StudioJobLogs
from src.services.studio_repository import SqliteStudioRepository


def test_design_dirs_skip_private_and_mesh_folders(studio):
    dirs = {d.dir: d for d in SqliteStudioRepository(studio.paths).design_dirs()}
    assert set(dirs) == {"yellowarm", "yellowarm_orca_dual"}  # bỏ "_private"
    assert dirs["yellowarm_orca_dual"].urdf == ["YellowArm_Two_ORCA.urdf"]  # bỏ meshes/
    assert dirs["yellowarm_orca_dual"].usd == ["usd/YellowArm_Two_ORCA_ros.usda", "usd/YellowArm_Two_ORCA_sim.usda"]


def test_design_dirs_without_design_folder_is_empty(tmp_path):
    assert SqliteStudioRepository(StudioPaths(assets_root=tmp_path)).design_dirs() == []


def test_design_dirs_without_assets_setting_names_variable():
    with pytest.raises(StudioUnavailableError, match="STUDIO_HOME"):  # một biến duy nhất cần điền
        SqliteStudioRepository(StudioPaths()).design_dirs()


def test_design_dirs_does_not_need_db(studio):
    paths = StudioPaths(assets_root=studio.tree.assets_root)  # không có STUDIO_DB_PATH
    assert len(SqliteStudioRepository(paths).design_dirs()) == 2


def test_loss_curve_parses_steps_and_skips_try_logs(studio):
    curve = StudioLossCurves(StudioPaths(data_root=studio.tree.data_root)).loss_curve("smolvla_pallet_l1")
    steps = [s for s, _ in curve.points]
    assert steps == [20, 40, 60, 80, 100, 1000]  # "1K" → 1000; file _try1 bị bỏ
    assert StudioLossCurves(StudioPaths(data_root=studio.tree.data_root)).loss_curve("nope").points == []


def test_loss_curve_caps_points(studio, tmp_path):
    log = studio.tree.data_root / "logs" / "train_big.log"
    log.write_text("".join(f"step:{i} smpl:1 ep:1 epch:1 loss:0.1\n" for i in range(1000)))
    pts = StudioLossCurves(StudioPaths(data_root=studio.tree.data_root)).loss_curve("big").points
    assert len(pts) == 401 and pts[-1][0] == 999


def test_tail_log_collapses_progress_lines(studio):
    logs = StudioJobLogs(StudioPaths(data_root=studio.tree.data_root))
    lines = logs.tail_log(1, 80).lines
    assert lines[-1].startswith("Training: 50%")  # chỉ giữ dòng tiến độ cuối
    assert sum(ln.startswith("Training:") for ln in lines) == 1
    assert logs.tail_log(1, 2).lines == ["[studio] done", lines[-1]]
    assert logs.tail_log(99, 80).lines == []


def test_tail_log_uses_latest_lightning_progress(studio):
    logs = StudioJobLogs(StudioPaths(data_root=studio.tree.data_root))
    path = logs.paths.logs / "studio" / "job_1.log"
    path.write_bytes(
        b"Epoch 0: 5% 1/20 [00:12, 0.08it/s]\r"
        b"Epoch 0: 100% 20/20 [01:00, 0.33it/s, v_num=test]"
    )
    assert logs.tail_log(1).lines == ["Epoch 0: 100% 20/20 [01:00, 0.33it/s, v_num=test]"]


def test_file_readers_without_data_root_name_variable():
    with pytest.raises(StudioUnavailableError, match="STUDIO_HOME"):
        StudioJobLogs(StudioPaths()).tail_log(1, 10)
    with pytest.raises(StudioUnavailableError, match="STUDIO_HOME"):
        StudioLossCurves(StudioPaths()).loss_curve("x")
