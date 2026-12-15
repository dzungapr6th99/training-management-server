"""Quản lý robot / model và gán (US2, tasks T029). Điều kiện lấy từ data-model.md; câu chữ như bản cũ trừ FR-007a.1."""

import sqlite3

import pytest

from src.models.training import StudioConflictError, StudioIncompatibleError, StudioInvalidError
from src.services.studio_indexer import StudioIndex
from src.services.studio_manage import MODEL_PATH_OUTSIDE_ROOT, StudioManage
from src.services.studio_repository import SqliteStudioRepository
from tests.studio_sample import make_db, make_sample_tree, seed_user_rows
from tests.test_services.test_studio_indexer import table, tree_digest

URDF = "urdf_usd/yellowarm_description/robots/yellow_arm.urdf"
USD = "urdf_usd/yellowarm_description/robots/yellow_arm/yellow_arm.usd"
CKPT = "outputs/smolvla_pallet_l1/checkpoints/000200/pretrained_model"


def robot(**over):
    base = {"id": "new_arm", "name": "Tay mới", "design_dir": "yellowarm", "urdf": URDF, "usd": USD, "usd_ros": None}
    return {**base, **over}


@pytest.fixture
def env(tmp_path):
    tree = make_sample_tree(tmp_path / "sample")
    db = make_db(tmp_path / "studio.db")
    seed_user_rows(db)
    paths = tree.paths(db)
    index = StudioIndex(paths)
    index.reindex()
    return tree, db, StudioManage(paths, index), SqliteStudioRepository(paths)


# ------------------------------------------------------------------------------------------------ robot: kiểm đầu vào
@pytest.mark.parametrize(
    ("over", "message"),
    [
        ({"id": "A"}, "id gồm chữ thường, số, _ hoặc - (2–41 ký tự)"),
        ({"id": "x"}, "id gồm chữ thường"),
        ({"id": "_bad"}, "id gồm chữ thường"),
        ({"name": "  "}, "tên robot là bắt buộc"),
        ({"status": "broken"}, "status phải là một trong ('active', 'design', 'component', 'deprecated')"),
        ({"state_dim": 0}, "state_dim phải là số nguyên 1–512 hoặc để trống"),
        ({"action_dim": 513}, "action_dim phải là số nguyên 1–512 hoặc để trống"),
        ({"cameras": ["cam-1"]}, "tên camera chỉ gồm chữ, số, _"),
        ({"design_dir": None}, "design_dir (thư mục trong design/) là bắt buộc để khai báo URDF/USD"),
        ({"design_dir": "../../x"}, "design_dir phải nằm trong design/"),
        ({"design_dir": "khong_co"}, "design/khong_co không tồn tại"),
        ({"urdf": None}, "URDF là bắt buộc"),
        ({"urdf": "nope.urdf"}, "URDF: không tìm thấy file 'nope.urdf' trong design"),
        ({"urdf": USD}, "URDF: phải là file .urdf"),
        ({"usd": URDF}, "USD: phải là file .usd/.usda/.usdc/.usdz"),
        ({"usd": "../../../../outside.usd"}, "USD: đường dẫn phải nằm trong thư mục design của robot"),  # bản cũ sau PR #27
    ],
)
def test_create_robot_validation(env, over, message):
    _, _, manage, _ = env
    with pytest.raises(StudioInvalidError) as exc:
        manage.create_robot(robot(**over))
    assert message in str(exc.value)


def test_create_robot_defaults_and_usd_ros_optional(env):
    _, db, manage, repo = env
    assert manage.create_robot(robot()) == "new_arm"
    r = repo.get_robot("new_arm").robot
    assert (r.status, r.kind, r.source, r.usd_ros) == ("design", "other", "user", None)
    assert r.assets_complete is True
    with pytest.raises(StudioConflictError, match="robot 'new_arm' đã tồn tại"):
        manage.create_robot(robot())
    with pytest.raises(StudioConflictError, match="robot 'yellowarm' đã tồn tại"):
        manage.create_robot(robot(id="yellowarm"))


def test_update_robot_patch_and_rules(env):
    _, _, manage, repo = env
    assert manage.update_robot("nope", {"name": "x"}) is None
    assert manage.update_robot("yellowarm", {"notes": "ghi chú mới"}) == "yellowarm"
    assert repo.get_robot("yellowarm").robot.notes == "ghi chú mới"
    assert repo.get_robot("yellowarm").robot.source == "disk+user"  # robot lấy từ design/ (054bf18)
    with pytest.raises(StudioInvalidError, match="URDF là bắt buộc, không thể để trống"):
        manage.update_robot("yellowarm", {"urdf": ""})
    with pytest.raises(StudioInvalidError, match="status phải là một trong"):
        manage.update_robot("yellowarm", {"status": "x"})


def test_delete_and_restore_robot(env):
    _, db, manage, repo = env
    assert manage.delete_robot("nope") is None
    assert manage.delete_robot("humanoid_yellowarm") == "hidden"  # có sẵn → ẩn, khôi phục được
    assert table(db, "assignment") == []  # gán của robot bị bỏ
    assert "humanoid_yellowarm" not in {r.id for r in repo.list_robots()}
    assert manage.restore_robot("humanoid_yellowarm") == "humanoid_yellowarm"
    assert manage.restore_robot("humanoid_yellowarm") is None  # không còn ở trạng thái đã xoá
    assert manage.delete_robot("my_arm") == "removed"  # tự tạo → bỏ hẳn
    assert manage.restore_robot("my_arm") is None


# ------------------------------------------------------------------------------------------------ gán
def test_assign_rules_and_history(env):
    _, db, manage, _ = env
    with pytest.raises(StudioInvalidError, match="slot phải là 'dataset' hoặc 'model'"):
        manage.assign("yellowarm", "policy", "x", None)
    assert manage.assign("nope", "model", "x", None) is None
    assert manage.assign("openarm", "model", "x", None) is None  # robot bị ẩn
    with pytest.raises(StudioIncompatibleError) as exc:
        manage.assign("yellowarm", "model", "smolvla_pallet_l1/000200", None)
    assert "state 16-D ≠ robot 8-D" in exc.value.problems
    with pytest.raises(StudioIncompatibleError) as exc:
        manage.assign("yellowarm", "dataset", "khong_co", None)
    assert exc.value.problems == ["dataset không tồn tại"]
    n_hist = len(table(db, "assignment_history"))
    assert manage.assign("yellowarm_orca_dual", "dataset", "dual_orca_pick_v1", "thử") is True
    assert ("yellowarm_orca_dual", "dataset", "dual_orca_pick_v1", "thử") in {
        (a["robot_id"], a["slot"], a["ref_id"], a["note"]) for a in table(db, "assignment")
    }
    assert manage.assign("yellowarm_orca_dual", "dataset", None, None) is True  # bỏ gán
    assert "yellowarm_orca_dual" not in {a["robot_id"] for a in table(db, "assignment")}
    assert len(table(db, "assignment_history")) == n_hist + 2


def test_assign_checks_cameras_on_raw_rows(env):
    """Như bản cũ: lúc gán, cameras còn là chuỗi JSON nên lệch camera bị phát hiện."""
    _, db, manage, _ = env
    con = sqlite3.connect(db)
    con.execute("UPDATE robot SET cameras='[\"camera9\"]' WHERE id='humanoid_yellowarm'")
    con.commit()
    con.close()
    with pytest.raises(StudioIncompatibleError) as exc:
        manage.assign("humanoid_yellowarm", "model", "smolvla_pallet_l1/000200", None)
    assert any(p.startswith("camera model") for p in exc.value.problems)


# ------------------------------------------------------------------------------------------------ model
def test_register_model_rules(env):
    tree, db, manage, repo = env
    with pytest.raises(StudioInvalidError, match="tên model là bắt buộc"):
        manage.register_model({"name": " ", "path": CKPT})
    with pytest.raises(StudioInvalidError, match=r"path \(thư mục pretrained_model\) là bắt buộc"):
        manage.register_model({"name": "a", "path": ""})
    with pytest.raises(StudioInvalidError, match="path không phải thư mục model LeRobot"):
        manage.register_model({"name": "a", "path": "outputs"})
    with pytest.raises(StudioInvalidError, match="status phải là một trong"):
        manage.register_model({"name": "a", "path": CKPT, "status": "x"})
    with pytest.raises(StudioInvalidError, match="robot 'nope' không tồn tại"):
        manage.register_model({"name": "a", "path": CKPT, "robot_id": "nope"})
    mid = manage.register_model({"name": "Bản Thử Số 2!", "path": CKPT.replace("/", "\\")})
    assert mid == "custom/b-n-th-s-2"  # _slug của bản cũ bỏ ký tự ngoài a-z0-9
    with pytest.raises(StudioConflictError, match="model 'custom/b-n-th-s-2' đã tồn tại; đổi tên khác"):
        manage.register_model({"name": "bản thử số 2", "path": CKPT})
    m = repo.get_model(mid).model
    assert m.path == CKPT and m.status == "custom" and m.state_dim == 16


def test_register_model_outside_data_root_fr_007a_1(env, tmp_path):
    """FR-007a.1: path ngoài STUDIO_DATA_ROOT → 400, câu mới nói thư mục gốc dữ liệu đã cấu hình."""
    _, _, manage, _ = env
    with pytest.raises(StudioInvalidError) as exc:
        manage.register_model({"name": "ngoài", "path": "../../../somewhere/pretrained_model"})
    assert str(exc.value) == MODEL_PATH_OUTSIDE_ROOT
    assert "thư mục gốc dữ liệu đã cấu hình" in str(exc.value)
    assert "training-management-server" not in str(exc.value)


def test_update_delete_restore_model(env):
    _, db, manage, repo = env
    assert manage.update_model("nope", {"name": "x"}) is None
    with pytest.raises(StudioInvalidError, match="tên model không được để trống"):
        manage.update_model("smolvla_pallet_l1/000200", {"name": ""})
    assert manage.update_model("smolvla_pallet_l1/000200", {"notes": "tốt", "path": "bị bỏ qua"})
    m = repo.get_model("smolvla_pallet_l1/000200").model
    assert m.notes == "tốt" and m.path == CKPT  # path không sửa được
    assert manage.delete_model("smolvla_pallet_l1/000200") == "hidden"
    assert not [a for a in table(db, "assignment") if a["ref_id"] == "smolvla_pallet_l1/000200"]
    assert manage.restore_model("smolvla_pallet_l1/000200") == "smolvla_pallet_l1/000200"
    assert manage.restore_model("smolvla_pallet_l1/000200") is None
    assert manage.delete_model("custom/ban-dang-ky") == "removed"
    assert manage.delete_model("nope") is None


def test_management_never_touches_files(env):
    tree, _, manage, _ = env
    before = tree_digest(tree.data_root, tree.assets_root)
    manage.create_robot(robot())
    manage.update_robot("new_arm", {"notes": "x"})
    manage.delete_robot("new_arm")
    mid = manage.register_model({"name": "tạm", "path": CKPT})
    manage.delete_model(mid)
    manage.delete_model("smolvla_pallet_l1/000100")
    manage.delete_robot("yellowarm")
    assert tree_digest(tree.data_root, tree.assets_root) == before


def test_edits_survive_reindex(env):
    _, db, manage, repo = env
    manage.update_model("smolvla_pallet_l1/000200", {"name": "bản chốt"})
    manage.create_robot(robot())
    StudioIndex(manage.paths).reindex()
    assert repo.get_model("smolvla_pallet_l1/000200").model.name == "bản chốt"
    assert repo.get_robot("new_arm") is not None
