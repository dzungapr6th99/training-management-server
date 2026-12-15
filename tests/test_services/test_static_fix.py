"""Luật phân loại cách sửa mục kiểm tra tĩnh không đạt (src/services/static_fix.py), dùng cho quy trình "Sửa cùng AI"."""

from src.services.static_fix import ACTION, fix_kind, fix_plan

# Lý do thật của checkpoint pick_v1 (dataset giác hút gắn cho robot tay kẹp), 13/12
PICK_V1 = ("Lệch franka_fr3_gripper_isaac: state: 8 cột không khớp không gian khớp nào của franka_fr3_gripper_isaac "
           "(joint_full 8-D)")


def test_other_robot_columns_are_a_relink_not_a_retrain():
    assert fix_kind("joint_convention", "fail", PICK_V1) == "relink"
    assert "không huấn luyện lại" in ACTION["relink"]


def test_grasp_or_fps_mismatch_on_the_right_robot_is_a_data_fix():
    assert fix_kind("joint_convention", "fail", "Quy ước grasp ngược dấu so với embodiment") == "fix_data"


def test_unreadable_embodiment_is_a_robot_fix():
    assert fix_kind("joint_convention", "fail", "embodiment.yaml của 'x' không đọc được: thiếu urdf") == "fix_robot"


def test_dims_and_cameras():
    assert fix_kind("dims_match", "fail", "state 18-D khác robot 8-D") == "relink"
    assert fix_kind("cameras_match", "fail", "Robot chưa khai camera") == "fix_robot"


def test_data_and_export_checks():
    for name in ("state_variance", "image_resolution", "dataset_stats", "stats_fingerprint"):
        assert fix_kind(name, "fail", "") == "fix_data"
    assert fix_kind("deploy_build", "fail", "") == "fix_export"


def test_passed_or_skipped_have_no_fix():
    assert fix_kind("state_variance", "pass", "") is None
    assert fix_kind("state_variance", "skip", "") is None


def test_plan_only_failures_grouped_in_order():
    checks = [
        {"name": "state_variance", "label": "Phương sai state", "status": "fail", "reason": "9/18 chiều std ~0"},
        {"name": "robot_assets", "label": "Asset", "status": "warn", "reason": "thiếu USD"},  # cảnh báo: không vào kế hoạch
        {"name": "joint_convention", "label": "Quy ước khớp", "status": "fail", "reason": PICK_V1},
        {"name": "dims_match", "label": "Số chiều", "status": "pass", "reason": ""},
    ]
    plan = fix_plan(checks)
    assert [p["fix_kind"] for p in plan] == ["relink", "fix_data"]
    assert plan[0]["checks"] == ["Quy ước khớp"] and plan[1]["checks"] == ["Phương sai state"]


def test_empty_plan_when_nothing_fails():
    assert fix_plan([{"name": "dims_match", "status": "pass"}]) == []
