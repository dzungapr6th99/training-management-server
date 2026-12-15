"""Danh sách robot / task cố định của Training app (ADR-012, spec 001).

Chép nguyên dữ liệu từ `apps/Training-Management-Server/backend/app/registry.py` (bản cũ giữ nguyên để đối chiếu).
Không thêm / bớt robot, task trong lần chuyển (spec FR-007); sau đó thêm Franka FR3 + shelf picking (30/11). Đường dẫn
URDF / USD tương đối `design/<design_dir>/`.

Docstring gốc: Static knowledge the indexer cannot infer from files: which robots/tasks exist and how datasets map onto them.
Everything numeric about data (episodes, frames, success rates) is read from disk, never written here.
"""

# id -> metadata. Paths are relative to design/<design_dir>/. state/action dims are what the pipeline's datasets use.
ROBOTS = {
    "humanoid_yellowarm": dict(
        name="Humanoid 2×YellowArm + gripper", kind="humanoid", status="active",
        description="Nửa thân trên: 2 cánh tay YellowArm (7 khớp) + gripper mỗi tay, camera đầu cố định + 2 camera cổ tay. "
                    "Robot của tác vụ pallet (G2–G5).",
        state_dim=16, action_dim=16, cameras=["camera1", "camera2", "camera3"], design_dir="yellowarm",
        urdf="urdf_usd/yellowarm_description/robots/yellow_arm.urdf",
        usd="urdf_usd/yellowarm_description/robots/yellow_arm/yellow_arm.usd",
        notes="State/action 16 = tay trái (joint1..7 + gripper) rồi tay phải. Thông số thân: scripts/data/humanoid.json. "
              "Chưa có thư mục design riêng (sẽ có ở Phase 3); URDF/USD hiển thị là của một cánh tay YellowArm."),
    "yellowarm": dict(
        name="YellowArm (một tay + gripper)", kind="arm", status="active",
        description="Cánh tay YellowArm 7 khớp + gripper, tác vụ cube-in-box/stack cũ (G0–G1).",
        state_dim=8, action_dim=8, cameras=["camera1", "camera2", "camera3"], design_dir="yellowarm",
        urdf="urdf_usd/yellowarm_description/robots/yellow_arm.urdf",
        usd="urdf_usd/yellowarm_description/robots/yellow_arm/yellow_arm.usd", notes="Gripper mở tối đa ~75 mm."),
    "yellowarm_orca_dual": dict(
        name="Hai YellowArm + hai ORCA Hand", kind="humanoid", status="active",
        description="Hai cánh tay YellowArm gắn hai bàn tay ORCA (16 khớp tay mỗi bên), tác vụ dual_orca_pick.",
        state_dim=18, action_dim=18, cameras=["camera1", "camera2", "camera3"], design_dir="yellowarm_orca_dual",
        urdf="YellowArm_Two_ORCA.urdf", usd="usd/YellowArm_Two_ORCA_sim.usda", usd_ros="usd/YellowArm_Two_ORCA_ros.usda",
        notes="Dataset dùng state/action 18 chiều (arm + synergy bàn tay). Embodiment: design/yellowarm_orca_dual/embodiment.yaml."),
    "yellowarm_orca_dual_u8_pantilt": dict(
        name="YellowArm ORCA U8 Pan/Tilt", kind="humanoid", status="active",
        state_dim=46, action_dim=46, cameras=["camera1"], design_dir="yellowarm_orca_dual_u8_pantilt",
        urdf="YellowArm_Two_ORCA_U8_PanTilt.urdf", usd="usd/YellowArm_Two_ORCA_U8_PanTilt_sim.usda",
        sensors={
            "head_rgb": {"kind": "rgb_camera", "mount": "head", "device": "Orbbec Astra"},
            "head_depth": {"kind": "depth_camera", "mount": "head", "device": "Orbbec Astra", "units": "m"},
        }),
    "yellowarm_orca_left": dict(
        name="YellowArm + ORCA (tay trái)", kind="arm_hand", status="design",
        description="Một YellowArm + ORCA Hand trái, 24 khớp. Mới có URDF, chưa import/Play trong Isaac.",
        state_dim=None, action_dim=None, cameras=[], design_dir="yellowarm_orca_left",
        urdf="urdf_usd/yellowarm_orca_left.urdf", usd=None, notes=None),
    "yellowarm_orca_right": dict(
        name="YellowArm + ORCA (tay phải)", kind="arm_hand", status="design",
        description="Một YellowArm + ORCA Hand phải, 24 khớp. Mới có URDF, chưa import/Play trong Isaac.",
        state_dim=None, action_dim=None, cameras=[], design_dir="yellowarm_orca_right",
        urdf="urdf_usd/yellowarm_orca_right.urdf", usd=None, notes=None),
    "openarm": dict(
        name="OpenArm bimanual", kind="humanoid", status="deprecated",
        description="Hai tay OpenArm, tác vụ cube-in-box đầu tiên. Đã bỏ.",
        state_dim=9, action_dim=8, cameras=["base", "wrist_left", "wrist_right"], design_dir="openarm",
        urdf=None, usd=None, notes="Thư mục design/openarm đang rỗng."),
    "wheeled_humanoid": dict(
        name="Humanoid trên đế bánh xe", kind="concept", status="design",
        description="Thiết kế khái niệm: thân humanoid trên đế có bánh. Chưa có dataset hay model.",
        state_dim=None, action_dim=None, cameras=[], design_dir="wheeled_humanoid",
        urdf="wheeled_humanoid.urdf", usd=None, notes=None),
    "franka_fr3": dict(
        name="Franka FR3 + tay kẹp", kind="arm", status="active",
        description="Cánh tay Franka FR3 7 khớp + tay kẹp hai ngón (Franka Hand), đứng trước kệ; tác vụ shelf picking. "
                    "Camera phía trước + camera cổ tay.",
        state_dim=8, action_dim=8, cameras=["front", "wrist"], design_dir="franka_fr3",
        urdf="franka_fr3.urdf", usd=None,
        notes="URDF là mô tả Panda (franka_ros, Apache 2.0): động học trùng FR3, giới hạn khớp khác. USD lấy từ máy chủ asset "
              "của Isaac (FrankaFR3/fr3.usd), không chép vào repo. State/action 8 = 7 khớp + độ mở ngón (m)."),
    "so101": dict(
        name="SO-101 (LeRobot) + tay kẹp", kind="arm", status="active",
        description="Cánh tay SO-101 giá rẻ của LeRobot, 5 khớp + tay kẹp; robot của nhóm người dùng mục tiêu (lab / startup "
                    "fine-tune VLA trên một cánh tay).",
        state_dim=6, action_dim=6, cameras=["up", "side"], design_dir="so101",
        urdf="so101_new_calib.urdf", usd=None,
        notes="State/action 6 = 5 khớp + tay kẹp; camera theo dataset công khai svla_so101_pickplace."),
    "orcahand": dict(
        name="ORCA Hand (bộ phận)", kind="component", status="component",
        description="Bàn tay ORCA v1/v2 (CAD + URDF). Dùng để ghép với YellowArm.",
        state_dim=None, action_dim=None, cameras=[], design_dir="orcahand",
        urdf="urdf_usd/orcahand_description/v1/models/urdf/orcahand_right.urdf", usd=None, notes=None),
}

# dataset robot_type (from meta/info.json) -> robot id
ROBOT_TYPE_TO_ROBOT = {
    "humanoid_yellowarm_isaac": "humanoid_yellowarm",
    "yellowarm_isaac": "yellowarm",
    "yellowarm_two_orca_isaac": "yellowarm_orca_dual",
    "openarm_bimanual_isaac": "openarm",
    "franka_fr3_gripper_isaac": "franka_fr3",
    "franka_fr3_suction_isaac": "franka_fr3",
}

TASKS = {
    "humanoid_pallet": dict(
        name="Gắp linh kiện đặt vào pallet", robot_id="humanoid_yellowarm", status="active",
        description="Gắp một linh kiện khác hình dạng/màu sắc và đặt vào một ô trống của pallet 2×3. L1: lệnh theo hình+màu, "
                    "L2: có thêm vật nhiễu/ô đã có vật.",
        levels=[1, 2], splits=["train", "heldout_color", "heldout_shape", "wide"],
        seeds={"train/dataset": "job seeds 0–70000", "validation": "200000+", "test": "100000–100049"},
        sim_script="scripts/humanoid_pallet_sim.py"),
    "dual_orca_pick": dict(
        name="Gắp vật bằng hai tay ORCA", robot_id="yellowarm_orca_dual", status="active",
        description="Tác vụ gắp vật với robot hai tay YellowArm + ORCA (action 18 chiều).",
        levels=[], splits=[], seeds={"train/dataset": "0–39999", "validation": "50000–99999", "test": "100000+"},
        sim_script="scripts/dual_orca_pick_sim.py"),
    "dual_orca_shop": dict(
        name="Bán hàng: đưa đúng món theo lời khách", robot_id="yellowarm_orca_dual", status="active",
        description="Quầy có 4 món (cola, soda, snack, gấu), khay ở giữa; khách yêu cầu bằng lời, robot gắp đúng món bằng "
                    "tay bên có món, đặt vào khay, không bóp quá giới hạn lực của món (kế hoạch 4j).",
        levels=[], splits=[], seeds={"train/dataset": "0–39999", "validation": "50000–99999", "test": "100000+"},
        sim_script="scripts/dual_orca_shop_sim.py"),
    "shop2": dict(
        name="Bán hàng shop2: lấy đúng món trên quầy theo lời khách", robot_id="yellowarm_orca_dual_u8_pantilt",
        status="active",
        description="Quầy nửa vòng 7 món (coca, pepsi, lime soda, snack, sữa, nước, cà phê, yakult), robot hai tay U8 có "
                    "đầu pan/tilt nhìn bằng camera RGB-D; khách gọi món bằng lời, robot tìm, với tới và gắp đúng món. "
                    "Đánh giá bằng bộ case FR2 (eval/) và benchmark (benchmarks/shop2/).",
        levels=[], splits=[], seeds={"train/dataset": "0–39999", "FR2 test": "100000+", "benchmark dev": "200000+",
                                     "benchmark test": "300000+"},
        sim_script="scripts/shop2_sim.py"),
    "franka_shelf_pick": dict(
        name="Lấy hàng từ kệ (bản cũ — đã gộp sang shelfpicking_local_data)", robot_id="franka_fr3", status="deprecated",
        description="Đã gộp sang tác vụ shelfpicking_local_data. Giữ lại để tương thích dữ liệu/đánh giá cũ.",
        levels=[], splits=[], seeds={"train/dataset": "0–39999", "validation": "50000–99999", "test": "100000+"},
        sim_script="scripts/shelf_pick_sim.py"),
    "shelfpicking_local_data": dict(
        name="Lấy hàng từ kệ và bàn giao cho bộ điều khiển", robot_id="franka_fr3", status="active",
        description="Như shelf picking, cộng 8 lớp lỗi FC01–FC08 đo trong sim mỗi trial, screening → chạy thêm gộp theo số "
                    "đếm, tách ID / OOD (spec 008, ADR-018). Dữ liệu môi trường chỉ để chấm, model không thấy.",
        levels=[], splits=[], seeds={"train/dataset": "0–39999", "validation": "50000–89999", "bench dev": "1000000+",
                                     "bench test": "2000000+"},
        sim_script="scripts/shelf_local_sim.py"),
    "cube_in_box": dict(
        name="Cube-in-box (một tay)", robot_id="yellowarm", status="deprecated",
        description="Gắp khối vào hộp, tác vụ G0–G1. Đã thay bằng pallet.", levels=[], splits=[], seeds={},
        sim_script="scripts/yellowarm_sim.py"),
    "stack3": dict(
        name="Xếp chồng 3 khối", robot_id="yellowarm", status="deprecated",
        description="Tác vụ xếp chồng. Đã bỏ, không eval.", levels=[], splits=[], seeds={},
        sim_script="scripts/legacy/yellowarm_stack_sim.py"),
    "openarm_cube_in_box": dict(
        name="Cube-in-box (OpenArm)", robot_id="openarm", status="deprecated",
        description="Tác vụ đầu tiên trên OpenArm bimanual. Đã bỏ.", levels=[], splits=[], seeds={},
        sim_script="scripts/legacy/openarm_smolvla_sim.py"),
}

TASK_CAPABILITIES: dict[str, dict[str, object]] = {
    "shelfpicking_local_data": dict(
        eval_kind="local_fc", supports_noise_set=True, supports_early_stop_e01=True,
        supports_dr_filter=True, supports_jetson=False,
    ),
    "franka_shelf_pick": dict(
        eval_kind="noise_set", supports_noise_set=True, supports_early_stop_e01=True,
        supports_dr_filter=True, supports_jetson=False,
    ),
    "dual_orca_pick": dict(
        eval_kind="flow_check", supports_noise_set=False, supports_early_stop_e01=False,
        supports_dr_filter=False, supports_jetson=True,
    ),
    "dual_orca_shop": dict(
        eval_kind="flow_check", supports_noise_set=False, supports_early_stop_e01=False,
        supports_dr_filter=False, supports_jetson=True,
    ),
    "shop2": dict(
        eval_kind="flow_check", supports_noise_set=False, supports_early_stop_e01=False,
        supports_dr_filter=False, supports_jetson=True,
    ),
    "humanoid_pallet": dict(
        eval_kind="flow_check", supports_noise_set=False, supports_early_stop_e01=False,
        supports_dr_filter=False, supports_jetson=False,
    ),
}

# sim script basename -> task id (for eval results)
SIM_TO_TASK = {
    "humanoid_pallet_sim.py": "humanoid_pallet",
    "dual_orca_pick_sim.py": "dual_orca_pick",
    "dual_orca_shop_sim.py": "dual_orca_shop",
    "shop2_sim.py": "shop2",
    "shelf_pick_sim.py": "franka_shelf_pick",
    "shelf_local_sim.py": "shelfpicking_local_data",
    "yellowarm_sim.py": "cube_in_box",
    "yellowarm_stack_sim.py": "stack3",
    "openarm_smolvla_sim.py": "openarm_cube_in_box",
    "openarm_bimanual_sim.py": "openarm_cube_in_box",
}


def task_for_dataset(name: str) -> str | None:
    if name.startswith("yellowarm_pallet"):
        return "humanoid_pallet"
    if name.startswith("dual_orca_pick_shop"):
        return "dual_orca_shop"
    if name.startswith("dual_orca_pick"):
        return "dual_orca_pick"
    if name.startswith("shelf_local") or name.startswith("franka_shelf"):
        return "shelfpicking_local_data"
    if name.startswith("yellowarm_cube_in_box"):
        return "cube_in_box"
    if name.startswith("yellowarm_stack3"):
        return "stack3"
    if name.startswith("openarm_cube_in_box"):
        return "openarm_cube_in_box"
    return None
