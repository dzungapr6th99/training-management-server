"""Kiểm tra `joint_convention` của cổng 1 (ADR-014): dataset so với `embodiment.yaml` của robot.

Dùng `embodiment.yaml` thật của `yellowarm_orca_dual` (bản chép từ HF ở `tests/fixtures/robot-resource/`, `version: 3`) và dataset dựng
theo `dual_orca_pick_v1_all` (18-D, 25 fps, 200 episode sinh ngày 18/11): min / max action dưới đây đo từ meta/stats.json
của bộ đó. Các ca "cài lỗi" là đúng lỗi FR4 muốn bắt (APTO: đảo cột; dấu gripper; tần số; vượt giới hạn).
"""

import json
from pathlib import Path

import pytest

from src.models.review import ModelMeta, RobotMeta
from src.models.training import DatasetDetail
from src.services.embodiment_check import check_joint_convention, load_embodiment
from src.services.gate1_service import MetadataGate1Checker

ROOT = Path(__file__).resolve().parents[2]
DESIGN = ROOT / "tests" / "fixtures" / "robot-resource"  # bản chép từ HF robot-assets: robot-resource/ không còn trong git
DUAL = DESIGN / "yellowarm_orca_dual" / "embodiment.yaml"

NAMES = json.loads(DUAL.read_text(encoding="utf-8"))["synergy_spaces"]["arm_synergy_v1"]["names"]
# dual_orca_pick_v1_all: tay trái đứng yên ở 0, tay phải gắp (J1 0.478..1.556 rad, grasp 0.01..1.0)
V1_MIN = [0.0] * 9 + [0.478, -0.59, -1.61, -2.31, -0.74, 1.24, -1.59, 0.70, 0.01]
V1_MAX = [0.0] * 9 + [1.556, 0.92, -0.12, -1.48, 0.62, 1.55, 0.09, 0.88, 1.0]


def dataset(names=NAMES, lo=V1_MIN, hi=V1_MAX, fps=25.0, stats=True) -> DatasetDetail:
    return DatasetDetail(
        id="dual_orca_pick_v1_all",
        fps=fps,
        feature_names={"state": list(names), "action": [f"{n}_target" for n in names]},
        stats={"action": {"min": list(lo), "max": list(hi)}} if stats else {},
    )


@pytest.fixture(scope="module")
def dual():
    return load_embodiment(DUAL)


def test_real_embodiment_loads_sim_overrides(dual):
    assert dual.id == "yellowarm_two_orca_v1" and dual.control_hz == 25
    assert len(dual.spaces["arm_synergy_v1"]) == 18 and len(dual.spaces["joint_full"]) == 48
    assert dual.sim_limits["right_yellowarm_joint1"] == (-1.0, 4.0)  # sim_overrides (Dũng duyệt 2026-11-04)
    lo, hi = dual.urdf_limits["right_yellowarm_joint1"]
    assert lo < -6 and hi < 0  # URDF gốc: chỉ cho mặt trước -Y


def test_v1_dataset_warns_only_valid_through_sim_overrides(dual):
    """Bộ v1 thật: đúng thứ tự, grasp, tần số, trong giới hạn sim; nhưng J1 ngoài giới hạn URDF → warn, không chặn."""
    c = check_joint_convention(dual, dataset())
    assert c.status == "warn", c.reason
    assert "arm_synergy_v1" in c.reason and "URDF" in c.reason and "right_yellowarm_joint1" in c.reason
    assert "source_angle_offsets_rad" in c.reason and c.next_step


def test_warning_is_split_into_one_line_per_finding(dual):
    """Màn kiểm checkpoint: một dòng tóm tắt, mỗi khớp lệch một dòng, phần đã khớp tách riêng."""
    c = check_joint_convention(dual, dataset())
    assert c.summary and "URDF" in c.summary and len(c.summary) < 90
    joints = [d for d in c.details if "URDF gốc" in d]
    assert joints and all(d.count("yellowarm_joint") == 1 for d in joints)  # một khớp mỗi dòng
    assert any("source_angle_offsets_rad" in d for d in c.details)
    assert any("arm_synergy_v1" in m for m in c.matched) and any("Hz" in m for m in c.matched)
    assert not any("URDF" in m for m in c.matched)


def test_swapped_columns_fail(dual):
    names = list(NAMES)
    names[9], names[10] = names[10], names[9]  # đảo J1 / J2 tay phải
    c = check_joint_convention(dual, dataset(names=names))
    assert c.status == "fail" and "đảo thứ tự" in c.reason and "cột 9" in c.reason


def test_grasp_sign_convention_fail(dual):
    lo, hi = list(V1_MIN), list(V1_MAX)
    lo[17], hi[17] = -1.0, 0.0  # gripper quy ước -1 nắm / 0 mở thay cho 0 mở / 1 nắm
    c = check_joint_convention(dual, dataset(lo=lo, hi=hi))
    assert c.status == "fail" and "right_grasp" in c.reason and "[0, 1]" in c.reason


def test_fps_mismatch_fail(dual):
    c = check_joint_convention(dual, dataset(fps=30.0))
    assert c.status == "fail" and "30 fps" in c.reason and "25 Hz" in c.reason


def test_beyond_sim_limits_fail(dual):
    hi = list(V1_MAX)
    hi[9] = 4.5  # J1 phải vượt 4.0 rad của sim_overrides
    c = check_joint_convention(dual, dataset(hi=hi))
    assert c.status == "fail" and "giới hạn sim" in c.reason and "4.500" in c.reason


def test_other_robot_dataset_fail(dual):
    so101 = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    c = check_joint_convention(dual, dataset(names=so101, lo=[0] * 6, hi=[0] * 6))
    assert c.status == "fail" and "6 cột không khớp" in c.reason


def test_missing_action_stats_warns(dual):
    c = check_joint_convention(dual, dataset(stats=False))
    assert c.status == "warn" and "meta/stats.json" in c.reason


def test_within_urdf_and_no_offsets_passes(tmp_path):
    (tmp_path / "arm.urdf").write_text(
        '<robot name="a"><joint name="j1" type="revolute"><limit lower="-1" upper="1"/></joint></robot>', encoding="utf-8"
    )
    spec = {"id": "arm_v1", "urdf": "arm.urdf", "control_hz": 30, "joint_groups": {"arm": ["j1"]},
            "synergy_spaces": {"s": {"names": ["j1", "grasp"]}}}
    (tmp_path / "embodiment.yaml").write_text(json.dumps(spec), encoding="utf-8")
    c = check_joint_convention(
        load_embodiment(tmp_path / "embodiment.yaml"),
        dataset(names=["j1", "grasp"], lo=[-0.5, 0.0], hi=[0.5, 1.0], fps=30.0),
    )
    assert c.status == "pass" and c.next_step is None and "'s' của arm_v1" in c.reason


# ---------------------------------------------------------------- nối vào cổng 1


class FakeReader:
    def __init__(self, design_dir):
        self.robot = RobotMeta(id="yellowarm_orca_dual", state_dim=18, action_dim=18, cameras=["camera1"],
                               urdf="x.urdf", usd="x.usd", design_dir=design_dir)

    def list_models(self):
        return [self.get_model("m")]

    def get_model(self, model_id):
        return ModelMeta(id=model_id, dataset_id="dual_orca_pick_v1_all", robot_id=self.robot.id,
                         state_dim=18, action_dim=18, cameras=["camera1"])

    def get_robot(self, robot_id):
        return self.robot

    def get_dataset(self, dataset_id):
        return dataset()


def _joint(result):
    return next(c for c in result.checks if c.name == "joint_convention")


def test_gate1_runs_joint_convention_from_design_dir():
    result = MetadataGate1Checker(FakeReader("yellowarm_orca_dual"), design_root=DESIGN).check("m")
    assert _joint(result).status == "warn" and result.passed  # warn không chặn, Reviewer thấy lý do


def test_gate1_skips_without_assets_root_or_yaml(tmp_path):
    assert _joint(MetadataGate1Checker(FakeReader("yellowarm_orca_dual")).check("m")).status == "skip"
    (tmp_path / "no_yaml").mkdir()
    skipped = _joint(MetadataGate1Checker(FakeReader("no_yaml"), design_root=tmp_path).check("m"))
    assert skipped.status == "skip" and "embodiment.yaml" in skipped.reason and skipped.next_step


def test_gate1_fails_on_broken_embodiment(tmp_path):
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "embodiment.yaml").write_text("{not json", encoding="utf-8")
    result = MetadataGate1Checker(FakeReader("broken"), design_root=tmp_path).check("m")
    assert _joint(result).status == "fail" and not result.passed


def test_gate1_refuses_design_dir_outside_design_root(tmp_path):
    (tmp_path / "design").mkdir()
    skipped = _joint(MetadataGate1Checker(FakeReader("../../etc"), design_root=tmp_path / "design").check("m"))
    assert skipped.status == "skip" and "ngoài design/" in skipped.reason


# ---------------------------------------------------------------- spec 004 (B01–B04, X10, X11, X02)
from src.services.embodiment_check import EmbodimentError, gripper_convention  # noqa: E402


@pytest.mark.parametrize(
    ("mutate", "needle"),
    [
        (lambda lo, hi: lo.__setitem__(17, "not-a-number"), "không phải số"),  # B01
        (lambda lo, hi: lo.__setitem__(17, float("nan")), "không hữu hạn"),  # X11
        (lambda lo, hi: (lo.__setitem__(17, 0.8), hi.__setitem__(17, 0.2)), "min > max"),  # X10
        (lambda lo, hi: lo.pop(), "17 / 18 phần tử"),
    ],
)
def test_malformed_action_range_fails_with_reason(dual, mutate, needle):
    lo, hi = list(V1_MIN), list(V1_MAX)
    mutate(lo, hi)
    c = check_joint_convention(dual, dataset(lo=lo, hi=hi))
    assert c.status == "fail" and "sai định dạng" in c.reason and needle in c.reason, c.reason


def test_scalar_min_fails_not_crash(dual):  # B02
    d = dataset()
    d.stats["action"]["min"] = 0.5
    c = check_joint_convention(dual, d)
    assert c.status == "fail" and "cần danh sách số" in c.reason


def test_valid_range_still_warns_like_dev(dual):  # đối chứng: bộ v1 thật giữ warn (chỉ hợp lệ nhờ sim_overrides)
    assert check_joint_convention(dual, dataset()).status == "warn"


def _embodiment(tmp_path, control_hz=30, lower="-1"):
    (tmp_path / "arm.urdf").write_text(
        f'<robot name="a"><joint name="j1" type="revolute"><limit lower="{lower}" upper="1"/></joint></robot>',
        encoding="utf-8",
    )
    spec = {"id": "arm_v1", "urdf": "arm.urdf", "control_hz": control_hz, "joint_groups": {"arm": ["j1"]},
            "synergy_spaces": {"s": {"names": ["j1", "left_grasp"]}}}
    (tmp_path / "embodiment.yaml").write_text(json.dumps(spec), encoding="utf-8")
    return tmp_path / "embodiment.yaml"


@pytest.mark.parametrize(
    ("kwargs", "needle"),
    [
        ({"control_hz": "not-a-number"}, "control_hz"),  # B03
        ({"control_hz": 0}, "phải > 0"),
        ({"lower": "not-a-number"}, "URDF j1 lower"),  # B04
        ({"lower": "nan"}, "không hữu hạn"),
    ],
)
def test_bad_numbers_in_embodiment_raise_embodiment_error(tmp_path, kwargs, needle):
    with pytest.raises(EmbodimentError, match=needle):
        load_embodiment(_embodiment(tmp_path, **kwargs))


def test_urdf_infinite_limit_is_allowed(tmp_path):
    emb = load_embodiment(_embodiment(tmp_path, lower="-inf"))
    assert emb.urdf_limits["j1"][0] == float("-inf")


def test_gripper_conventions_follow_original_sims():
    assert gripper_convention("right_grasp") == "mức nắm: 0 mở, 1 nắm"  # ORCA, dual_orca_pick_sim.py
    assert gripper_convention("left_gripper") == "độ mở: 0 đóng, 1 mở"  # YellowArm, humanoid_pallet_sim.py
    assert gripper_convention("right_yellowarm_joint1") is None


def test_pass_reason_states_convention_is_inferred_from_column_names(tmp_path):
    emb = load_embodiment(_embodiment(tmp_path))
    c = check_joint_convention(emb, dataset(names=["j1", "left_grasp"], lo=[-0.5, 0.0], hi=[0.5, 1.0], fps=30.0))
    assert c.status == "pass" and "0 mở, 1 nắm" in c.reason and "chưa có metadata" in c.reason


def test_gripper_opening_column_checked_in_unit_range(tmp_path):
    spec_path = _embodiment(tmp_path)
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    spec["synergy_spaces"]["s"]["names"] = ["j1", "left_gripper"]
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    emb = load_embodiment(spec_path)
    ok = check_joint_convention(emb, dataset(names=["j1", "left_gripper"], lo=[-0.5, 0.0], hi=[0.5, 1.0], fps=30.0))
    assert ok.status == "pass" and "0 đóng, 1 mở" in ok.reason
    bad = check_joint_convention(emb, dataset(names=["j1", "left_gripper"], lo=[-0.5, 0.0], hi=[0.5, 75.0], fps=30.0))
    assert bad.status == "fail" and "gripper ngoài [0, 1]" in bad.reason


# ---------------------------------------------------------------- mã món (ACT dùng chung của shop)
ITEM = ["item_chips", "item_cola", "item_soda", "item_teddy"]


def _coded_dataset(state_names):
    d = dataset()
    return d.model_copy(update={"feature_names": {"state": state_names, "action": d.feature_names["action"]}})


def test_item_code_is_not_a_joint(dual):
    """combine_datasets.py --item-code: 4 số one-hot nối sau state 18-D; kiểm thứ tự khớp trên 18 cột còn lại."""
    c = check_joint_convention(dual, _coded_dataset(NAMES + ITEM))
    assert c.status == "warn" and "mã món" in c.reason  # warn như bộ v1 (J1 ngoài URDF), không fail vì 4 cột thêm
    bad = check_joint_convention(dual, _coded_dataset(NAMES + ["item_cola", "item_chips", "item_soda", "item_teddy"]))
    assert bad.status == "fail"  # sai thứ tự mã món: không nhận là mã món


class CodedReader(FakeReader):
    def __init__(self, state_dim, names):
        super().__init__("yellowarm_orca_dual")
        self.state_dim, self.names = state_dim, names

    def get_model(self, model_id):
        return super().get_model(model_id).model_copy(update={"state_dim": self.state_dim})

    def get_dataset(self, dataset_id):
        return _coded_dataset(self.names)


def _dims(result):
    return next(c for c in result.checks if c.name == "dims_match")


def test_gate1_accepts_item_code_only_with_its_names():
    ok = MetadataGate1Checker(CodedReader(22, NAMES + ITEM), design_root=DESIGN).check("m")
    assert _dims(ok).status == "pass" and "mã món" in _dims(ok).reason
    no_names = MetadataGate1Checker(CodedReader(22, NAMES + ["a", "b", "c", "d"]), design_root=DESIGN).check("m")
    assert _dims(no_names).status == "fail"
    wrong_size = MetadataGate1Checker(CodedReader(23, NAMES + ITEM), design_root=DESIGN).check("m")
    assert _dims(wrong_size).status == "fail"
