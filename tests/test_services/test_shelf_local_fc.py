"""Lớp lỗi FC01–FC08 của tác vụ shelfpicking_local_data (spec 008): luật trên telemetry dựng tay, không cần Isaac."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "apps" / "Training-Management-Server" / "scripts"))
import shelf_local_fc as fc  # noqa: E402

UP = (1.0, 0.0, 0.0, 0.0)  # đứng thẳng (wxyz)
TOTE = ((0.0, 0.40, 0.0), (0.30, 0.70, 0.30))
BIN = ((0.62, -0.15, 0.75), (0.95, 0.15, 1.05))


def tel(**kw):
    """Một trial thành công: gắp target "red" trong ô, mang ra, thả vào thùng; "blue" đứng yên bên cạnh."""
    base = dict(
        target="red", stage="placed",
        t=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
        grip_cmd=[0.08, 0.0, 0.0, 0.0, 0.08, 0.08],
        grip_width=[0.08, 0.06, 0.06, 0.06, 0.08, 0.08],
        held=[None, "red", "red", "red", None, None],
        tip_in_shelf=[True, True, False, False, False, False],
        target_pos=[(0.70, 0.0, 0.80), (0.70, 0.0, 0.83), (0.50, 0.0, 0.90), (0.15, 0.55, 0.40), (0.15, 0.55, 0.05),
                    (0.15, 0.55, 0.05)],
        poses0={"red": ((0.70, 0.0, 0.80), UP), "blue": ((0.70, 0.10, 0.80), UP)},
        poses1={"red": ((0.15, 0.55, 0.05), UP), "blue": ((0.70, 0.10, 0.80), UP)},
        shelf_front_x=0.62, tote=TOTE, bin_box=BIN, contacts=[], timed_out=False, elapsed_s=12.0, limit_s=60.0,
        settle_drift_cm=0.1,
    )
    base.update(kw)
    return fc.TrialTelemetry(**base)


def test_clean_trial_is_success_with_every_class_false():
    r = fc.classify(tel())
    assert r["success"] is True
    assert r["fc"] == {k: False for k in fc.FC_KEYS}
    assert r["thresholds"]["shelf_force_n"] == 20.0 and r["fc_version"] == fc.FC_VERSION


def test_fc01_wrong_item_held_outside_or_in_tote():
    r = fc.classify(tel(held=[None, "blue", "blue", "blue", None, None],
                        poses1={"red": ((0.70, 0.0, 0.80), UP), "blue": ((0.15, 0.55, 0.05), UP)}, stage="placed"))
    assert r["fc"]["FC01"] is True and r["fc_detail"]["FC01"]["in_tote"] == ["blue"]
    assert r["success"] is False


def test_fc02_missed_grasp_and_fc08_together():
    r = fc.classify(tel(held=[None] * 6, tip_in_shelf=[True] * 6, target_pos=[(0.70, 0.0, 0.80)] * 6,
                        poses1={"red": ((0.70, 0.0, 0.80), UP), "blue": ((0.70, 0.10, 0.80), UP)},
                        stage="handoff", timed_out=True))
    assert r["fc"]["FC02"] is True and r["fc"]["FC08"] is True  # không loại trừ nhau
    assert r["fc"]["FC03"] is False and r["success"] is False


def test_fc02_false_when_target_lifted():
    assert fc.classify(tel())["fc"]["FC02"] is False


def test_fc03_held_in_bin_but_never_extracted():
    r = fc.classify(tel(held=[None, "red", "red", None, None, None], tip_in_shelf=[True] * 6,
                        target_pos=[(0.70, 0.0, 0.80), (0.70, 0.0, 0.83), (0.66, 0.0, 0.83)] + [(0.66, 0.0, 0.80)] * 3,
                        poses1={"red": ((0.66, 0.0, 0.80), UP), "blue": ((0.70, 0.10, 0.80), UP)}, stage="handoff"))
    assert r["fc"]["FC03"] is True and r["fc"]["FC05"] is False


def test_fc04_contact_above_threshold():
    r = fc.classify(tel(contacts=[{"link": "fr3_hand", "shelf_part": "board_2", "max_force_n": 35.0, "first_t": 0.2,
                                   "steps": 4}]))
    assert r["fc"]["FC04"] is True and r["fc_detail"]["FC04"]["max_force_n"] == 35.0 and r["success"] is False
    assert fc.classify(tel(contacts=[{"link": "fr3_hand", "shelf_part": "lip", "max_force_n": 5.0}]))["fc"]["FC04"] is False


def test_fc05_dropped_on_the_way():
    r = fc.classify(tel(held=[None, "red", "red", None, None, None],
                        target_pos=[(0.70, 0.0, 0.80), (0.70, 0.0, 0.83), (0.50, 0.0, 0.90), (0.40, 0.2, 0.0),
                                    (0.40, 0.2, 0.0), (0.40, 0.2, 0.0)],
                        poses1={"red": ((0.40, 0.2, 0.0), UP), "blue": ((0.70, 0.10, 0.80), UP)}, stage="handoff"))
    assert r["fc"]["FC05"] is True and r["fc_detail"]["FC05"]["lost_pos"] == [0.4, 0.2, 0.0]


def test_fc06_shift_and_tilt():
    tilted = (0.9238795, 0.3826834, 0.0, 0.0)  # 45° quanh x
    r = fc.classify(tel(poses1={"red": ((0.15, 0.55, 0.05), UP), "blue": ((0.70, 0.10, 0.80), tilted)}))
    assert r["fc"]["FC06"] is True and r["fc_detail"]["FC06"]["tilt_deg"]["blue"] == pytest.approx(45.0, abs=0.5)
    r = fc.classify(tel(poses1={"red": ((0.15, 0.55, 0.05), UP), "blue": ((0.70, 0.14, 0.80), UP)}))
    assert r["fc"]["FC06"] is True and r["fc_detail"]["FC06"]["moved_cm"]["blue"] == pytest.approx(4.0)


def test_fc07_placed_but_drifting_or_outside_tote():
    assert fc.classify(tel(settle_drift_cm=2.5))["fc"]["FC07"] is True
    r = fc.classify(tel(poses1={"red": ((0.35, 0.55, 0.05), UP), "blue": ((0.70, 0.10, 0.80), UP)}))
    assert r["fc"]["FC07"] is True and r["success"] is False


def test_missing_telemetry_is_not_measured_not_false():
    r = fc.classify(fc.TrialTelemetry(target="red", stage="handoff"))
    assert all(v is None for v in r["fc"].values())
    assert r["success"] is False


def test_environment_only_fields_never_in_episode_or_policy_keys():
    """FR-011a: tệp episode và thông điệp gửi policy chỉ có ảnh, trạng thái khớp, câu lệnh (và action cho episode)."""
    assert set(fc.EPISODE_KEYS) == {"state", "action", "front", "wrist", "task"}
    assert set(fc.POLICY_OBS_KEYS) == {"state", "front", "wrist", "task"}
    env_only = set(fc.TrialTelemetry.__dataclass_fields__) | {"fc", "fc_detail", "thresholds", "contacts"}
    assert not env_only & (set(fc.EPISODE_KEYS) | set(fc.POLICY_OBS_KEYS))


# ------------------------------------------------------------------ spec 009: fc-v2
def test_v1_path_is_unchanged_when_asked_explicitly():
    for kw in ({}, {"settle_drift_cm": 2.5}, {"contacts": [{"link": "h", "shelf_part": "b", "max_force_n": 35.0}]},
               {"held": [None] * 6, "tip_in_shelf": [True] * 6, "stage": "handoff", "timed_out": True}):
        assert fc.classify(tel(**kw), version="fc-v1") == fc.classify(tel(**kw))
    assert fc.classify(tel())["fc_version"] == "fc-v1"


def v2(**kw):
    kw.setdefault("skill_timed_out", False)
    return fc.classify(tel(**kw), version="fc-v2")


def test_v2_clean_trial_success_and_handover():
    r = v2()
    assert r["success"] is True and r["fc_version"] == "fc-v2" and r["warnings"] == []
    assert r["handover"]["ok"] is True and r["handover"]["only_target"] is True and r["handover"]["in_range"] is None


def test_v2_fc08_counts_only_the_policy_budget():
    assert v2(elapsed_s=80.0, limit_s=15.0)["fc"]["FC08"] is False  # whole trial long, but handed over in time
    assert v2(skill_timed_out=True)["fc"]["FC08"] is True
    r = v2(skill_t0=1.0, handover_t=17.5, limit_s=15.0)
    assert r["fc"]["FC08"] is True and r["success"] is False and r["handover"]["ok"] is False
    assert v2(skill_t0=1.0, handover_t=10.0, limit_s=15.0)["fc"]["FC08"] is False


def test_v2_fc02_only_when_never_held():
    r = v2(held=[None] * 6, tip_in_shelf=[True] * 6, target_pos=[(0.70, 0.0, 0.80)] * 6, stage="handoff",
           poses1={"red": ((0.70, 0.0, 0.80), UP), "blue": ((0.70, 0.10, 0.80), UP)})
    assert r["fc"]["FC02"] is True and r["fc"]["FC03"] is False


def test_v2_held_not_lifted_and_lifted_not_extracted_are_fc03_with_reason():
    r = v2(held=[None, "red", "red", None, None, None], tip_in_shelf=[True] * 6,
           target_pos=[(0.70, 0.0, 0.80)] * 6, stage="handoff",
           poses1={"red": ((0.70, 0.0, 0.80), UP), "blue": ((0.70, 0.10, 0.80), UP)})
    assert r["fc"]["FC02"] is False and r["fc"]["FC03"] is True
    assert r["fc_detail"]["FC03"]["reason"] == "not lifted"
    r = v2(held=[None, "red", "red", None, None, None], tip_in_shelf=[True] * 6,
           target_pos=[(0.70, 0.0, 0.80), (0.70, 0.0, 0.83), (0.66, 0.0, 0.83)] + [(0.66, 0.0, 0.80)] * 3,
           poses1={"red": ((0.66, 0.0, 0.80), UP), "blue": ((0.70, 0.10, 0.80), UP)}, stage="handoff")
    assert r["fc"]["FC03"] is True and r["fc_detail"]["FC03"]["reason"] == "not extracted"


def test_v2_fc07_ignores_drift_and_keeps_it_as_a_note():
    r = v2(settle_drift_cm=2.5)
    assert r["fc"]["FC07"] is False and r["success"] is True and r["notes"]["settle_drift_cm"] == 2.5
    r = v2(poses1={"red": ((0.35, 0.55, 0.05), UP), "blue": ((0.70, 0.10, 0.80), UP)})
    assert r["fc"]["FC07"] is True and r["success"] is False


def test_v2_fc04_is_a_warning_and_never_changes_success():
    r = v2(contacts=[{"link": "fr3_hand", "shelf_part": "board_2", "max_force_n": 35.0}])
    assert r["fc"]["FC04"] is True and r["warnings"] == ["FC04"] and r["success"] is True


def test_v2_success_rule():
    assert v2(stage="handoff")["success"] is False  # not placed
    r = v2(held=[None, "blue", "blue", "blue", None, None],
           poses1={"red": ((0.70, 0.0, 0.80), UP), "blue": ((0.15, 0.55, 0.05), UP)})
    assert r["fc"]["FC01"] is True and r["success"] is False and r["handover"]["only_target"] is False


def test_v2_handover_in_range_with_tip_pose_and_expert_range():
    tip = [(0.62, 0.0, 0.82)] * 6
    quat = [(0.7071068, 0.0, 0.7071068, 0.0)] * 6  # approach axis (local +Z) along world +X: tilt 0
    r = v2(tip_pos=tip, tip_quat=quat, handover_t=0.2)
    h = r["handover"]
    assert h["tilt_deg"] == pytest.approx(0.0, abs=0.01) and h["height_m"] == 0.82
    rng = {"range_version": "er-test", "tilt_deg": {"lo": 0, "hi": 10}, "height_m": {"lo": 0.7, "hi": 0.9},
           "offset_mm": {"x": {"lo": -200, "hi": 200}, "y": {"lo": -200, "hi": 200}, "z": {"lo": -200, "hi": 200}}}
    r = fc.classify(tel(tip_pos=tip, tip_quat=quat, handover_t=0.2, skill_timed_out=False), version="fc-v2",
                    expert_range=rng)
    assert r["handover"]["in_range"] is True and r["handover"]["range_version"] == "er-test"
    r = fc.classify(tel(tip_pos=tip, tip_quat=quat, handover_t=0.2, skill_timed_out=False), version="fc-v2",
                    expert_range={**rng, "height_m": {"lo": 1.0, "hi": 1.2}})
    assert r["handover"]["in_range"] is False and r["handover"]["ok"] is False


def test_unknown_version_refused():
    with pytest.raises(ValueError):
        fc.classify(tel(), version="fc-v9")
