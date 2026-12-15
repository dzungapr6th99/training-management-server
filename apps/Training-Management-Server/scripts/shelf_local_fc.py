"""Failure classes FC01-FC08 of one shelf-picking trial (task `shelfpicking_local_data`, spec 008).

Pure module: numpy and the standard library only, no Isaac, so CI can test the rules on hand-built telemetry. The sim
(`shelf_local_sim.py`) records `TrialTelemetry` during a trial and calls `classify`; the result goes into the trial
record, never into an episode or a message to the policy (spec FR-011a): `EPISODE_KEYS` and `POLICY_OBS_KEYS` are the
only fields those may carry.

Rules (spec "Định nghĩa 8 lớp lỗi", research R3). A trial can carry several classes. A class whose inputs the telemetry
does not have is `None` ("not measured"), never `False`.

- FC01 Wrong Item: an item other than the target was held outside the shelf, or lies in the tote at the end.
- FC02 Missed Grasp: the gripper closed with its tip in the shelf, and the target was never held AND lifted by
  `lift_cm` during the trial.
- FC03 Extraction Failure: the target was held with the tip in the shelf, but never held with the target outside the
  shelf front.
- FC04 Shelf Collision: a contact between the arm / hand and the shelf with a peak force above `shelf_force_n`.
- FC05 Dropped Item: the target left the shelf while held, then stopped being held before it was over the tote.
- FC06 Collateral Disturbance: another item moved `shift_cm` or more in the horizontal plane, left the target bin it
  started in, or tilted more than `tilt_deg`.
- FC07 Placement Failure: the target was carried and released over the tote ("placed") but is not in the tote at the
  end, or drifted more than `drift_cm` while settling.
- FC08 Timeout: the trial hit its time limit before it finished.

Success: the target rests in the tote and none of FC01, FC04, FC05, FC06, FC07, FC08 is set (FC02 / FC03 explain why a
trial failed; on their own they do not change a placed-and-resting outcome).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

FC_VERSION = "fc-v1"
FC_KEYS = ("FC01", "FC02", "FC03", "FC04", "FC05", "FC06", "FC07", "FC08")
FC_NAMES = {
    "FC01": "Wrong Item", "FC02": "Missed Grasp", "FC03": "Extraction Failure", "FC04": "Shelf Collision",
    "FC05": "Dropped Item", "FC06": "Collateral Disturbance", "FC07": "Placement Failure", "FC08": "Timeout",
}
# What an episode file and a policy request may contain (FR-011a). Anything else in the trial record is environment-only.
EPISODE_KEYS = ("state", "action", "front", "wrist", "task")
POLICY_OBS_KEYS = ("state", "front", "wrist", "task")
FAIL_FOR_SUCCESS = ("FC01", "FC04", "FC05", "FC06", "FC07", "FC08")


@dataclass(frozen=True)
class Thresholds:
    """Starting values (research R3), to calibrate with the team. Written into every trial record (FR-009)."""

    close_cmd_m: float = 0.01  # gripper command below this counts as closing
    lift_cm: float = 1.0  # a grasp counts only if the target rose this much while held
    shelf_force_n: float = 20.0  # FC04: peak contact force with the shelf
    shift_cm: float = 3.0  # FC06: horizontal move of another item
    tilt_deg: float = 20.0  # FC06: tilt of another item's up axis
    settle_s: float = 0.3  # FC07: extra settle after the release
    drift_cm: float = 1.0  # FC07: target still moving more than this during the settle
    expert_limit_s: float = 60.0  # FC08: whole trial, scripted expert
    policy_skill_limit_s: float = 15.0  # FC08: in-bin skill, policy


Box = tuple[tuple[float, float, float], tuple[float, float, float]]  # (min xyz, max xyz)
Pose = tuple[tuple[float, float, float], tuple[float, float, float, float]]  # (position, quaternion wxyz)


@dataclass
class TrialTelemetry:
    """What the sim records during one trial. Series are sampled together (30 Hz). Leave a field `None` when the sim
    did not record it: the classes that need it come out as "not measured"."""

    target: str
    stage: str  # "placed" | "refused" | "handoff"
    t: list[float] | None = None
    grip_cmd: list[float] | None = None  # commanded finger gap (m)
    grip_width: list[float] | None = None  # measured finger gap (m)
    held: list[str | None] | None = None  # item held at each sample
    tip_in_shelf: list[bool] | None = None  # tool tip behind the shelf front
    target_pos: list[tuple[float, float, float]] | None = None
    poses0: dict[str, Pose] | None = None  # every item, after settling, before the skill
    poses1: dict[str, Pose] | None = None  # every item, at the end
    shelf_front_x: float | None = None  # an item is outside the shelf when its x is below this (robot at x = 0)
    tote: Box | None = None
    bin_box: Box | None = None  # inside of the target's bin
    contacts: list[dict[str, Any]] | None = None  # [{link, shelf_part, max_force_n, first_t, steps}]
    timed_out: bool | None = None
    elapsed_s: float | None = None
    limit_s: float | None = None
    settle_drift_cm: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    # fc-v2 (spec 009). Tip pose per sample; policy skill start and handover time (s); whether the policy skill ran
    # out of its own budget. `extra["prior"]` = a stored record's {"fc", "fc_detail"} for inputs an old record lacks.
    tip_pos: list[tuple[float, float, float]] | None = None
    tip_quat: list[tuple[float, float, float, float]] | None = None  # wxyz
    skill_t0: float | None = None
    handover_t: float | None = None
    skill_timed_out: bool | None = None


def tilt_deg(q0, q1) -> float:
    """Angle in degrees between an item's up axis (local +Z) before and after, whatever the spin about Z (wxyz)."""

    def up(q):
        w, x, y, z = (float(v) for v in q)
        return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])

    u0, u1 = up(q0), up(q1)
    cos = float(u0 @ u1) / max(float(np.linalg.norm(u0) * np.linalg.norm(u1)), 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def inside(p, box: Box, xy_only: bool = False) -> bool:
    lo, hi = box
    dims = 2 if xy_only else 3
    return all(lo[i] <= float(p[i]) <= hi[i] for i in range(dims))


def _have(*xs) -> bool:
    return all(x is not None for x in xs)


def _fc01(tel: TrialTelemetry) -> tuple[bool | None, dict]:
    if not _have(tel.held, tel.tip_in_shelf, tel.poses1, tel.tote):
        return None, {}
    held_out = sorted({h for h, ins in zip(tel.held, tel.tip_in_shelf) if h and h != tel.target and not ins})
    in_tote = sorted(n for n, (p, _) in tel.poses1.items() if n != tel.target and inside(p, tel.tote))
    return bool(held_out or in_tote), {"held_outside": held_out, "in_tote": in_tote}


def _lifted(tel: TrialTelemetry, th: Thresholds) -> bool:
    """The target was held and rose `lift_cm` above its start while held, at some sample."""
    z0 = float(tel.poses0[tel.target][0][2]) if tel.poses0 and tel.target in tel.poses0 else float(tel.target_pos[0][2])
    return any(h == tel.target and float(p[2]) - z0 >= th.lift_cm / 100 for h, p in zip(tel.held, tel.target_pos))


def _fc02(tel: TrialTelemetry, th: Thresholds) -> tuple[bool | None, dict]:
    if not _have(tel.grip_cmd, tel.tip_in_shelf, tel.held, tel.target_pos):
        return None, {}
    closes = [i for i, (c, ins) in enumerate(zip(tel.grip_cmd, tel.tip_in_shelf)) if ins and c < th.close_cmd_m]
    if not closes:
        return False, {"closed_in_shelf": False}
    lifted = _lifted(tel, th)
    close_t = tel.t[closes[0]] if tel.t else closes[0]
    return not lifted, {"closed_in_shelf": True, "close_t": close_t, "target_lifted": lifted}


def _outside(tel: TrialTelemetry, p) -> bool:
    return float(p[0]) < float(tel.shelf_front_x)


def _fc03(tel: TrialTelemetry) -> tuple[bool | None, dict]:
    if not _have(tel.held, tel.tip_in_shelf, tel.target_pos, tel.shelf_front_x):
        return None, {}
    held_in = any(h == tel.target and ins for h, ins in zip(tel.held, tel.tip_in_shelf))
    out_held = any(h == tel.target and _outside(tel, p) for h, p in zip(tel.held, tel.target_pos))
    return bool(held_in and not out_held), {"held_in_bin": held_in, "extracted": out_held}


def _fc04(tel: TrialTelemetry, th: Thresholds) -> tuple[bool | None, dict]:
    if tel.contacts is None:
        return None, {}
    over = [c for c in tel.contacts if float(c.get("max_force_n", 0.0)) > th.shelf_force_n]
    peak = max((float(c.get("max_force_n", 0.0)) for c in tel.contacts), default=0.0)
    return bool(over), {"pairs": list(tel.contacts), "max_force_n": round(peak, 2)}


def _fc05(tel: TrialTelemetry) -> tuple[bool | None, dict]:
    if not _have(tel.held, tel.target_pos, tel.shelf_front_x, tel.tote):
        return None, {}
    out = next((i for i, (h, p) in enumerate(zip(tel.held, tel.target_pos)) if h == tel.target and _outside(tel, p)), None)
    if out is None:
        return False, {"carried": False}
    for j in range(out, len(tel.held)):
        if tel.held[j] != tel.target:
            p = tel.target_pos[j]
            if inside(p, tel.tote, xy_only=True):
                return False, {"carried": True, "released_over_tote": True}
            return True, {"carried": True, "lost_t": tel.t[j] if tel.t else j, "lost_pos": [round(float(v), 3) for v in p]}
    return False, {"carried": True, "released_over_tote": False}


def _fc06(tel: TrialTelemetry, th: Thresholds) -> tuple[bool | None, dict]:
    if not _have(tel.poses0, tel.poses1):
        return None, {}
    moved, tilt, left, flagged = {}, {}, [], []
    for n, (p0, q0) in tel.poses0.items():
        if n == tel.target or n not in tel.poses1:
            continue
        p1, q1 = tel.poses1[n]
        d = 100 * float(np.linalg.norm(np.asarray(p1[:2], float) - np.asarray(p0[:2], float)))
        a = tilt_deg(q0, q1)
        moved[n], tilt[n] = round(d, 2), round(a, 1)
        out = tel.bin_box is not None and inside(p0, tel.bin_box) and not inside(p1, tel.bin_box)
        if out:
            left.append(n)
        if d >= th.shift_cm or a > th.tilt_deg or out:
            flagged.append(n)
    return bool(flagged), {"items": sorted(flagged), "moved_cm": moved, "tilt_deg": tilt, "left_bin": sorted(left)}


def _fc07(tel: TrialTelemetry, th: Thresholds, carried: bool | None) -> tuple[bool | None, dict]:
    if not _have(tel.poses1, tel.tote):
        return None, {}
    if tel.stage != "placed" or not carried:
        return False, {"released_over_tote": False}
    in_tote = inside(tel.poses1[tel.target][0], tel.tote) if tel.target in tel.poses1 else False
    drift = tel.settle_drift_cm
    fail = not in_tote or (drift is not None and drift > th.drift_cm)
    return fail, {"in_tote": in_tote, "drift_cm": drift}


def _fc08(tel: TrialTelemetry) -> tuple[bool | None, dict]:
    if tel.timed_out is None:
        return None, {}
    return bool(tel.timed_out), {"elapsed_s": tel.elapsed_s, "limit_s": tel.limit_s}


def classify(tel: TrialTelemetry, th: Thresholds | None = None, version: str = FC_VERSION,
             expert_range: dict[str, Any] | None = None) -> dict[str, Any]:
    """Failure classes, their evidence, the thresholds used and the success flag of one trial.

    `version="fc-v1"` (default) is the spec 008 rule set, unchanged. `version="fc-v2"` is the spec 009 rule set
    (`classify_v2`)."""
    if version == FC_VERSION_V2:
        return classify_v2(tel, th, expert_range)
    if version != FC_VERSION:
        raise ValueError(f"unknown scoring version {version}")
    th = th or Thresholds()
    fc, detail = {}, {}
    for key, (v, d) in (("FC01", _fc01(tel)), ("FC02", _fc02(tel, th)), ("FC03", _fc03(tel)),
                        ("FC04", _fc04(tel, th)), ("FC05", _fc05(tel)), ("FC06", _fc06(tel, th))):
        fc[key], detail[key] = v, d
    carried = detail["FC05"].get("carried") if fc["FC05"] is not None else None
    fc["FC07"], detail["FC07"] = _fc07(tel, th, carried)
    fc["FC08"], detail["FC08"] = _fc08(tel)
    in_tote = bool(tel.poses1 and tel.tote and tel.target in tel.poses1 and inside(tel.poses1[tel.target][0], tel.tote))
    success = tel.stage == "placed" and in_tote and not any(fc[k] for k in FAIL_FOR_SUCCESS)
    return {"fc": fc, "fc_detail": detail, "thresholds": asdict(th), "fc_version": FC_VERSION, "success": bool(success)}


# ------------------------------------------------------------------------------------------------ fc-v2 (spec 009)
# What changes from fc-v1, and why (spec 009 US0):
# - FC08 counts only the policy's own budget: `skill_timed_out`, or handover later than `limit_s` after `skill_t0`.
#   The controller's carry and release after the handover is not the policy's time.
# - FC02 = the gripper closed in the shelf and the target was never held. Held but not lifted, or lifted but not out of
#   the shelf, is FC03 with `reason` "not lifted" / "not extracted".
# - FC07 = released over the tote but not in it. The settle drift moves to `notes.settle_drift_cm`.
# - FC04 (shelf contact) is a warning: it stays in `fc` for the rate, goes into `warnings`, and never changes success.
# - `handover` describes the policy's own job: the target held, out of the shelf front, nothing else held, in time.
FC_VERSION_V2 = "fc-v2"
FAIL_FOR_SUCCESS_V2 = ("FC01", "FC05", "FC06", "FC07", "FC08")


def _prior(tel: TrialTelemetry, key: str) -> tuple[bool | None, dict]:
    p = tel.extra.get("prior") or {}
    return (p.get("fc") or {}).get(key), dict((p.get("fc_detail") or {}).get(key) or {})


def _or_prior(tel: TrialTelemetry, key: str, computed: tuple[bool | None, dict]) -> tuple[bool | None, dict]:
    return computed if computed[0] is not None else _prior(tel, key)


def _rot(q) -> np.ndarray:
    """Rotation matrix of a wxyz quaternion."""
    w, x, y, z = (float(v) for v in q)
    n = np.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def handover_pose(tip_pos, tip_quat, target_pos) -> dict[str, Any]:
    """Pose numbers at one sample: tool tilt (angle of its approach axis, local +Z, from the horizontal plane), tip
    height, and the item offset from the tip in the tool frame (mm). The same function feeds the expert range
    (`expert_handover_range.py`), so the policy is measured exactly like the expert."""
    r = _rot(tip_quat)
    approach = r[:, 2]
    tilt = float(np.degrees(np.arcsin(np.clip(abs(approach[2]), 0.0, 1.0))))
    off = r.T @ (np.asarray(target_pos, float) - np.asarray(tip_pos, float)) * 1000.0
    return {"tilt_deg": round(tilt, 2), "height_m": round(float(tip_pos[2]), 4),
            "offset_mm": {"x": round(float(off[0]), 1), "y": round(float(off[1]), 1), "z": round(float(off[2]), 1)}}


def _within(v: float, b: dict | None) -> bool:
    return b is None or float(b["lo"]) <= float(v) <= float(b["hi"])


def in_expert_range(pose: dict[str, Any], rng: dict[str, Any]) -> bool:
    off = rng.get("offset_mm") or {}
    return (_within(pose["tilt_deg"], rng.get("tilt_deg")) and _within(pose["height_m"], rng.get("height_m"))
            and all(_within(pose["offset_mm"][a], off.get(a)) for a in ("x", "y", "z")))


def _fc02_v2(tel: TrialTelemetry, th: Thresholds) -> tuple[bool | None, dict]:
    if not _have(tel.grip_cmd, tel.tip_in_shelf, tel.held):
        return _prior(tel, "FC02")
    closes = [i for i, (c, ins) in enumerate(zip(tel.grip_cmd, tel.tip_in_shelf)) if ins and c < th.close_cmd_m]
    held = any(h == tel.target for h in tel.held)
    if not closes:
        return False, {"closed_in_shelf": False, "target_held": held}
    close_t = tel.t[closes[0]] if tel.t else closes[0]
    return not held, {"closed_in_shelf": True, "close_t": close_t, "target_held": held}


def _extracted(tel: TrialTelemetry) -> bool | None:
    if _have(tel.held, tel.target_pos, tel.shelf_front_x):
        return any(h == tel.target and _outside(tel, p) for h, p in zip(tel.held, tel.target_pos))
    d = _prior(tel, "FC03")[1]
    if "extracted" in d:
        return bool(d["extracted"])
    return tel.extra.get("extracted_target")


def _fc03_v2(tel: TrialTelemetry, th: Thresholds) -> tuple[bool | None, dict]:
    if not _have(tel.held, tel.target_pos):
        return None, {}
    held = any(h == tel.target for h in tel.held)
    if not held:
        return False, {"target_held": False, "reason": None}
    lifted = _lifted(tel, th)
    extracted = _extracted(tel)
    if not lifted:
        return True, {"target_held": True, "target_lifted": False, "extracted": bool(extracted), "reason": "not lifted"}
    if extracted is None:
        return None, {"target_held": True, "target_lifted": True}
    return (not extracted), {"target_held": True, "target_lifted": True, "extracted": extracted,
                             "reason": None if extracted else "not extracted"}


def _in_tote(tel: TrialTelemetry) -> bool | None:
    if tel.poses1 and tel.tote and tel.target in tel.poses1:
        return inside(tel.poses1[tel.target][0], tel.tote)
    v = tel.extra.get("target_in_tote")
    return None if v is None else bool(v)


def _fc07_v2(tel: TrialTelemetry, carried: bool | None) -> tuple[bool | None, dict]:
    in_tote = _in_tote(tel)
    if in_tote is None:
        return None, {}
    if tel.stage != "placed" or not carried:
        return False, {"released_over_tote": False}
    return (not in_tote), {"in_tote": in_tote}


def _fc08_v2(tel: TrialTelemetry) -> tuple[bool | None, dict]:
    timed = tel.skill_timed_out if tel.skill_timed_out is not None else tel.timed_out
    over = None
    if _have(tel.handover_t, tel.skill_t0, tel.limit_s):
        over = float(tel.handover_t) - float(tel.skill_t0) > float(tel.limit_s)
    if timed is None and over is None:
        return None, {}
    detail = {"skill_timed_out": timed, "skill_s": (round(float(tel.handover_t) - float(tel.skill_t0), 3)
                                                    if _have(tel.handover_t, tel.skill_t0) else None),
              "limit_s": tel.limit_s}
    return bool(timed) or bool(over), detail


def _handover_index(tel: TrialTelemetry) -> int | None:
    if tel.handover_t is not None and tel.t:
        return min(range(len(tel.t)), key=lambda i: abs(float(tel.t[i]) - float(tel.handover_t)))
    if _have(tel.held, tel.target_pos, tel.shelf_front_x):
        return next((i for i, (h, p) in enumerate(zip(tel.held, tel.target_pos))
                     if h == tel.target and _outside(tel, p)), None)
    return None


def _handover(tel: TrialTelemetry, fc08: bool | None, expert_range: dict | None) -> dict[str, Any]:
    held_target = any(h == tel.target for h in tel.held) if tel.held is not None else None
    extracted = _extracted(tel)
    only = (all(h in (None, tel.target) for h in tel.held) if tel.held is not None else None)
    idx = _handover_index(tel)
    t = tel.handover_t if tel.handover_t is not None else (tel.t[idx] if idx is not None and tel.t else None)
    out: dict[str, Any] = {"ok": None, "t": t, "only_target": only, "in_range": None, "range_version": None,
                           "offset_mm": None, "tilt_deg": None, "height_m": None}
    if idx is not None and _have(tel.tip_pos, tel.tip_quat, tel.target_pos) and idx < len(tel.tip_pos):
        pose = handover_pose(tel.tip_pos[idx], tel.tip_quat[idx], tel.target_pos[idx])
        out.update(pose)
        if expert_range:
            out["in_range"] = in_expert_range(pose, expert_range)
            out["range_version"] = expert_range.get("range_version")
    if held_target is None or extracted is None or fc08 is None:
        return out
    out["ok"] = bool(held_target and extracted and only and not fc08 and out["in_range"] is not False)
    return out


def classify_v2(tel: TrialTelemetry, th: Thresholds | None = None,
                expert_range: dict[str, Any] | None = None) -> dict[str, Any]:
    th = th or Thresholds()
    fc, detail = {}, {}
    fc["FC01"], detail["FC01"] = _or_prior(tel, "FC01", _fc01(tel))
    fc["FC02"], detail["FC02"] = _fc02_v2(tel, th)
    fc["FC03"], detail["FC03"] = _fc03_v2(tel, th)
    fc["FC04"], detail["FC04"] = _or_prior(tel, "FC04", _fc04(tel, th))
    fc["FC05"], detail["FC05"] = _or_prior(tel, "FC05", _fc05(tel))
    fc["FC06"], detail["FC06"] = _or_prior(tel, "FC06", _fc06(tel, th))
    carried = detail["FC05"].get("carried") if fc["FC05"] is not None else None
    fc["FC07"], detail["FC07"] = _fc07_v2(tel, carried)
    fc["FC08"], detail["FC08"] = _fc08_v2(tel)
    drift = tel.settle_drift_cm
    if drift is None:
        drift = _prior(tel, "FC07")[1].get("drift_cm")
    warnings = ["FC04"] if fc["FC04"] else []
    success = (tel.stage == "placed" and bool(_in_tote(tel)) and not any(fc[k] for k in FAIL_FOR_SUCCESS_V2))
    return {"fc": fc, "fc_detail": detail, "thresholds": asdict(th), "fc_version": FC_VERSION_V2,
            "success": bool(success), "warnings": warnings, "notes": {"settle_drift_cm": drift},
            "handover": _handover(tel, fc["FC08"], expert_range)}


# ------------------------------------------------------------------------------------------------ evaluation rounds
def wilson_upper(k: int, n: int, z: float = 1.96) -> float:
    if n <= 0:
        return 1.0
    p = k / n
    den = 1 + z * z / n
    centre = p + z * z / (2 * n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float(min(1.0, (centre + half) / den))


def should_stop(k: int, n: int, round_size: int, threshold: float) -> bool:
    """Stop a suite after a round when even the Wilson 95% upper bound is below the threshold (spec 009 FR-E04).
    Only success counts: no rule here looks at shelf contact (FC04) or warnings (FR-E06)."""
    return n > 0 and n % round_size == 0 and wilson_upper(k, n) < threshold
