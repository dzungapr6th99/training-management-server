"""Scene constants + expert planning for dual_orca_pick_sim.py (numpy only; `env\\python.exe dual_orca_pick_plan.py
--selftest` checks the planner without Isaac).

Robot base = world origin, front = +Y: Kin() applies embodiment.yaml sim_overrides (J1 range for a robot facing +Y,
see dual_orca_kin); the scene used to face -Y (v1, raw URDF limits) and no layout was reachable with the +Y limits. Right hand picks a cube top-down (palm down, fingers
forward); the left arm stays at home. All arm motions are in the arm chain (yellowarm_joint1..N + ORCA wrist).

Two robots (picked by the embodiment, STUDIO_DUAL_EMBODIMENT): the original 7-joint dual arm (constants below, scene on a
0.38 m table, fixed palm orientation) and the U8 dual arm (5 arm joints, shoulders at 1.40 m: U8 block below). U8 cannot hold
a fixed 6-D palm pose over the counter (6 joints: isolated solutions only), so it grasps with FREE_YAW: palm down, finger
heading free (dual_orca_kin.Kin.ik_down); every planner position is then the power_v1 object point instead of the grasp
centre (same height: GRASP_OBJ_OFFSET is horizontal when the palm is down).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import dual_orca_kin as K
import numpy as np

KIN = K.Kin()
TABLE_TOP = 0.38  # m; palm-down grasps feasible at grasp-centre z 0.40-0.50 (IK + gravity-load scan)
TABLE_Y = (0.30, 0.80)  # front edge .. back edge, in front of the robot (+Y)
FLOOR_Z = -0.20  # floor below the stand: at home the fingertips hang down to z = -0.015 (J1 cannot reach 0)
PEDESTAL = (0.34, 0.34)  # x, y size of the block the stand base sits on (floor .. z = 0)
TABLE_X = (-0.60, 0.60)
CUBE = 0.05  # edge (m)
CUBE_MASS = 0.08
CUBE_X = (0.12, 0.30)
CUBE_Y = (0.34, 0.39)  # on the table; hand centre sits 3.5 cm further forward (power_v1 object offset)
PRE_DZ = 0.10  # pre-grasp height above the grasp point
LIFT_DZ = 0.16
_F, _D = np.array([0, 1.0, 0]), np.array([0, 0, -1.0])
R_DOWN = np.stack([_F, _D, np.cross(_F, _D)], 1)  # grasp frame: fingers forward, palm normal down
READY_POS = np.array([0.40, 0.33, 0.55])  # right grasp centre at the start: beside (not above) the cube region,
# so the head camera sees the cube at the start of every episode
# IK starting guesses for the +Y front (J1 > 0 swings the arm forward); the first is the solved ready pose
SEEDS = [np.r_[1.34, 0.92, -1.44, -2.22, -0.74, 1.43, -0.69, 0.88], np.r_[1.0, 0, 0, -1.2, 0, 0, 0, 0],
         np.r_[1.3, -0.3, 0.8, -1.8, 0, 1.0, 0, 0], np.r_[0.8, 0.3, 0, -1.5, 0, 0.8, 0, 0]]
_HJ = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "humanoid.json"), encoding="utf-8"))
V_ARM = np.array([float(v) for v in _HJ["arm_limits"]["velocity_used_rad_s"]] + [1.5])  # rad/s: arm joints 1..7 (real moteus) + ORCA wrist (conservative)
LOAD_MAX = 0.85  # static gravity torque / URDF effort allowed on any arm joint along the plan
FREE_YAW = False

if K.N_ARM in (5, 6):  # U8 dual arm (robot-resource/yellowarm_orca_dual_u8), reach scanned 2026-11-25 with ik_down; 6 = U8 forearm version (+ yellowarm_joint6, 2026-12-12), same scene
    TABLE_TOP = 0.96  # counter top: items' object points at 1.03-1.06 m are reachable palm-down on both arms
    TABLE_Y = (0.25, 0.80)  # front edge in front of the stand (stand base ends at y 0.20)
    FLOOR_Z = 0.0  # the U8 stand stands on the floor: no pedestal
    CUBE_Y = (0.46, 0.50)
    CUBE_X = (0.12, 0.30)
    READY_POS = np.array([0.40, 0.48, 1.18])  # object point at the start: beside the item row, above the counter
    SEEDS = [np.r_[-5.82, 0.32, 1.46, -1.39, -2.86, -0.09],  # ready
             np.r_[-5.84, 0.09, 1.27, -0.93, -2.98, 0.40],  # outer slot
             np.r_[-5.78, -0.38, 1.76, -0.74, 2.63, 0.50],  # inner slot
             np.r_[-6.12, -0.35, 1.05, -1.13, 2.86, 0.29]]  # over the tray (middle, front)
    # No measured U8 joint speeds yet: the URDF velocity (16-22 rad/s) is the motors' theoretical limit. Plan at 1 rad/s
    # (arm) like a careful demonstration; the sim still enforces the URDF limit.
    V_ARM = np.array([1.0] * K.N_ARM + [1.5])
    FREE_YAW = True
    if K.N_ARM == 6:  # the 5-DOF seeds with joint6 = 0 before the wrist
        SEEDS = [np.r_[s_[:-1], 0.0, s_[-1:]] for s_ in SEEDS]
elif K.N_ARM != 7:
    raise RuntimeError(f"no scene constants for an arm with {K.N_ARM} joints (dual_orca_pick_plan.py)")


def ik_right(pos, q0=None):
    seeds = ([q0] if q0 is not None else []) + SEEDS
    q, pe, re = KIN.ik_best("right", pos, R_DOWN, seeds, free_yaw=FREE_YAW, iters=150)
    load = KIN.gravity_load("right", dict(zip(KIN.chain("right"), q))).max()
    return q, pe, re, load


_READY = None


def ready_pose():
    global _READY
    if _READY is None:
        q, pe, re, load = ik_right(READY_POS)
        if pe > 3e-3 or re > 0.08 or load > LOAD_MAX:
            raise RuntimeError(f"ready pose infeasible: {pe * 1000:.1f} mm {np.degrees(re):.1f} deg load {load:.2f}")
        _READY = q
    return _READY


def joint_traj(q0, q1, hz, min_s=0.6):
    """Min-jerk joint interpolation; duration from the real joint velocity limits with a 1.4x margin."""
    T = max(min_s, 1.4 * float(np.max(np.abs(q1 - q0) / V_ARM)))
    n = max(2, int(round(T * hz)))
    s = np.linspace(0, 1, n + 1)[1:]
    s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
    return [q0 + (q1 - q0) * si for si in s]


def cart_traj(q0, p0, p1, seconds, hz):
    """Straight-line grasp-centre motion (palm kept down) by IK at every control step."""
    n = max(3, int(round(seconds * hz)))
    out, q = [], q0
    for k in range(1, n + 1):
        p = p0 + (p1 - p0) * (k / n)
        qn, pe, re, load = ik_right(p, q0=q)
        if pe > 5e-3 or re > 0.1 or np.max(np.abs(qn - q)) > 0.25:
            return None
        out.append(qn)
        q = qn
    return out


GRASP_DZ = 0.008  # grasp centre above the synergy's nominal object centre: palm just clears the cube top


def plan_episode(cube_pos, hz=25.0, grasp_dz=GRASP_DZ, grasp_dy=0.0):
    # grasp centre such that the cube centre sits at the power_v1 object offset in the grasp frame
    g = (cube_pos if FREE_YAW else cube_pos - R_DOWN @ np.array(K.GRASP_OBJ_OFFSET)) + np.array([0.0, grasp_dy, grasp_dz])
    pre = g + np.array([0.0, 0.0, PRE_DZ])
    q_pre, pe, re, load = ik_right(pre, q0=ready_pose())
    if pe > 3e-3 or re > 0.08 or load > LOAD_MAX:
        return None, f"pre-grasp IK {pe * 1000:.1f}mm {np.degrees(re):.1f}deg load {load:.2f}"
    down = cart_traj(q_pre, pre, g, 1.0, hz)
    if down is None:
        return None, "descent IK"
    up = cart_traj(down[-1], g, g + np.array([0, 0, LIFT_DZ]), 1.2, hz)
    if up is None:
        return None, "lift IK"
    loads = [KIN.gravity_load("right", dict(zip(KIN.chain("right"), q))).max() for q in down + up]
    if max(loads) > LOAD_MAX:
        return None, f"gravity load {max(loads):.2f}"
    return {"transit": joint_traj(ready_pose(), q_pre, hz), "down": down, "up": up, "grasp_point": g,
            "max_load": float(max(loads + [load]))}, ""


def sample_layout(rng):
    pos = np.array([rng.uniform(*CUBE_X), rng.uniform(min(CUBE_Y), max(CUBE_Y)), TABLE_TOP + CUBE / 2])
    yaw = rng.uniform(-np.pi / 8, np.pi / 8)
    return pos, yaw


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--n", type=int, default=10)
    a = ap.parse_args()
    t = time.time()
    print("ready", np.round(ready_pose(), 3), f"({time.time() - t:.1f}s)")
    ok = 0
    for s in range(a.n):
        rng = np.random.default_rng(s)
        pos, yaw = sample_layout(rng)
        t = time.time()
        plan, why = plan_episode(pos)
        ok += plan is not None
        print(f"seed {s} cube {np.round(pos, 3)}: {'OK' if plan else 'REJECT ' + why}"
              + (f" transit {len(plan['transit'])} down {len(plan['down'])} up {len(plan['up'])} load {plan['max_load']:.2f}"
                 if plan else "") + f" ({time.time() - t:.1f}s)")
    print(f"{ok}/{a.n} feasible")
