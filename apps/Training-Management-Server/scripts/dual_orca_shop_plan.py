"""Shopkeeper task: scene constants, layouts and expert plans for dual_orca_shop_sim.py (numpy only; testable without
Isaac: `python dual_orca_shop_plan.py --selftest`).

Four items stand in a row on the counter in front of the robot; the customer asks for one of them ("hand me the teddy
bear"). The customer tray is in the middle with two items on each side: the hand on the item's side (x > 0: right,
x < 0: left) picks it top-down with the power_v1 synergy, carries it over the tray and releases it. The other arm stays
idle (with the idle-arm variation of dual_orca_pick_sim). Which arm works depends on where the item stands, so every
item is picked by both arms across the dataset.

Items are scaled to the ORCA power grasp (it encloses objects up to ~5.5 cm across the grasp; a full-size 6.6 cm soda
can or a 7.5 cm chip tube does not fit), and the soft toy is a rigid stand-in built from spheres: PhysX deformables are
out of scope. "Not too much force" is a measured limit on the hand's squeeze (see dual_orca_shop_sim.squeeze_nm): the
expert closes the hand less on light / soft items, and an episode fails above the item's limit.

Same robot, frames and limits as dual_orca_pick_plan (imported): base = world origin, front = +Y, palm down, fingers
forward (+Y). The left arm is the mirror image: same IK seeds and grasp frame, ready point mirrored in x.
"""
from __future__ import annotations

import argparse
import os
import time

import dual_orca_kin as K
import dual_orca_pick_plan as P
import numpy as np

# Human side grasp on the U8 (dual_orca_kin.SYNERGY == "egodex_v2"): its 5-joint arm holds a palm-vertical hand only
# with the object point at >= ~1.12-1.15 m (reach scan 2026-11-26: 0.4-1.0 mm at 1.15 m over x 0.14-0.28, y 0.44-0.52;
# 6-29 mm at 1.06 m), so the counter is raised by COUNTER_RISE (user's choice: raise the items, keep the human grasp).
COUNTER_RISE = (float(os.environ.get("STUDIO_COUNTER_RISE", "0.14")) if (P.FREE_YAW and K.SYNERGY == "egodex_v2") else 0.0)
if COUNTER_RISE:
    P.TABLE_TOP += COUNTER_RISE  # the sim builds the counter from P.TABLE_TOP (this module is imported first)
    P.READY_POS = P.READY_POS + np.array([0.0, 0.0, COUNTER_RISE])
TABLE_TOP = P.TABLE_TOP
# Robot stand distance (user, 2026-11-28: the robot may stand farther back, at several distances; an AMR base comes
# later): the counter, the item row and the tray all move this far away from the robot (+Y).
STAND_DY = float(os.environ.get("STUDIO_STAND_DY", "0"))
if STAND_DY:
    P.TABLE_Y = (P.TABLE_Y[0] + STAND_DY, P.TABLE_Y[1] + STAND_DY)

# Items. grasp_z: height of the grasp point above the counter (the power_v1 "object centre" sits there);
# close: synergy value at the end of the close phase (1 = full power grasp);
# max_squeeze_nm: limit on the summed finger squeeze torque while holding, ~1.3x the expert's peak in 14 clean tries
# (22/11, servo arm gains: cola 3.5-5.4, soda 2.3-3.2, chips 1.5-1.8, teddy 3.1-4.1 N*m; the sphere teddy needs a full
# close, at 0.9 it slipped out on both arms). A policy that grips harder
# than its demonstrations fails "gentle".
# visual: YCB mesh drawn over the collision cylinder (scaled to it; fetch_shop_assets.py); a plain cylinder without it.
ITEMS = {
    "cola": {"shape": "can", "radius": float(os.environ.get("STUDIO_COLA_R", "0.026")),
             "height": float(os.environ.get("STUDIO_COLA_H", "0.092")), "mass": float(os.environ.get("STUDIO_COLA_M", "0.18")), "color": (0.78, 0.06, 0.06),
             "grasp_z": 0.092 - 0.026, "close": 1.0, "max_squeeze_nm": 7.0, "visual": "005_tomato_soup_can",
             "names": ["cola", "red can", "can of cola", "red cola can"]},
    "soda": {"shape": "can", "radius": float(os.environ.get("STUDIO_SODA_R", "0.023")),
             "height": float(os.environ.get("STUDIO_SODA_H", "0.112")), "mass": float(os.environ.get("STUDIO_SODA_M", "0.2")), "color": (0.2, 0.35, 0.75),
             "grasp_z": 0.112 - 0.026, "close": 1.0, "max_squeeze_nm": 4.5, "visual": "002_master_chef_can",
             "names": ["soda", "blue can", "can of soda", "slim blue can"]},
    # standing like a chip tube on a shelf: lying down it rolled away from the closing thumb (shop_v2: 6/14 tries, mostly
    # empty-hand lifts) and an off-centre catch squeezed 4-4.8 N*m; upright it is grasped like the cans
    "chips": {"shape": "can", "radius": float(os.environ.get("STUDIO_CHIPS_R", "0.024")),
              "height": float(os.environ.get("STUDIO_CHIPS_H", "0.13")), "mass": float(os.environ.get("STUDIO_CHIPS_M", "0.09")), "color": (0.95, 0.55, 0.08), "caps": True,
              "grasp_z": 0.13 - 0.026, "close": 1.0, "max_squeeze_nm": 4.5,
              "names": ["chips", "chip tube", "crisps", "tube of chips"]},
    # head 5 cm across like the cube the power grasp was designed for (a 4.2 cm head was barely touched at close 0.72)
    "teddy": {"shape": "teddy", "body_r": 0.028, "head_r": 0.025, "mass": 0.06, "color": (0.55, 0.36, 0.2),
              # a true sphere squeezed between thumb and fingers slipped out sideways (GUI, seed 4): grip 5 mm below the
              # head's centre so the fingertips cage it under its widest point, close fully, plush-like friction
              "grasp_z": 2 * 0.028 + 0.8 * 0.025 - 0.005, "close": 1.0, "max_squeeze_nm": 5.4, "friction": 2.0,
              "names": ["teddy bear", "teddy", "bear", "soft toy"]},
}
# Side grasp (human data: EgoDex cups / bottles / cans are grasped from the side, palm vertical): object point height
# above the counter for the upright cylinders. Used when the human-derived expert is on (dual_orca_kin.SYNERGY ==
# "egodex_v2", U8 only).
# The teddy is grasped around its head from the side too (EgoDex plush picks are side grasps as well; the human
# synergy closed above the head without caging it in a top grasp, sim 2026-11-26).
# cans: the thumb tip lies at lid height; it swings wide for the approach (dual_orca_kin.EGODEX_OPEN_OVERRIDE)
SIDE_Z = {"cola": 0.050, "soda": 0.070, "chips": 0.065, "teddy": 2 * 0.028 + 0.002}  # teddy: at the neck, the head rests on the hand
# user (2026-11-28): all five fingers grip the teddy, with the thumb and the index around its NECK. The closed thumb /
# index sit ~2.4 cm above the object point (FK), so at 5.8 cm they held the head centre: lower the object point.
SIDE_Z["teddy"] = float(os.environ.get("STUDIO_TEDDY_SIDE_Z", str(2 * 0.028 - 0.024 + 0.006)))
# side grasp: object centre this far back along the fingers from the grasp frame (dual_orca_kin.GRASP_OBJ_OFFSET x,
# -0.035 from EgoDex). Cans: in sim (seed 1, 2026-11-28) the closing fingers pulled the cola 2.2 cm back toward the
# thumb web and tipped it 12 deg in the hand; held tilted, it fell over when set down. Grasp it where it ends up.
# cans with the human can grasp (dual_orca_kin HAND_MODE "side_can"): the closed thumb tip is ~4.6 cm above the object
# point and the hand's lower edge ~5.5 cm below it (FK), so the thumb sits 1.6 cm under the lid and the edge stays off
# the counter only for cans >= ~12 cm tall (a 9.2 / 11.2 cm can puts the thumb on the lid, sim 2026-11-28)
# user's V grasp (human_synergy_side_can.json): closed thumb tip ~6.4 cm above the object point -> 1.6 cm under the lid
# upright cylinders grasped with the user's V and set down standing (user 2026-11-28: drinks + the snack tube)
CAN_KEYS = ("cola", "soda", "chips")
CAN_THUMB_DZ = float(os.environ.get("STUDIO_CAN_THUMB_DZ", "0.08"))
for _k in CAN_KEYS:
    SIDE_Z[_k] = max(0.055, ITEMS[_k]["height"] - CAN_THUMB_DZ) if ITEMS[_k]["height"] > 0.115 else SIDE_Z[_k]
if os.environ.get("STUDIO_SIDE_Z_CAN_DZ"):  # debug: shift the can grasp heights
    for _k in CAN_KEYS:
        SIDE_Z[_k] += float(os.environ["STUDIO_SIDE_Z_CAN_DZ"])
SIDE_OBJ_OFF = {}  # per item (dx, dy) added to GRASP_OBJ_OFFSET x, y
# (y = palm normal, toward the item). Cans, 2026-11-28 sim seed 1: dx -0.022 (deeper) with the L-shaped approach
# missed (fingers past the can, 0.5 Nm); dy 0 with the L approach: the palm pushed the can 5 mm and tipped it 8 deg
ITEM_KEYS = list(ITEMS)
# requested items (the others stay on the counter as distractors). User 2026-11-28: drinks + the snack tin first
TARGET_KEYS = [k for k in os.environ.get("STUDIO_TARGETS", ",".join(ITEM_KEYS)).split(",") if k in ITEMS]
TEMPLATES = ["hand me the {x}", "can I have the {x}", "give the customer the {x}", "I'd like the {x}, please",
             "pick up the {x} for the customer"]
HELD_OUT_TEMPLATES = ["could you pass me the {x}", "the {x}, please"]  # eval-only phrasings (language suite)

# Layout: four slots in one row at SLOT_Y (the hand never reaches over another item), two each side of the middle,
# random order + jitter; the customer tray sits in the middle behind the row, reachable by both hands.
SLOT_X = (-0.28, -0.14, 0.14, 0.28)
SLOT_Y = 0.36
JITTER = (0.012, 0.012)
TRAY = np.array([0.0, 0.50, TABLE_TOP])  # customer tray centre on the counter (middle, behind the row)
if P.FREE_YAW:  # U8: the row where the head camera looks (y ~0.48); behind it (y 0.58-0.62) the middle is out of reach,
    # so the tray sits in front of the row, between the two hands (reach scan 2026-11-25)
    SLOT_Y = 0.48
    TRAY = np.array([0.0, 0.34, TABLE_TOP])
SLOT_Y += STAND_DY
TRAY = TRAY + np.array([0.0, STAND_DY, 0.0])
TRAY_SIZE = (0.15, 0.14, 0.04)  # x, y, rim height (the 11 cm slim can tips over on release: a wide tray with a 4 cm rim
# keeps it inside)
if COUNTER_RISE:  # side grasp: the palm-vertical hand goes into the tray beside the item; at 15 cm the wrist sat on the
    # rim and the cans dropped ~5 cm (fizzy drinks foam: place them, 2026-11-26)
    TRAY_SIZE = (0.40, 0.18, 0.01)  # wide, low rim: each hand places on its own side (SIDE_PLACE_X); placed, no roll-off
# Every travel move is a straight palm-down line at Z_SAFE (grasp-centre height): joint-space moves swept the hand and
# forearm through the row in the first sim test, and the pre-shaped thumb hangs ~6 cm below the palm. Tallest item top
# is TABLE_TOP + 0.112 = 0.49 m.
Z_SAFE = TABLE_TOP + (0.20 if COUNTER_RISE else 0.24)  # 0.62 m on the 0.38 m table, 1.20 m on the U8 counter
CARRY_DZ = 0.17  # minimum lift of the grasp centre before travelling (Z_SAFE wins when higher)
RELEASE_DZ = 0.002  # the item's base is this far above the tray floor when the hand opens (place, do not drop: the
# slim can tipped over and rolled out when released 1.2 cm up)


def item_extent_y(key):
    it = ITEMS[key]
    return 2 * (it.get("radius") or it.get("body_r"))


def grasp_center(item_pos, key, grasp_dz=P.GRASP_DZ):
    """Grasp-centre position for an item standing at item_pos (x, y, counter z)."""
    gz = SIDE_Z[key] if grasp_mode(key) == "side" else top_grasp_z(key)
    obj = np.array([item_pos[0], item_pos[1], TABLE_TOP + gz])
    if P.FREE_YAW:  # the planner moves the object point itself (dual_orca_pick_plan.FREE_YAW)
        return obj + np.array([0.0, 0.0, grasp_dz])
    return obj - P.R_DOWN @ np.array(K.GRASP_OBJ_OFFSET) + np.array([0.0, 0.0, grasp_dz])


# Cans are grasped from above (user, 2026-11-28): from the side the vertical hand, kept off the counter, only reached the
# top rim of the 9.2 cm can, held it ~20 deg tilted and it fell over when set down (fizzy drinks must stay upright).
TOP_GRASP = {"cola", "soda"} if os.environ.get("STUDIO_CAN_GRASP", "side") == "top" else set()  # user 2026-11-28: side


# Human top grasp (dual_orca_kin HAND_MODE "top"): the can sits between the thumb tip and the index/middle tips of the
# closed human hand, ~3 cm below the palm along its normal and 3 cm back from the grasp centre (FK of the closed top
# synergy: thumb_dp x -5.0 y +2.8, fingertips x -0.4..-1.4 y +3.1..3.3 cm). With the side offset (object in the palm
# plane) the open fingers landed on the lid and held the hand up (wrist lag 0.2 rad, sim 2026-11-28).
TOP_OBJ_OFFSET = (-0.030, 0.030, 0.0)
TOP_Z = {"cola": 0.092 - 0.035, "soda": 0.112 - 0.035}  # grip 3.5 cm below the lid: the palm stays just above it
TOP_Z_DZ = {}  # top grasp with the human top-grasp hand (dual_orca_kin HAND_MODE "top"): object point shift per item
if os.environ.get("STUDIO_TOP_Z_CAN_DZ"):  # debug: shift the can top-grasp heights
    TOP_Z_DZ.update({k: float(os.environ["STUDIO_TOP_Z_CAN_DZ"]) for k in ("cola", "soda")})


def top_grasp_z(key):
    return (TOP_Z[key] if key in TOP_GRASP else ITEMS[key]["grasp_z"]) + TOP_Z_DZ.get(key, 0.0)


def grasp_mode(key):
    """'side' for the upright items with the human-derived expert on the U8 (except TOP_GRASP), else the top grasp."""
    return "side" if (P.FREE_YAW and K.SYNERGY == "egodex_v2" and key in SIDE_Z and key not in TOP_GRASP) else "down"


def side_of(item_pos):
    """The arm that picks an item: the one on its side of the middle."""
    return "right" if item_pos[0] >= 0 else "left"


def ik(side, pos, q0=None, mode="down"):
    """dual_orca_pick_plan.ik_right for either arm (same seeds and palm-down grasp frame: the left arm is the mirror).
    mode="side": the human side grasp (dual_orca_kin.Kin.ik_side, U8 only)."""
    seeds = ([q0] if q0 is not None else []) + P.SEEDS
    kw = {}
    if mode in ("side", "side_held"):
        # side: palm toward the robot's middle, fingers forward, like a person's hand around a can in front of them.
        # side_held (after the grasp): heading free, so the hand can turn about the vertical while the item stays
        # upright (carrying to the tray in the middle needs ~35 deg of turn)
        seeds = ([q0] if q0 is not None else []) + list(side_seeds(side)) + P.SEEDS
        kw = {"heading": (-1.0, 0.0) if side == "right" else (1.0, 0.0), "w_head": 0.02 if mode == "side" else 0.0}
        mode = "side"
        if q0 is not None:  # stay on the current branch when it is good enough: the lowest-error seed can be an
            # equivalent pose with joints 1 and 3 turned by pi, a jump the path check then rejects
            q, pe, re = P.KIN.ik_side(side, pos, q0=q0, iters=150, **kw)
            if pe < 3e-3 and re < 0.05:
                return q, pe, re, P.KIN.gravity_load(side, dict(zip(P.KIN.chain(side), q))).max()
    q, pe, re = P.KIN.ik_best(side, pos, P.R_DOWN, seeds, free_yaw=P.FREE_YAW, mode=mode, iters=150, **kw)
    load = P.KIN.gravity_load(side, dict(zip(P.KIN.chain(side), q))).max()
    return q, pe, re, load


def ready_pos(side):
    return P.READY_POS * ([1, 1, 1] if side == "right" else [-1, 1, 1])


_READY = {}


def ready_pose(side):
    if side not in _READY:
        _READY["right"] = P.ready_pose()
        q, pe, re, load = ik("left", ready_pos("left"))
        if pe > 3e-3 or re > 0.08 or load > P.LOAD_MAX:
            raise RuntimeError(f"left ready pose infeasible: {pe * 1000:.1f} mm {np.degrees(re):.1f} deg load {load:.2f}")
        _READY["left"] = q
    return _READY[side]


def ready_obj_point(side):
    """Object point of the ready pose under the current grasp-frame offset (K.GRASP_OBJ_OFFSET). The ready pose is
    solved once with the side-grasp offset; planning a top grasp from ready_pos with the top offset made the first IK
    step jump (wrist 0.3 rad) and the speed limiter stretched that 2 cm move to 4000 steps (sim 2026-11-28)."""
    p, R = P.KIN.palm(side, dict(zip(P.KIN.chain(side), ready_pose(side))))
    return p + R @ np.array(K.GRASP_OBJ_OFFSET)


SPEED_FREE = 0.25  # m/s, empty hand (average over a segment)
SPEED_LOADED = 0.15  # m/s, holding an item: the 2-3 N*m grip slipped at 0.25 m/s with abrupt starts and stops
# User (2026-11-28): run faster, the motors can (gearing at 50 % motor speed: J1 16 rad/s, J2-5 21 rad/s,
# robot-resource/yellowarm_orca_dual_u8/joint_limits_u8.json). Scales the Cartesian speeds, the fixed segment times and
# the joint-speed cap P.V_ARM (1 rad/s was a careful-demonstration choice, not a hardware limit).
SPEED_SCALE = float(os.environ.get("STUDIO_SPEED", "2.0"))
SPEED_FREE *= SPEED_SCALE
SPEED_LOADED *= SPEED_SCALE
P.V_ARM = P.V_ARM * SPEED_SCALE


def _seconds(p0, p1, speed=SPEED_FREE, min_s=0.6 / SPEED_SCALE):
    return max(min_s, float(np.linalg.norm(np.asarray(p1) - np.asarray(p0))) / speed)


V_FRAC = 0.85  # plan joint speeds up to this fraction of the arm's real limits (dual_orca_pick_plan.V_ARM)


def cart_smooth(q0, p0, p1, seconds, hz, side="right", mode="down"):
    """Straight palm-down line like dual_orca_pick_plan.cart_traj, but min-jerk timed (zero velocity and acceleration at
    both ends, so a held item is not jerked out of the grasp) and slowed down until no joint exceeds V_FRAC of its
    velocity limit: the sim arm (and the real one) cannot follow faster targets. In the first sim tests the approach to a
    far slot asked joint 1 for 4.9x its limit and the arm lagged so far behind that the item was released off the counter."""
    for _ in range(4):
        seg = _cart_smooth_once(q0, p0, p1, seconds, hz, side, mode)
        if seg is None:
            return None
        v = np.abs(np.diff(np.vstack([q0, seg]), axis=0)) * hz
        ratio = float((v / (V_FRAC * P.V_ARM)).max())
        if os.environ.get("STUDIO_DBG_PLAN"):
            print("[cart]", np.round(p0, 3).tolist(), "->", np.round(p1, 3).tolist(), "n", len(seg), "ratio",
                  np.round((v / (V_FRAC * P.V_ARM)).max(0), 2).tolist(), flush=True)
        if ratio <= 1.0:
            return seg
        seconds *= ratio * 1.05
    return seg


def _cart_smooth_once(q0, p0, p1, seconds, hz, side, mode="down"):
    n = max(3, int(round(seconds * hz)))
    out, q = [], q0
    for k in range(1, n + 1):
        u = k / n
        sk = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
        qn, pe, re, load = ik(side, p0 + (p1 - p0) * sk, q0=q, mode=mode)
        if pe > 5e-3 or re > 0.1 or np.max(np.abs(qn - q)) > 0.25:
            return None
        out.append(qn)
        q = qn
    return out


def _path(q0, points, hz, speed=SPEED_FREE, side="right", mode="down"):
    """Smooth straight palm-down segments through `points` (first = current grasp-centre position)."""
    out, q = [], q0
    for p0, p1 in zip(points[:-1], points[1:]):
        if np.linalg.norm(np.asarray(p1) - np.asarray(p0)) < 1e-4:
            continue
        seg = cart_smooth(q, np.asarray(p0, float), np.asarray(p1, float), _seconds(p0, p1, speed), hz, side, mode)
        if seg is None:
            return None
        out += seg
        q = seg[-1]
    return out


SIDE_BACK = 0.08  # side grasp pre-grasp: this far back along the fingers (toward the robot) ... (0.12 is out of
# reach at the outer slots)
SIDE_TRAVEL_DZ = float(os.environ.get("STUDIO_SIDE_TRAVEL_DZ", "0.25"))  # (0.20 until 2026-11-28: the hand edge passed 14.5 cm over the counter and knocked the 15 cm snack tin) side grasp: travel height of the object point above the counter. The palm-vertical hand
# reaches ~5 cm below it: at 0.14 the fingertips knocked the 13 cm chip tube over (sim seed 6)
SIDE_PLACE_X = float(os.environ.get("STUDIO_SIDE_PLACE_X", "0.0"))  # user 2026-11-28: in the middle of the tray (0.14 before). side grasp: place this far from the tray centre toward the active arm. At the centre the arm
# needs joint 2 ~0.13 rad and stalls ~5 cm above the floor (arm contact in sim: joint 1 stuck at -5.41 rad); out here
# the pose matches the grasp pose (joint 2 ~0.45), which tracks fine.
CAN_RELEASE_DZ = float(os.environ.get("STUDIO_CAN_RELEASE_DZ", "-0.025"))
SIDE_RELEASE_DZ = -0.003  # side grasp: item base target this far above the tray floor when the hand opens. User
# (2026-11-28): set the can down with its whole bottom on the floor before letting go. The target is 3 mm below the
# floor, so the arm presses the base flat (the relax step in the sim then takes the stored push out before opening).
SIDE_LIFT = 0.10  # side grasp: lift of the object point before carrying (item base 10 cm above the counter)
SIDE_MID_OUT = 0.08  # L-shaped approach: the forward leg runs this far out (the open thumb sticks out ~5 cm toward the
# item and caught the cola's rim at 0.05, 2026-11-28)
SIDE_OUT = 0.05  # ... and this far out along the palm normal, so the open hand clears the item and its neighbours
# IK starts for the side grasp (right arm, found by a random-restart scan of ik_side; the left arm mirrors them)
SIDE_SEEDS = [np.r_[-5.935, 0.021, 1.034, -1.357, -1.365, -0.553],
              np.r_[-5.743, 0.090, 0.886, -1.271, -1.170, -0.652],
              np.r_[-6.020, 0.245, 1.221, -1.475, -1.241, -0.531],
              np.r_[-5.925, 0.107, 1.410, -1.300, -1.380, -0.259],
              np.r_[-5.753, 0.218, 1.192, -1.205, -1.178, -0.428]]


def side_seeds(side):
    """IK starts for the side grasp. The U8 arms are mirror images in joint space too (both ready poses have the same
    joint values), so the left arm uses the right arm's seeds; a random-restart search for the left arm found another
    IK branch whose approach behind the row was unreachable near the inner slot."""
    extra = K.N_CHAIN - len(SIDE_SEEDS[0])  # U8 forearm version (+ yellowarm_joint6): 0 before the wrist
    return SIDE_SEEDS if extra <= 0 else [np.r_[v[:-1], np.zeros(extra), v[-1:]] for v in SIDE_SEEDS]


def _upright_joint_move(q0, p1, side, hz, max_tilt=np.radians(10)):
    """Min-jerk joint-space move to the side-grasp pose at p1 (slowed like a loaded move), accepted only if the held
    item stays upright (grasp-frame z within max_tilt of vertical) all the way."""
    q1, pe, tilt, _ = ik(side, p1, q0=q0, mode="side_held")
    if pe > 3e-3 or tilt > 0.1:
        return None
    seg = P.joint_traj(q0, q1, hz, min_s=max(0.6, _seconds(P.KIN.palm(side, dict(zip(P.KIN.chain(side), q0)))[0], p1,
                                                            SPEED_LOADED)))
    names, sgn, up = P.KIN.chain(side), P.KIN._index_up(side), np.array([0.0, 0.0, 1.0])
    for q in seg:
        _, R = P.KIN.palm(side, dict(zip(names, q)))
        if abs(np.arccos(np.clip(sgn * R[:, 2] @ up, -1, 1)) - K.SIDE_PALM_TILT) > max_tilt:
            return None
    return seg


def _plan_side(item_pos, key, hz):
    tilt0 = K.SIDE_PALM_TILT
    if key in CAN_KEYS and os.environ.get("STUDIO_SIDE_PALM_TILT_DEG"):  # debug: palm tilted down for cans
        K.SIDE_PALM_TILT = np.radians(float(os.environ["STUDIO_SIDE_PALM_TILT_DEG"]))
    off0 = K.GRASP_OBJ_OFFSET  # ik_side reads it at call time: this item's object point for the whole plan
    dx, dy = SIDE_OBJ_OFF.get(key, (0.0, 0.0))
    if key in CAN_KEYS and os.environ.get("STUDIO_SIDE_CAN_OFF"):  # debug: try a can offset "dx,dy"
        dx, dy = map(float, os.environ["STUDIO_SIDE_CAN_OFF"].split(","))
    K.GRASP_OBJ_OFFSET = (off0[0] + dx, off0[1] + dy, off0[2])
    try:
        return _plan_side_once(item_pos, key, hz)
    finally:
        K.GRASP_OBJ_OFFSET = off0
        K.SIDE_PALM_TILT = tilt0


def _plan_side_once(item_pos, key, hz):
    """Human-style side grasp (EgoDex): turn the palm vertical high above the counter, come down beside the item on
    the robot's side, move in horizontally along the palm normal, (close), lift, carry over the tray, lower, (open),
    back out horizontally, then up. Same segment names as the top-down plan."""
    side = side_of(item_pos)
    g = grasp_center(item_pos, key)
    q_g, pe, tilt, load = ik(side, g, mode="side")
    if pe > 3e-3 or tilt > 0.1:
        return None, f"side grasp IK ({pe * 1000:.1f} mm, tilt {np.degrees(tilt):.0f} deg)"
    _, Rg = P.KIN.palm(side, dict(zip(P.KIN.chain(side), q_g)))
    n = Rg[:, 1] * [1, 1, 0]
    n /= np.linalg.norm(n)  # palm normal (horizontal, toward the item)
    f = Rg[:, 0] * [1, 1, 0]
    f /= np.linalg.norm(f)  # finger direction (forward)
    # the open hand comes in diagonally from behind and outside: back along the fingers, out along the palm normal
    pre = g - SIDE_BACK * f - SIDE_OUT * n
    ready = ready_pos(side)
    # travel height: the palm-vertical hand cannot reach the top-grasp Z_SAFE near the middle; it travels BEHIND the
    # row (back to the pre-grasp's y first, then across), so it never passes over an item
    top = max(TABLE_TOP + SIDE_TRAVEL_DZ, pre[2])
    # planned backwards from the grasp pose, so the whole approach stays on the grasp's IK branch (planned forwards,
    # the line behind the row fell off it near the left inner slot and jumped joints 1 and 3 by pi)
    q_pre, pe, tilt, _ = ik(side, pre, q0=q_g, mode="side")
    if pe > 3e-3 or tilt > 0.1:
        return None, "side pre-grasp IK"
    # the palm turns at the ready height (well above the item tops), then the hand goes back behind the row, down to
    # the travel height and across: in the first sim run turning at travel height beside the row moved an item 12 cm
    back = _path(q_pre, [pre, [pre[0], pre[1], top], [ready[0], pre[1], top], [ready[0], pre[1], ready[2]],
                         [ready[0], ready[1], ready[2]]], hz, side=side, mode="side")
    if back is None:
        return None, "side transit IK"
    path = back[::-1][1:] + [q_pre]  # forwards: ready (palm vertical) ... pre-grasp
    turn = P.joint_traj(ready_pose(side), back[-1], hz)  # palm down -> palm vertical, beside the row
    transit = list(turn) + path
    # horizontal approach, L-shaped: forward while still SIDE_OUT out to the side, then straight in along the palm
    # normal. The diagonal line pushed the can forward with the thumb web and tipped it (cola 8-19 deg, 2026-11-28)
    mid = g - SIDE_MID_OUT * n
    if key in CAN_KEYS:
        # the user's V (open thumb points along the palm normal, fingers straight forward: a ~90 deg V, FK): the can
        # must come into the V along its bisector. Along the palm normal it brushed past the open thumb tip
        # (~0.6 cm, GUI 2026-11-28). The hand ends with the can in the corner (object point SIDE_OBJ_OFF).
        u = f + n
        mid = g - SIDE_MID_OUT * u / np.linalg.norm(u)
    d1 = cart_smooth(transit[-1], pre, mid, 0.7 / SPEED_SCALE, hz, side, "side")
    d2 = cart_smooth(d1[-1], mid, g, 0.8 / SPEED_SCALE, hz, side, "side") if d1 is not None else None
    if d2 is None:
        return None, "side approach IK"
    down = d1 + d2
    # lift only SIDE_LIFT (the palm-vertical hand cannot reach the top-grasp carry height over the tray), then back
    # straight toward the robot out of the row before going across to the tray, which stands in front of the row
    carry_z = g[2] + SIDE_LIFT
    # lift with the grasp heading: with the heading free the hand turned ~15 deg about the vertical while lifting, and
    # as the grasp point is 3.5 cm ahead of the can's axis the fingers swung off the can (sim, 2026-11-28). The turn
    # toward the tray happens in the carry, with the item clear of the counter.
    up = None
    for mode_up in ("side", "side_held"):
        up = cart_smooth(down[-1], g, np.array([g[0], g[1], carry_z]),
                         _seconds(g, [g[0], g[1], carry_z], SPEED_LOADED), hz, side, mode_up)
        if up is not None:
            break
    if up is None:
        return None, "side lift IK"
    tx = TRAY[0] + (SIDE_PLACE_X if side == "right" else -SIDE_PLACE_X)
    ty = TRAY[1] + float(os.environ.get("STUDIO_SIDE_PLACE_DY", "0.0"))  # (was -0.02) open fingers point at the row: keep the tips 3+ cm short of it
    over_tray = np.array([tx, ty, carry_z])
    carry = _path(up[-1], [[g[0], g[1], carry_z], [g[0], TRAY[1], carry_z], over_tray], hz, SPEED_LOADED, side, "side_held")
    if carry is None:  # the straight line needs a heading flip on the way: joint-space move high above the counter
        carry = _upright_joint_move(up[-1], over_tray, side, hz)
    if carry is None:
        return None, "side carry IK"
    # place, do not drop (fizzy drinks foam): the item base stops SIDE_RELEASE_DZ above the tray floor
    # cans ride up in the closing hand (~1.5-3 cm, sim 2026-11-28): plan deeper, the sim stops lowering on contact
    release = np.array([tx, ty, TRAY[2] + 0.004 + SIDE_Z[key] + (CAN_RELEASE_DZ if key in CAN_KEYS else SIDE_RELEASE_DZ)])
    # heading stays free (side_held): the grasp heading reaches only the last ~1 cm above the tray floor here
    lower = cart_smooth(carry[-1], over_tray, release, _seconds(over_tray, release, SPEED_LOADED), hz, side, "side_held")
    if lower is None:
        return None, "side lower IK"
    _, Rr = P.KIN.palm(side, dict(zip(P.KIN.chain(side), lower[-1])))
    nr = Rr[:, 1] * [1, 1, 0]
    nr /= np.linalg.norm(nr)
    # the hand opens in place (sim), then the palm backs off sideways and lifts. Withdrawing with curled fingers dragged
    # cans along and tipped them; opening with the fingers aimed diagonally at the row poked the soda (2026-11-26)
    back = release - 0.06 * nr
    retreat = _path(lower[-1], [release, back, back + [0.0, 0.0, 0.06]], hz, 0.1 * SPEED_SCALE, side, "side_held")  # slow, out, up
    if retreat is None:
        return None, "side retreat IK"
    loads = [P.KIN.gravity_load(side, dict(zip(P.KIN.chain(side), q))).max()
             for q in transit + down + up + carry + lower]
    if max(loads) > P.LOAD_MAX:
        return None, f"gravity load {max(loads):.2f}"
    return {"side": side, "transit": transit, "down": down, "up": up, "carry": carry, "lower": lower,
            "retreat": retreat, "grasp_point": g, "max_load": float(max(loads)), "grasp_mode": "side"}, ""


def plan_episode(item_pos, key, hz=25.0):
    """Expert plan: up / across / down to the pre-grasp -> descend -> (close) -> lift -> across over the tray -> lower
    -> (open) -> retreat. Every segment is a straight palm-down line; travel happens at Z_SAFE. Upright cylinders take
    the human side grasp instead when the human-derived expert is on (grasp_mode, _plan_side)."""
    if grasp_mode(key) == "side":
        return _plan_side(item_pos, key, hz)
    if key not in TOP_GRASP or K.SYNERGY != "egodex_v2":
        return _plan_down(item_pos, key, hz)
    off0 = K.GRASP_OBJ_OFFSET
    K.GRASP_OBJ_OFFSET = TOP_OBJ_OFFSET  # ik_down reads it at call time
    try:
        plan, why = _plan_down(item_pos, key, hz)
    finally:
        K.GRASP_OBJ_OFFSET = off0
    if plan:
        plan["grasp_mode"] = "top"
    return plan, why


def _plan_down(item_pos, key, hz):
    side = side_of(item_pos)
    g = grasp_center(item_pos, key)
    pre = g + [0.0, 0.0, P.PRE_DZ]
    ready = ready_obj_point(side)
    top = max(Z_SAFE, pre[2])
    transit = _path(ready_pose(side), [ready, [ready[0], ready[1], top], [pre[0], pre[1], top], pre], hz, side=side)
    if transit is None:
        return None, "transit IK"
    down = cart_smooth(transit[-1], pre, g, 1.0 / SPEED_SCALE, hz, side)
    if down is None:
        return None, "descent IK"
    carry_z = max(Z_SAFE, g[2] + CARRY_DZ)
    up = cart_smooth(down[-1], g, np.array([g[0], g[1], carry_z]), _seconds(g, [g[0], g[1], carry_z], SPEED_LOADED), hz,
                     side)
    if up is None:
        return None, "lift IK"
    over_tray = np.array([TRAY[0], TRAY[1], carry_z])
    carry = _path(up[-1], [[g[0], g[1], carry_z], over_tray], hz, SPEED_LOADED, side)
    if carry is None:
        return None, "carry IK"
    q_tray = carry[-1]
    release = np.array([TRAY[0], TRAY[1], TRAY[2] + 0.004 + top_grasp_z(key) + RELEASE_DZ])
    lower = cart_smooth(q_tray, over_tray, release, _seconds(over_tray, release, SPEED_LOADED), hz, side)
    if lower is None:
        return None, "lower IK"
    retreat = cart_smooth(lower[-1], release, release + [0.0, 0.0, 0.08], 1.2 / SPEED_SCALE, hz, side)  # slow: do not drag the item
    if retreat is None:
        return None, "retreat IK"
    loads = [P.KIN.gravity_load(side, dict(zip(P.KIN.chain(side), q))).max()
             for q in transit + down + up + carry + lower]
    if max(loads) > P.LOAD_MAX:
        return None, f"gravity load {max(loads):.2f}"
    return {"side": side, "transit": transit, "down": down, "up": up, "carry": carry,
            "lower": lower, "retreat": retreat, "grasp_point": g, "max_load": float(max(loads))}, ""


def sample_layout(rng):
    """Random order of the four items in the slots (+ jitter), the requested item and the request text."""
    order = list(rng.permutation(len(ITEM_KEYS)))
    items = {}
    for slot, idx in enumerate(order):
        x = SLOT_X[slot] + rng.uniform(-JITTER[0], JITTER[0])
        y = SLOT_Y + rng.uniform(-JITTER[1], JITTER[1])
        items[ITEM_KEYS[idx]] = {"pos": np.array([x, y, TABLE_TOP]), "yaw": float(rng.uniform(-0.3, 0.3))}
    target = TARGET_KEYS[int(rng.integers(len(TARGET_KEYS)))]
    it = ITEMS[target]
    text = TEMPLATES[int(rng.integers(len(TEMPLATES)))].format(x=it["names"][int(rng.integers(len(it["names"])))])
    return items, target, text


def selftest(n):
    t = time.time()
    print("ready", {s: np.round(ready_pose(s), 3).tolist() for s in K.SIDES}, f"({time.time() - t:.1f}s)")
    ok, why_all = 0, {}
    per_slot = {s: [0, 0] for s in range(len(SLOT_X))}
    for s in range(n):
        rng = np.random.default_rng(s)
        items, target, text = sample_layout(rng)
        slot = int(np.argmin([abs(items[target]["pos"][0] - x) for x in SLOT_X]))
        t = time.time()
        plan, why = plan_episode(items[target]["pos"], target)
        per_slot[slot][1] += 1
        if plan:
            ok += 1
            per_slot[slot][0] += 1
        else:
            why_all[why] = why_all.get(why, 0) + 1
        print(f"seed {s} {target:5s} slot {slot} '{text}': " + (
            f"OK steps {sum(len(plan[k]) for k in ('transit', 'down', 'up', 'carry', 'lower', 'retreat'))}"
            f" load {plan['max_load']:.2f}" if plan else f"REJECT {why}") + f" ({time.time() - t:.1f}s)")
    print(f"{ok}/{n} feasible; per slot (ok/total): {per_slot}; rejects: {why_all}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args()
    selftest(a.n)
