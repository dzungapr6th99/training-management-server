"""Pick-and-place expert of the TwinBelt robot, shared by Isaac Sim (twinbelt_shop_sim.py) and MuJoCo (twinbelt_mujoco.py).

Planning is twinbelt_plan.py; this file plays a plan step by step on a simulator `Z` (the shop2_sim interface: control_step, item_positions, tgt,
q_full, ...). Call bind(Z) once, then episode(seed).
"""
import json
import os
from pathlib import Path

import dual_orca_kin as K
import numpy as np
import shop2_reach as SRCH
import twinbelt_cabinet as CAB
import twinbelt_side as SIDE
from twinbelt_plan import LIFT, PRE, STEP, UNDER_TOP, WAIST, Planner, rot2, shop_boxes

Z = PLAN = HZ = None
WAIST_V = 0.50             # rad/s: peak of the smooth turn (joint limit 0.584)
WAIST_KP, WAIST_KD = 20000.0, 1500.0   # Nm/rad, Nms/rad (force limit = URDF effort)
# ORCA wrist: the rig's 2 Nm/rad lets the hand's own weight (0.42 kg) bend it 7-9 deg, the fingertips then landed on the item's
# lid. The real wrist is a position servo that holds its angle; same torque limit as before.
WRIST_KP, WRIST_KD = 40.0, 2.0
TOP_OFF = SRCH.TOP_OBJ_OFFSET
FRONT = (0.19, 0.57)       # world y of the front counter slab
R_MAX = 0.84               # m from the waist axis: further away joint1 cannot hold the arm (twinbelt_plan.J1_SHARE)
PITCH = 20.0               # deg: fingers below level
# Grasp of each item: fingerprint side of thumb, index and middle finger flat on the item (solved by twinbelt_pad_grasp.py). off: grasp point on
# the item's axis in the grasp frame (m; z for the right arm, mirrored for the left), under: that point under the item's top (m), pitch: fingers
# below level (deg), open / closed: hand joints (rad), boxes also psi / face: turn of the hand against the box (rad). A list = alternatives in order.
GRIP = json.loads(Path(os.environ.get("TWINBELT_GRIPS", "").strip() or Path(__file__).resolve().parent / "data/twinbelt_grips.json").read_text(encoding="utf-8"))
# Side grasp, palm upright (twinbelt_side.py; Dung 2026-12-13): the cans, as in the v1-v3 data of the old robot. Hand: "can_side" of
# twinbelt_grips.json (twinbelt_side_grasp.py: four finger pads flat on the can, the thumb opposite). TWINBELT_SIDE_KEYS="" = everything from above, as shop2_twinbelt_v1.
SIDE_KEYS = tuple(k for k in os.environ.get("TWINBELT_SIDE_KEYS", "coca_cola,pepsi,lime_soda").split(",") if k)
# Items taken out of the cabinets (twinbelt_cabinet.py), all with the can_side grip. Not in: yakult (slips, 2/6 in MuJoCo), water bottle (4/6, falls on the
# way back from the lower shelf), boxes.
CABINET_KEYS = tuple(k for k in os.environ.get("TWINBELT_CABINET_KEYS", "coca_cola,pepsi,lime_soda,brown_coffee").split(",") if k)
# Which item of a row: the one at its end on the free side of the hand (lowest y), always. "near" = nearest the waist axis, as shop2_twinbelt_v1:
# that was nearly always the MIDDLE one, with two neighbours in the way; the policy trained on it got 7/26 of the middle and 7/9 of the end items.
PICK = os.environ.get("TWINBELT_PICK", "end")
SHIFT_X, SHIFT_Y, YAW_RAND = (0.0, 0.025), 0.03, np.radians(8)   # m away from the counter edge, m along it, rad: see layout()
HAND_V = 2.0               # rad/s
OPEN_S, CLOSE_S, HOLD_S = 0.8, 0.9, 1.0


def in_cabinet():
    """the scene with the two open cabinets (twinbelt_cabinet.py) instead of the side counters."""
    return bool(getattr(Z, "LAYOUT", {}).get("cabinet"))


def PLAIN_TOP():
    K.set_side_hand(False, top=True)


def bind(sim, raise_paths=None):
    global Z, PLAN, HZ
    Z, HZ = sim, sim.HZ
    PLAIN_TOP()
    PLAN = Planner(Z.KIN, Z.TOP, CAB.planner_boxes(Z.BAY_HALF, Z.STAND, Z.TOP) if in_cabinet() else shop_boxes(Z.STAND, Z.BAY_HALF))
    PLAN._raise.update(raise_paths or {})
    full, hand = Z.syn_to_full, np.array(["joint" not in n and "wrist" not in n for n in Z.ALL])
    hand &= np.array([n.startswith(("left_", "right_")) for n in Z.ALL])

    def smooth_hand(a14, base):
        """commands of the finger joints change by at most HAND_V: the open shape of the next item came as one jump of up to 1 rad."""
        q = full(a14, base)
        q[hand] = base[hand] + np.clip(q[hand] - base[hand], -HAND_V / HZ, HAND_V / HZ)
        return q

    Z.syn_to_full = smooth_hand
    for sd in Z.SIDES:
        PLAN.raise_path(sd, K.grasp_pose(0.0, sd))


def spot_range(key):
    """allowed distance of the set-down spot ahead of the waist axis: the whole item on the slab."""
    r = Z.item_radius(key) + 0.012
    return FRONT[0] + r - Z.STAND[1], FRONT[1] - r - Z.STAND[1]


def layout(rng):
    """shop2_sim's layout (types shuffled over the slots), changed for this robot (Dung 2026-12-12):
    - snack boxes turned 90 deg, narrow side along the counter edge, two of them 16 cm apart (three do not fit): the hand can only grip
      their 4.6 cm width that way round;
    - the two clusters beside the robot shifted as a block and every item turned a little, per seed: without it a target stood on the same
      spot in every episode."""
    slot_type, pos, yaw = Z.shuffle_layout(rng)
    for s, key in slot_type.items():
        ids = [n for n in range(Z.ITEM_KEY.index(key), Z.ITEM_KEY.index(key) + 6) if pos[n, 2] > 0]
        if key == "snack_box":
            ids.sort(key=lambda n: pos[n, 1])
            x, y = pos[ids, 0].mean(), Z.SLOT_C[s][1]
            pos[ids[1]] = [Z.PARK_X + 0.12 * (ids[1] % 12), 0.12 * (ids[1] // 12), Z.PARK_Z + 0.001]
            pos[ids[0], :2], pos[ids[2], :2] = (x, y - 0.08), (x, y + 0.08)
            yaw[ids] += np.pi / 2
            ids = [ids[0], ids[2]]
        yaw[ids] += rng.uniform(-YAW_RAND, YAW_RAND, len(ids))
        if -0.6 < Z.SLOT_C[s][1] < -0.3:
            out = 1 if Z.SLOT_C[s][0] > 0 else -1
            pos[ids, :2] += [out * rng.uniform(*SHIFT_X), rng.uniform(-SHIFT_Y, SHIFT_Y)]
    return slot_type, pos, yaw


def pick_target(seed, target="", only=(), sides=()):
    """Layout of the seed and the wanted item: the end item (PICK) of every cluster the arm gets to with the waist; one cluster at random."""
    rng = np.random.default_rng(seed)
    if in_cabinet():
        return pick_in_cabinet(rng, target, only, sides)
    slot_type, pos, yaw = layout(rng)
    cand = []
    for s, key in slot_type.items():
        if key not in GRIP or (target and key != target) or (only and key not in only) or (sides and Z.SLOT_WING[s] not in sides):
            continue
        ids = [Z.ITEM_KEY.index(key) + i for i in range(6)]
        d = {n: float(np.linalg.norm(pos[n, :2] - Z.STAND)) for n in ids if pos[n, 2] > 0}
        n_t = min(d, key=lambda n: pos[n, 1]) if PICK == "end" and d else min(d, key=d.get, default=None)
        if n_t is not None and d[n_t] <= R_MAX and (PICK != "end" or pos[n_t, 1] - Z.STAND[1] > -0.2):
            cand.append((key, n_t, Z.SLOT_WING[s]))
    if not cand:
        return None
    key, n_t, side = cand[int(rng.integers(len(cand)))]
    return pos, yaw, key, n_t, side


def pick_in_cabinet(rng, target, only, sides):
    """as pick_target: side grasp only (CABINET_KEYS), the front-row item on the free side of the hand."""
    slot_type, pos, yaw = CAB.layout(rng, Z.TYPES, Z.ITEM_KEY, Z.BAY_HALF, lambda n: [Z.PARK_X + 0.12 * (n % 12), 0.12 * (n // 12), Z.PARK_Z + 0.001])
    cand = []
    for s, key in slot_type.items():
        side = CAB.SLOTS[s][0]
        if key not in CABINET_KEYS or (target and key != target) or (only and key not in only) or (sides and side not in sides):
            continue
        n_t = CAB.target_of([n for n in range(len(pos)) if Z.ITEM_KEY[n] == key and pos[n, 2] > 0], pos, side)
        if np.linalg.norm(pos[n_t, :2] - Z.STAND) <= CAB.R_MAX:
            cand.append((key, n_t, side))
    if not cand:
        return None
    key, n_t, side = cand[int(rng.integers(len(cand)))]
    return pos, yaw, key, n_t, side


def task_text(seed, key, side):
    """the request, worded by SHOP2_PROMPT: zones | loc_grasp | loc (twinbelt_cabinet.task_text, shop2_sim.zone_task)."""
    if in_cabinet():
        return CAB.task_text(CAB.slot_types(seed, list(Z.TYPES)), {k: t[0][0] for k, t in Z.TYPES.items()}, key, Z.PROMPT_STYLE)
    return Z.zone_task(seed, key, "top")


def grips(key):
    g = GRIP.get(key, [])
    return [g] if isinstance(g, dict) else list(g)


def set_hand(key, side, alt=0):
    """hand shape of the top grasp of this item (approved shapes of shop2_sim); returns the object point in the grasp frame."""
    PLAIN_TOP()
    op, cl, off = K.EGODEX_OPEN_OVERRIDE, K.EGODEX_CLOSED_OVERRIDE, TOP_OFF
    if key == "snack_box":
        op["thumb_dip"] = 0.0
        cl.update(Z.SNACK_THUMB["4m"])
        for f, (o, c) in Z.SNACK_MCP.items():
            op[f"{f}_pip"] = cl[f"{f}_pip"] = 0.0
            op[f"{f}_mcp"], cl[f"{f}_mcp"] = o, c
    if key in Z.TRIPOD_KEYS:
        op["thumb_dip"] = cl["thumb_dip"] = 0.0
        K.free_fingers(("ring", "pinky"))
        for j, v in Z.TRIPOD_SPREAD.items():
            op[j] = cl[j] = v
        cl["thumb_abd"] = Z.TRIPOD_THUMB_ABD
        off = (TOP_OFF[0], TOP_OFF[1], TOP_OFF[2] + (-Z.TRIPOD_SHIFT if side == "left" else Z.TRIPOD_SHIFT))
    g = grips(key)[alt] if grips(key) else {}
    op.update(g.get("open", {}))
    cl.update(g.get("closed", {}))
    if "off" in g:
        off = (g["off"][0], g["off"][1], g["off"][2] * (-1 if side == "left" else 1))
    K.DOWN_PITCH = np.radians(g.get("pitch", PITCH))
    return off


def set_side_hand():
    """open / closed hand of the side grasp; returns the can's axis in the grasp frame."""
    K.set_side_hand(True, can=True)
    g = GRIP["can_side"]
    K.EGODEX_OPEN_OVERRIDE.update(g["open"])
    K.EGODEX_CLOSED_OVERRIDE.update(g["closed"])
    return tuple(g["off"])


def make_plan(key, n_t, side, pos, yaw):
    """plan with the first grip of the item that works (boxes have one per pair of faces). The plan remembers it: plan["alt"]."""
    if in_cabinet():
        others = [(pos[n, :2] - Z.STAND, Z.item_radius(Z.ITEM_KEY[n]), pos[n, 2] + Z.TYPES[Z.ITEM_KEY[n]][2]) for n in range(len(pos))
                  if n != n_t and abs(pos[n, 2] - pos[n_t, 2]) < 0.1 and np.linalg.norm(pos[n, :2] - pos[n_t, :2]) < 0.45]
        off = set_side_hand()
        K.DOWN_HEADING = None
        return CAB.plan(PLAN, side, pos[n_t, :2] - Z.STAND, CAB.shelf_of(pos[n_t, 2]), Z.TOP, Z.BAY_HALF, Z.STAND, K.grasp_pose(0.0, side), K.grasp_pose(1.0, side),
                        off, others, spot_range(key), Z.TYPES[key][3])
    others = [(pos[n, :2] - Z.STAND, Z.item_radius(Z.ITEM_KEY[n]), Z.TOP + Z.TYPES[Z.ITEM_KEY[n]][2]) for n in range(len(pos))
              if n != n_t and pos[n, 2] > Z.TOP - 0.5 and np.linalg.norm(pos[n, :2] - pos[n_t, :2]) < 0.45]
    if key in SIDE_KEYS:
        off = set_side_hand()
        K.DOWN_HEADING = None
        return SIDE.plan(PLAN, side, pos[n_t, :2] - Z.STAND, Z.TOP, K.grasp_pose(0.0, side), K.grasp_pose(1.0, side), off, others, spot_range(key), Z.TYPES[key][3])
    whys = []
    w0 = K.W_HEADING
    for alt, g in enumerate(grips(key) or [{}]):
        off, head = set_hand(key, side, alt), None
        if "psi" in g:     # box: the hand turns with its faces. psi: from the faces to the finger row, seen from above (mirrored on the left)
            face = yaw[n_t] + g.get("face", 0.0) + (g["psi"] if side == "right" else -g["psi"])
            head = lambda a, f=face: (np.cos(f - a), np.sin(f - a))  # noqa: E731
        o, why = PLAN.plan(side, pos[n_t, :2] - Z.STAND, Z.TOP + Z.TYPES[key][2], K.grasp_pose(0.0, side), K.grasp_pose(1.0, side),
                           off, others, head, spot_range(key), Z.TYPES[key][3], g.get("under", UNDER_TOP))
        whys.append(why)
        if o is not None:
            o["alt"] = alt
            break
    K.W_HEADING = w0
    return o, "; ".join(whys)


def place_column(plan, held):
    """The set-down poses, moved so that the ITEM and not the hand's planned point comes down on the spot. Closing fingers drag the item
    toward the palm by a few cm, the same way every time."""
    col = plan["column_place"]
    g = plan["g_place"] - np.r_[held, 0.0]
    K.DOWN_HEADING, off, K.GRASP_OBJ_OFFSET = None, K.GRASP_OBJ_OFFSET, plan["off"]
    try:
        q, pe, tl = Z.KIN.ik_down(plan["side"], g, q0=col[0])
        new = PLAN._column(plan["side"], g, q) if pe < 3e-3 and tl < 0.1 else "out of reach"
    finally:
        K.GRASP_OBJ_OFFSET = off
    if isinstance(new, str) or np.max(np.abs(q - col[0])) > 0.35:
        print(f"[twin] set-down correction skipped ({new if isinstance(new, str) else 'far joint move'})", flush=True)
        return col
    return new


def episode(seed):
    sel = pick_target(seed, Z.args.target, Z.REACH_TARGETS, Z.REACH_SIDES)
    if sel is None:
        return None, {"ok": False, "fail_reason": "no wanted item in reach in this layout", "seed": int(seed), "target": None}
    pos, yaw, key, n_t, side = sel
    fail = lambda why: (None, {"ok": False, "fail_reason": why, "seed": int(seed), "target": key, "side": side})  # noqa: E731
    plan, why = make_plan(key, n_t, side, pos, yaw)
    if plan is None:
        print(f"[twin {seed}] {key} {side}: {why}", flush=True)
        return fail("no plan: " + why)
    # ---- reset, then plan again from where the items settled ----
    Z.YAW[0] = Z.YAW_WANT[0] = 0.0
    Z.set_items(pos, yaw)
    Z.place_robot(Z.STAND)
    Z.tray_prim.set_world_poses(positions=np.array([[0.0, 0.0, -5.0]]))
    Z.tgt[:] = [Z.HOME.get(n, 0.0) for n in Z.ALL]
    Z.send(Z.tgt, teleport=True)
    for _ in range(30):
        Z.simulation_app.update()
    Z.set_items(pos, yaw)
    for _ in range(40):
        Z.simulation_app.update()
    p_set, q_set = Z.item_positions()
    if Z.tilt_deg(q_set[n_t]) > Z.PLAN_MEASURED_TILT_MAX:
        return fail(f"item leans {Z.tilt_deg(q_set[n_t]):.0f} deg after the reset")
    pos = np.array(p_set, float)
    yaw = np.array([Z.quat_yaw(q) for q in q_set])
    plan, why = make_plan(key, n_t, side, pos, yaw)
    print(f"[twin {seed}] {key}#{n_t} {side} arm: {why}", flush=True)
    if plan is None:
        return fail("no plan at the settled pose: " + why)

    if hasattr(Z, "settle_camera"):
        Z.settle_camera()          # else the first recorded picture is an old view from outside
    REC = Z.REC
    REC.update({"on": bool(Z.args.record), "state": [], "state_full": [], "action": [], "action_full": [], "camera1": [], "marks": [],
                "last_a": np.zeros(2 * Z.BLK)})
    if Z.args.depth_memory:
        Z.depth_memory.clear()
        REC.update(depth_mm=[], depth_camera_to_world=[], memory_map=[], scanning=True)
    if Z.args.scene_labels:
        REC.update(obj_pose_robot=[], obj_bbox_head=[], head_camera_to_robot=[])
    task = task_text(seed, key, side)
    info = {"seed": int(seed), "task": task, "target": key, "item": int(n_t), "side": side, "grasp": plan.get("kind", "top"), "expert": "twinbelt_waist/1",
            "stand": [round(float(v), 3) for v in Z.STAND], "waist_pick_rad": round(plan["yaw"], 4),
            "waist_place_rad": round(plan["yaw_place"], 4), "lane_m": plan["lane"], "pick": PICK, "arm_twist_deg": round(plan["twist"], 1)}
    hang = {s: np.array([Z.HOME[n] for n in Z.KIN.chain(s)]) for s in Z.SIDES}
    idle = {s: np.r_[hang[s], 0.0] for s in Z.SIDES}
    iw = Z.idx[WAIST]

    def look():
        return Z.aim_item(Z.item_positions()[0][n_t])

    def arm(q, g, head=look):
        Z.control_step(Z.a14(side, q, g, idle), *(head() if callable(head) else head))

    def hold(q, g, s, head=look):
        for _ in range(int(round(s * HZ))):
            arm(q, g, head)

    def path(pts, g, head=look, min_s=0.8):
        for q in SRCH.path_traj(pts, HZ, Z.P.V_ARM, min_s=min_s):
            arm(q, g, head)

    def turn_waist(to, q, g, head=look):
        """min-jerk waist turn, the arm keeps its pose."""
        a = float(Z.tgt[iw])
        n = max(2, int(np.ceil(1.875 * abs(to - a) / WAIST_V * HZ)))
        for i in range(1, n + 1):
            t = i / n
            Z.YAW_WANT[0] = a + (to - a) * (10 * t ** 3 - 15 * t ** 4 + 6 * t ** 5)
            arm(q, g, head)
        hold(q, g, 0.3, head)
        Z.YAW[0] = float(to)

    def column(qs, g, per_cm):
        for q in qs:
            for _ in range(per_cm):
                arm(q, g)

    def moved_others():
        p = Z.item_positions()[0]
        o = [n for n in range(len(pos)) if n != n_t]
        return float(np.max(np.linalg.norm(p[o, :2] - pos[o, :2], axis=1)))

    def track(label):
        """real joints against the commanded ones, and the item in the hand (log only)."""
        q = Z.q_full()
        names = [x for x in Z.ALL if x.startswith(side + "_") and ("joint" in x or "wrist" in x)]
        e = {x.split("_", 1)[1].replace("yellowarm_", ""): round(float(np.degrees(q[Z.idx[x]] - Z.tgt[Z.idx[x]])), 1) for x in names}
        Wr, Wt = (Z.KIN.fk({**dict(zip(Z.ALL, v)), WAIST: 0.0}) for v in (q, Z.tgt))
        it = Z.item_positions()[0][n_t]
        it = np.r_[rot2(q[iw]).T @ (it[:2] - Z.STAND), Z.TOP + Z.TYPES[key][2]]
        tips = {f: (100 * (Wr[f"{side}_{f}"][:3, 3] - it)).round(1).tolist() for f in ("thumb_dp", "index_fingertip", "middle_fingertip", "ring_fingertip")}
        plan_ = {f: (100 * (Wt[f"{side}_{f}"][:3, 3] - it)).round(1).tolist() for f in tips}
        e["wrist_cmd"] = round(float(np.degrees(Z.tgt[Z.idx[side + "_wrist"]])), 1)
        palm = 100 * (Wr[f"{side}_palm"][:3, 3] - Wt[f"{side}_palm"][:3, 3])
        print(f"[twin] {label}: joint error deg {e}; palm off by {palm.round(1).tolist()} cm; tips to the item's top centre {tips} commanded {plan_}", flush=True)
        if hasattr(Z, "load"):
            print("       Nm used / limit:", Z.load([x for x in names]), flush=True)
            Z.picture(f"{seed}_{label.replace(' ', '_').replace(',', '')}", Z.item_positions()[0][n_t] + [0, 0, 0.1])

    # ---- look for the item, then raise the arm ----
    cabinet_ = in_cabinet()
    wing = np.array([(-1 if side == "left" else 1) * (Z.BAY_HALF + 0.15), -0.43 if cabinet_ else -0.15, 1.35])
    for aim in (lambda: Z.aim_angles(wing), look):
        for _ in range(300):
            w = aim()
            Z.control_step(None, *w)
            if abs(Z.tgt[Z.idx[Z.PAN]] - w[0]) < 0.01 and abs(Z.tgt[Z.idx[Z.TILT]] - w[1]) < 0.01:
                break
    REC["scanning"] = False
    Z.stage_mark("found")
    PLAIN_TOP()
    up_path = PLAN.raise_path(side, K.grasp_pose(0.0, side))
    cabinet = plan.get("kind") == "cabinet"
    sideways = cabinet or plan.get("kind") == "side"
    if sideways:
        set_side_hand()
        col, over = plan["up"] if cabinet else plan["way"]["lift"], plan["out"]
    else:
        set_hand(key, side, plan["alt"])
        col, over = plan["column"], plan["out"]
    ready = up_path[-1]
    k_pre = int(round(PRE / STEP))
    path(up_path, 0.0)
    Z.stage_mark("ready")
    turn_waist(plan["yaw"], ready, 0.0)
    Z.stage_mark("turned")
    path(over, 0.0)
    track("high over the item")
    if cabinet:
        column(plan["into_path"][1:], 0.0, 2)
    elif sideways:
        column(plan["way"]["down"][::-1][1:], 0.0, 1)
        track("beside the item")
        column(plan["way"]["slide"][::-1][1:], 0.0, 2)
    else:
        column(col[k_pre:][::-1], 0.0, 1)
        track("pre-grasp")
        column(col[:k_pre][::-1], 0.0, 2)
    hold(col[0], 0.0, 0.2)
    p = Z.item_positions()[0]
    pushed = float(np.linalg.norm(p[n_t, :2] - pos[n_t, :2]))
    track("over the item, open")
    Z.stage_mark("closing")
    n = int(CLOSE_S * HZ)
    for i in range(1, n + 1):
        arm(col[0], i / n)
    hold(col[0], 1.0, HOLD_S)
    drag = Z.item_positions()[0][n_t, :2] - pos[n_t, :2]
    track("closed")
    Z.stage_mark("closed")
    column(col[1:4], 1.0, 3)
    track("3 cm up")
    column(col[4:], 1.0, 3)
    if cabinet:                  # straight back out, then up
        column(plan["back"], 1.0, 3)
        col = [*col, *plan["back"]]
    hold(col[-1], 1.0, 0.3)
    track("lifted")
    z_up, tilt_up = Z.item_state(n_t)
    z_shelf = plan.get("shelf", Z.TOP)
    z_up = round(z_up - 100 * (z_shelf - Z.TOP), 1)
    Z.stage_mark("lifted")
    print(f"[twin] waist {np.degrees(Z.q_full()[iw]):+.1f} (plan {np.degrees(plan['yaw']):+.1f}) deg; item pushed {100 * pushed:.1f} cm "
          f"before closing, lifted {z_up:.1f} cm, tilt {tilt_up} deg; others {100 * moved_others():.1f} cm", flush=True)
    info.update(lift_cm=z_up, lift_tilt_deg=tilt_up, close_drag_m=round(float(np.linalg.norm(drag)), 4))
    if cabinet:              # item against the hand's own grasp point: the hand is not over the planned point any more
        now = Z.KIN.fk({**dict(zip(Z.ALL, Z.tgt)), WAIST: 0.0})[f"{side}_palm"][:3, 3]
        at_g = Z.KIN.fk(dict(zip(Z.KIN.chain(side), plan["q"])))[f"{side}_palm"][:3, 3]
        moved_hand = (now - at_g)[:2]
    else:
        moved_hand = np.zeros(2)
    held = rot2(Z.q_full()[iw]).T @ (Z.item_positions()[0][n_t, :2] - Z.STAND) - plan["g"][:2] - moved_hand   # item in the hand against the planned point
    print(f"[twin] closing dragged the item {100 * np.linalg.norm(drag):.1f} cm; held {np.round(100 * held, 1).tolist()} cm off the planned point (right, ahead)", flush=True)
    out_cm = 100 * float(np.linalg.norm(Z.item_positions()[0][n_t, :2] - pos[n_t, :2]))
    if z_up < (0.5 * 100 * CAB.LIFT_IN if cabinet else 0.5 * 100 * LIFT) or (cabinet and out_cm < 8):
        REC["on"] = False
        info.update(ok=False, fail_reason=f"not lifted ({z_up:.1f} cm)", others_moved_m=round(moved_others(), 4))
        return None, info
    # ---- the waist alone carries the item to the front counter ----
    turn_waist(plan["yaw_place"], col[-1], 1.0)
    Z.stage_mark("turned_back")
    way_p = SIDE.set_down(PLAN, plan, held, K.grasp_pose(0.0, side)) if sideways else None
    col_p = way_p["lift"] if sideways else place_column(plan, held)
    path([col[-1], col_p[-1]], 1.0, min_s=0.4)
    column(col_p[::-1][1:], 1.0, 2)
    hold(col_p[0], 1.0, 0.4)
    p_low = Z.item_positions()[0][n_t].copy()
    Z.stage_mark("lowered")
    n = int(OPEN_S * HZ)
    for i in range(1, n + 1):
        arm(col_p[0], 1.0 - i / n)
    hold(col_p[0], 0.0, 0.3)
    Z.stage_mark("opened")
    if sideways:
        column(way_p["slide"][1:], 0.0, 2)
        column(way_p["down"][1:], 0.0, 1)
        path([way_p["down"][-1], *plan["out_place"][::-1]], 0.0)
    else:
        column(col_p[1:], 0.0, 2)
        path([col_p[-1], *over[::-1]], 0.0)
    pf, qf = Z.item_positions()
    spot = Z.STAND + plan["spot"]
    dist, tilt, moved = float(np.linalg.norm(pf[n_t, :2] - spot)), float(Z.tilt_deg(qf[n_t])), moved_others()
    on_top = abs(float(pf[n_t, 2]) - Z.TOP) < 0.02 or tilt > 20.0
    Z.stage_mark("placed")
    reasons = [r for r, bad in ((f"{100 * dist:.0f} cm from the spot", dist > Z.PLACE_OK_M), (f"tilt {tilt:.0f} deg", tilt > 20.0),
                                ("not standing on the counter", not on_top),
                                (f"others moved {100 * moved:.1f} cm", moved > Z.OTHERS_OK_M)) if bad]
    print(f"[twin] lowered {100 * np.linalg.norm(p_low[:2] - spot):.1f} cm from the spot; placed {100 * dist:.1f} cm, tilt {tilt:.0f} deg; "
          f"others max {100 * moved:.1f} cm", flush=True)
    info.update(ok=not reasons, fail_reason="; ".join(reasons), place_dist_m=round(dist, 4), tilt_deg=round(tilt, 1),
                others_moved_m=round(moved, 4))
    # ---- back to the front, arm down ----
    turn_waist(0.0, ready, 0.0, (0.0, 0.3))
    path(up_path[::-1], 0.0, (0.0, 0.3))
    hold(hang[side], 0.0, 0.6, (0.0, 0.3))
    REC["on"] = False
    return (dict(REC) if (info["ok"] or Z.KEEP_FAILS) else None), info


def safe_episode(seed):
    """one seed; hand shape and object point are restored for the next one."""
    try:
        return episode(seed)
    finally:
        Z.REC["on"] = False
        K.DOWN_HEADING, K.GRASP_OBJ_OFFSET, K.DOWN_PITCH = None, Z.OFF_BASE, np.radians(PITCH)
        PLAIN_TOP()


EVAL_ITEMS = ("coca_cola", "pepsi", "lime_soda", "milk_carton", "snack_box", "yakult", "brown_coffee")   # items of shop2_twinbelt_v1


def eval_task(seed, target=""):
    """Scene and request for shop2_sim.evaluate_policy, built as episode() builds them; None where the expert has no plan.
    Without a wanted item the seeds go round the items, and a layout the expert cannot do is replaced by the next one of that seed
    (seed + 1e6 k), so N seeds give N valid episodes with the same number per item."""
    if target or Z.REACH_TARGETS:
        return eval_scene(seed, target)
    for k in range(60):
        ep = eval_scene(seed + 1_000_000 * k, EVAL_ITEMS[seed % len(EVAL_ITEMS)])
        if ep is not None:
            print(f"[twin] eval seed {seed}: layout seed {seed + 1_000_000 * k}", flush=True)
            ep["seed"] = seed
            return ep
    return None


def eval_scene(seed, target):
    sel = pick_target(seed, target, Z.REACH_TARGETS, Z.REACH_SIDES)
    if sel is None:
        return None
    pos, yaw, key, n_t, side = sel
    try:
        plan, _ = make_plan(key, n_t, side, pos, yaw)
    finally:
        K.DOWN_HEADING, K.GRASP_OBJ_OFFSET, K.DOWN_PITCH = None, Z.OFF_BASE, np.radians(PITCH)
        PLAIN_TOP()
    if plan is None:
        return None
    return {"seed": seed, "pos": pos, "yaw": yaw, "key": key, "n_t": n_t, "side": side, "task": task_text(seed, key, side), "grasp": plan.get("kind", "top")}
