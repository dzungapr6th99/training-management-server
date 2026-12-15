"""Reach of the shop v3 expert from the user's key poses (Robot Poser, 2026-12-03).

The user set two key poses of the left arm in Isaac Sim (scripts/data/shop2_arm_poses.json):
  pose_1  shoulder back, elbow bent (hand up beside the chest)
  pose_2  arm forward, hand above the wing, the V between thumb and index opening forward
and asked: from there, bring the hand to the item with the opening of the V pointing at it.

V of the hand: the user's own open V grasp (human_synergy_side_can.json "open"). Its vertex is the web between the
thumb and the index finger (midpoint of the thumb_mp and index_pp joints), its axis the bisector of the directions to the
thumb tip and the index tip; both are fixed in the grasp frame (KIN.palm) for that hand shape.
Reach rule (user 2026-12-03, after tries with the hand rolled about the V axis and with the forearm aimed at the item
looked wrong): the hand does not turn. From pose_2 it keeps exactly that orientation and only translates: to BACK behind
the item on pose_2's V axis, then straight in along it, so the open V always faces the item (Reach._plan).
The right arm mirrors the left with the same joint values (FK: right palm(q) = left palm(q) with x -> -x).
Current MODE "level" (user 2026-12-03, after the reach above): the elbow still goes back as in pose_2, but the elbow ->
hand sweep is level and the whole forearm and hand stay over the counter top (checked on the URDF collision meshes;
SLSQP from scipy, so it runs in Isaac Sim's python).

Kinematics only (numpy + dual_orca_kin): shop2_sim imports it, and it runs offline for checks:
  python shop2_reach.py   (with the STUDIO_* env of shop2_sim)
"""
import json
import os
import xml.etree.ElementTree as ET

import dual_orca_kin as K
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
POSES = os.path.join(HERE, "data", "shop2_arm_poses.json")
KEY_POSES = ("pose_1", "pose_2")
KEY_PALM = os.path.join(HERE, "data", "shop2_key_palm_targets.json")  # palm of the key poses on the 5-DOF arm
V_OPEN = json.load(open(os.path.join(HERE, "data", "human_synergy_side_can.json"), encoding="utf-8"))["open"]
BACK = 0.10  # m: the approach starts this far back along the V axis, then slides straight in
SEAT = 0.03  # m: item surface to the V vertex when the hand stops (at 0.5 cm the index knuckles were 1 cm inside the can
#               and shoved it, sim 2026-12-03; at 3 cm they just touch and the closing fingers wrap it)
EDGE_X = 0.60  # m: |x| from which the counter (inner edge 0.65) is under the hand, with a margin for the link bodies
CLEAR = 0.028  # m: hand / wrist joint centres this far above the counter top at the edge (wrist caught at 1.3 cm, user 2026-12-03)
INDEX_IN = 0.015  # m: the index finger's joints this far below the item top (user 2026-12-03: all five fingers on the item,
#                   the index was sticking out over the top with the grasp at +8 cm on a 12 cm can)
TIP_FLOOR = 0.005  # m: closed fingertips (joint centres) above the counter top
MODE = os.environ.get("SHOP2_REACH_MODE", "side")  # "side": user 2026-12-04, the old yellow-orca shop side grasp;
#                "level"  # "level": user 2026-12-03, the forearm sweeps level at the item's height (vertex_ik level=True);
#                "forearm": the hand fixed on the forearm as in pose_2 (_plan_fore); "translate": pose_2's hand translated
LEVEL_BACK = 0.06  # m: the level approach's run-in (10 cm back the shoulder reaches its -45 deg limit, IK 2026-12-03)
COUNTER_EDGE = 0.65  # m: |x| of the wings' inner edge (robot frame x = world x, the stand is on the centre line)
MESH_CLEAR = 0.01  # m, level mode: every collision-mesh point of the forearm, wrist and open hand over the counter this
#                  far above its top (user 2026-12-03: with only the elbow joint at the item height the forearm tube,
#                  9 cm thick, went 3 cm into the counter and the reach failed)
LEVEL_SLOPE_W = float(os.environ.get("SHOP2_LEVEL_SLOPE_W", "1.0"))  # cost weight of sin(forearm slope)^2 (vs rad^2)
# MODE "side" (user 2026-12-04: grasp as in the old yellow-orca shop scene, dual_orca_shop_plan._plan_side; the two
# Robot Poser poses only set the arm's approach, their wrists do not matter): palm vertical facing the robot's middle,
# fingers forward, index on top (Kin.ik_side); the open hand starts SIDE_BACK back along the fingers and SIDE_OUT out
# along the palm normal, goes forward while SIDE_MID_OUT out along the V bisector, then straight in.
SIDE_BACK, SIDE_OUT, SIDE_MID_OUT = 0.08, 0.05, 0.08  # m, as dual_orca_shop_plan
def chain_vec(v, fill=0.0):
    """A [joint1..5, wrist] vector of the 5-DOF U8 arm fitted to this embodiment's chain: on an arm with more joints
    (U8 forearm version: + yellowarm_joint6) the extra joints go before the wrist with `fill` (2026-12-12)."""
    v = np.asarray(v, float)
    extra = K.N_CHAIN - len(v)
    return v if extra <= 0 else np.r_[v[:-1], np.full(extra, fill), v[-1:]]


SIDE_SEEDS = [np.r_[-5.935, 0.021, 1.034, -1.357, -1.365, -0.553], np.r_[-5.743, 0.090, 0.886, -1.271, -1.170, -0.652],
              np.r_[-6.020, 0.245, 1.221, -1.475, -1.241, -0.531], np.r_[-5.925, 0.107, 1.410, -1.300, -1.380, -0.259],
              np.r_[-5.753, 0.218, 1.192, -1.205, -1.178, -0.428]]  # dual_orca_shop_plan.SIDE_SEEDS (both arms)
SIDE_SEEDS = [chain_vec(v) for v in SIDE_SEEDS]
SIDE_STEP = 0.01  # m between approach waypoints
# Top grasp (user 2026-12-04: the snack box, long, is out of reach from the side: take it from above, palm down, with
# the human top-grasp data, egodex_synergy_top_v2.json). Same as shop2_sim's main expert: Kin.ik_down with the fingers
# DOWN_PITCH below level (shop2_sim sets K.DOWN_PITCH) and dual_orca_shop_plan.TOP_OBJ_OFFSET; grip 3.5 cm under the
# top; the hand comes straight down from TOP_PRE_DZ above.
# user 2026-12-04: round items from the side, boxes (rectangular footprint) from above; the data may carry both grasps
# of every item (shop2_sim --grasp both). SHOP2_TOP_KEYS = the items whose preferred grasp is the top grasp.
TOP_GRASP_KEYS = tuple(k for k in os.environ.get("SHOP2_TOP_KEYS", "snack_box,milk_carton").split(",") if k)
TOP_OBJ_OFFSET = (-0.030, 0.030, 0.0)
# fingers left straight and out of the grasp, per item and grasp (user 2026-12-04: the small yakult from above with
# thumb + index + middle, from the side with thumb + index)
FREE_FINGERS = ({"yakult": {"top": ("ring", "pinky"), "side": ("middle", "ring", "pinky")}}
                if os.environ.get("SHOP2_FREE_FINGERS", "0") == "1" else {})  # off: back to the approved run
TOP_UNDER = float(os.environ.get("SHOP2_TOP_UNDER", "0.035"))  # m; 2026-12-12 env for the U8 forearm trials
TOP_PRE_DZ = 0.10
SIDE_RAISE = (0.0, 0.005, 0.01, 0.015, 0.02, 0.025)  # m: side grasp point raised in turn until it plans
if K.N_ARM > 5:  # U8 forearm version (2026-12-12): at the 1.00 m counter the outer cans need ~3 cm more (IK error
    SIDE_RAISE = SIDE_RAISE + (0.03, 0.035)  # falls 6.7 mm per cm raised); the item-top check still applies
SIDE_TOP_IN = 0.025
SIDE_SEED_SET = os.environ.get("SHOP2_SIDE_SEEDS", "old")  # old: dual_orca_shop_plan.SIDE_SEEDS (the branch the user approved); near: around pose_2
SIDE_PLACE_TOL = 8e-3  # m: side place at the reach limit (IK 5.5 mm short at 1.10 m): the item drops < 1 cm  # m: ... while it stays this far under the item top
TOP_BRANCH_W = chain_vec([2.0, 2.0, 1.5, 1.0, 1.0, 0.5], 1.0)  # joint-distance weights: the grasp IK branch nearest pose_2
PLACE_LIFT = 0.12  # m: the item is lifted this much before it is carried to the place spot
PLACE_DZ = 0.005  # m: item base above the counter when the hand opens
SIDE_TOL = float(os.environ.get("SHOP2_SIDE_TOL", "5e-3"))  # m: object-point IK error accepted (at the 1.10 m counter the side grasp reaches within 3-4 mm)
SIDE_FLOOR = float(os.environ.get("SHOP2_SIDE_FLOOR", "-0.002"))  # m: lowest collision-mesh point over the counter vs its top (the old grasp's hand edge ~5.5 cm under the object point)
LEVEL_RAISE = (0.015, 0.025, 0.005, 0.035)  # m over the item's side-grasp height, tried in order (_plan_level)
LEVEL_TOP_IN = 0.025  # m: the V vertex at least this far below the item top
LEVEL_MAX_JUMP = 0.45  # rad: most any joint may change between two consecutive waypoints
LEVEL_STEP = 0.12  # rad: most a joint may change between two approach waypoints (3 mm apart)
LEVEL_V_TILT = 0.15  # level mode: |z| of the V opening's unit axis (~9 deg off level)
LEVEL_INDEX_IN = 0.006  # m: the index joints this far below the item top (the hand spans ~10 cm, thumb to index)
APPROACH = "vee"  # heading of the last BACK m: "forearm" or "vee" (the V opening; along the forearm the fingers,
#                   54 deg off it, swept into the can and pushed it 23-51 cm, sim 2026-12-03)
SHIFT_FORE = float(os.environ.get("SHOP2_SHIFT_FORE", "0.035"))  # m, the SHIFT of the forearm reach
IK_TOL = [3e-3, 0.03]  # m, rad: the hand on pose_2's pose; shop2_sim --at-grasp loosens it to show a near-miss grasp
SHIFT = 0.02  # m: the hand sideways toward the bay (thumb and index straddle the item, the pinky clears the outer row)


def load_key_poses(kin, side, path=POSES):
    """pose_1, pose_2 as 6-chain vectors for `side` (wrist 0). The poses were set on the left arm; the right arm takes
    the same values (mirror)."""
    P = json.load(open(path, encoding="utf-8"))["poses"]
    out = []
    for nm in KEY_POSES:
        j = {k.rsplit("/", 1)[-1].replace("left_", ""): v for k, v in P[nm]["joints"].items()}
        out.append(np.array([j.get(n.replace(f"{side}_", ""), 0.0) for n in kin.chain(side)], float))
    cache = os.path.join(HERE, "data", f"shop2_key_poses_{len(kin.chain(side))}chain_{side}.json")
    if K.N_ARM > 5 and os.path.isfile(cache):  # solved once below (~2 min a side)
        c = json.load(open(cache, encoding="utf-8"))
        # the turning-dock URDF (..._Yaw, 2026-12-12) is the same arm on a dock joint at the origin: same key poses
        if c.get("chain") == kin.chain(side) and c.get("urdf") in (K.DUAL_URDF.name, K.DUAL_URDF.name.replace("_Yaw", "")):
            return [np.array(c["poses"][nm], float) for nm in KEY_POSES]
    if K.N_ARM > 5 and os.path.isfile(KEY_PALM):
        # 2026-12-12, U8 forearm version (+ yellowarm_joint6, hand 17 cm further from joint5): the approved joint values
        # put the palm 10-17 cm further out; solve each key pose so the palm is where the approved poses had it
        T = json.load(open(KEY_PALM, encoding="utf-8"))["sides"][side]
        for i, nm in enumerate(KEY_POSES):
            rng = np.random.default_rng(7)
            best = None
            for s0 in [out[i]] + [out[i] + rng.normal(0.0, 0.5, K.N_CHAIN) for _ in range(24)]:
                q, pe, re = kin.ik(side, np.array(T[nm]["pos"]), np.array(T[nm]["R"]), q0=s0, rest=out[i], w_rest=0.05,
                                   iters=400)
                cost = pe + 0.05 * re + 0.002 * float(np.abs(q - out[i]).sum())
                if pe < 3e-3 and re < 0.03 and (best is None or cost < best[0]):
                    best = (cost, q, pe, re)
            if best is None:  # closest palm position, then orientation
                q, pe, re = min((kin.ik(side, np.array(T[nm]["pos"]), np.array(T[nm]["R"]), q0=s0, iters=400)
                                 for s0 in [out[i]] + [out[i] + rng.normal(0.0, 0.5, K.N_CHAIN) for _ in range(24)]),
                                key=lambda r: r[1] + 0.05 * r[2])
            else:
                q, pe, re = best[1:]
            if pe < 1e-2 and re < 0.15:
                out[i] = q
            else:
                print(f"[keypose] {side} {nm}: palm IK off by {100 * pe:.1f} cm / {re:.3f} rad, joint values kept", flush=True)
            if pe >= 3e-3 or re >= 0.03:
                print(f"[keypose] {side} {nm}: palm {100 * pe:.1f} cm / {re:.3f} rad from the approved pose", flush=True)
        json.dump({"urdf": K.DUAL_URDF.name, "chain": kin.chain(side), "poses": {nm: q.tolist() for nm, q in zip(KEY_POSES, out)}},
                  open(cache, "w", encoding="utf-8"), indent=1)
    return out


def v_frame(kin, side):
    """(vertex, axis) of the open V in the grasp frame of `side`."""
    q = {f"{side}_{j}": v for j, v in V_OPEN.items()}
    W = kin.fk(q)
    p, R = kin.palm(side, q, W)
    pos = lambda l: W[f"{side}_{l}"][:3, 3]  # noqa: E731
    web = 0.5 * (pos("thumb_mp") + pos("index_pp"))
    a, b = pos("thumb_dp") - web, pos("index_fingertip") - web
    v = a / np.linalg.norm(a) + b / np.linalg.norm(b)
    v /= np.linalg.norm(v)
    return R.T @ (web - p), R.T @ v


def _stl(path):
    """vertices (unique) of a binary or ASCII STL."""
    b = open(path, "rb").read()
    if b[:5] == b"solid" and b"facet" in b[:300]:
        v = [list(map(float, ln.split()[1:])) for ln in b.decode().splitlines() if ln.strip().startswith("vertex")]
        return np.unique(np.round(np.array(v), 4), axis=0)
    n = int(np.frombuffer(b[80:84], np.uint32)[0])
    a = np.frombuffer(b[84:84 + n * 50], dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
    return np.unique(np.round(a["v"].reshape(-1, 3).astype(float), 4), axis=0)


def arm_meshes(side, step=3):
    """collision-mesh vertices (link frame) of the elbow (link4), forearm (link5, tower) and the hand, every step-th."""
    root = ET.parse(str(K.DUAL_URDF)).getroot()
    base = os.path.dirname(str(K.DUAL_URDF))
    out = {}
    for ln in root.findall("link"):
        n, c = ln.get("name"), ln.find("collision")
        if not n.startswith(f"{side}_") or c is None or c.find("geometry/mesh") is None:
            continue
        if "yellowarm_link" in n and n[-1] not in "456":  # link6: the U8 forearm version's gearbox output bracket
            continue
        m, o = c.find("geometry/mesh"), c.find("origin")
        if o is not None and any(float(t) for t in o.get("rpy", "0 0 0").split()):
            raise ValueError(f"{n}: rotated collision origin not handled")
        xyz = np.array(list(map(float, o.get("xyz", "0 0 0").split()))) if o is not None else np.zeros(3)
        v = _stl(os.path.join(base, m.get("filename"))) * np.array(list(map(float, m.get("scale", "1 1 1").split())))
        out[n] = (v + xyz)[::step]
    return out


BODY_MARGIN = 0.015  # m: arm collision meshes keep this far from the robot's stand / head boxes
# Other items as planner input (user 2026-12-09: "give the IK the other items so it does not knock them over").
# Reach.obstacles = [(name, centre_xy robot frame, yaw, (half_x, half_y) or radius, z_bottom, z_top), ...] set by the sim
# (SHOP2_AVOID_ITEMS); None = no check (every older task). A plan whose arm / hand collision mesh comes within
# ITEM_MARGIN of one is refused, and the side grasp then tries the palm heading turned by SIDE_HEADINGS_DEG.
ITEM_MARGIN = float(os.environ.get("SHOP2_ITEM_MARGIN", "0.005"))
SIDE_HEADINGS_DEG = (0.0, 25.0, -25.0, 45.0, -45.0)


def body_boxes():
    """The robot's own stand (user 2026-12-04: "put the robot's stand in", the arm hit it on the way down and
    sometimes on the way in): the dual_base collision boxes of the URDF (base frame, axis-aligned, no rotation) and
    one box around the pan/tilt head (pan_link at 1.524 m, both head links, any pan). Returns [(name, centre, half)]."""
    root = ET.parse(str(K.DUAL_URDF)).getroot()
    out = []
    for ln in root.findall("link"):
        if ln.get("name") != "dual_base":
            continue
        for c in ln.findall("collision"):
            g, o = c.find("geometry/box"), c.find("origin")
            if g is None:
                continue
            if o is not None and any(float(t) for t in o.get("rpy", "0 0 0").split()):
                raise ValueError(f"{c.get('name')}: rotated stand box not handled")
            xyz = np.array(list(map(float, o.get("xyz", "0 0 0").split()))) if o is not None else np.zeros(3)
            out.append((c.get("name"), xyz, np.array(list(map(float, g.get("size").split()))) / 2))
    out.append(("pan_tilt_head", np.array([0.0, 0.0275, 1.565]), np.array([0.125, 0.125, 0.055])))
    return out


def arm_meshes_body(side, step=3):
    """collision-mesh vertices (link frame) of every link of `side` past the shoulder (link2..link5, tower, hand)."""
    root = ET.parse(str(K.DUAL_URDF)).getroot()
    base = os.path.dirname(str(K.DUAL_URDF))
    out = {}
    for ln in root.findall("link"):
        n, c = ln.get("name"), ln.find("collision")
        if not n.startswith(f"{side}_") or c is None or c.find("geometry/mesh") is None:
            continue
        if n.endswith(("yellowarm_link0", "yellowarm_link1")):
            continue
        m, o = c.find("geometry/mesh"), c.find("origin")
        if o is not None and any(float(t) for t in o.get("rpy", "0 0 0").split()):
            raise ValueError(f"{n}: rotated collision origin not handled")
        xyz = np.array(list(map(float, o.get("xyz", "0 0 0").split()))) if o is not None else np.zeros(3)
        v = _stl(os.path.join(base, m.get("filename"))) * np.array(list(map(float, m.get("scale", "1 1 1").split())))
        out[n] = (v + xyz)[::step]
    return out


def path_traj(qs, hz, v_arm, min_s=1.0):
    """Min-jerk timing along a joint-space polyline qs (arc length), duration from the joint velocity limits (1.4x)."""
    qs = [np.asarray(q, float) for q in qs]
    seg = [float(np.max(np.abs(b - a) / v_arm)) for a, b in zip(qs, qs[1:])]
    T = max(min_s, 1.4 * sum(seg))
    cum = np.r_[0.0, np.cumsum([float(np.linalg.norm(b - a)) for a, b in zip(qs, qs[1:])])]
    n = max(2, int(round(T * hz)))
    s = np.linspace(0, 1, n + 1)[1:]
    s = (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5) * cum[-1]
    out = []
    for x in s:
        k = min(int(np.searchsorted(cum, x, side="right")) - 1, len(qs) - 2)
        f = (x - cum[k]) / max(cum[k + 1] - cum[k], 1e-12)
        out.append(qs[k] + (qs[k + 1] - qs[k]) * min(max(f, 0.0), 1.0))
    return out


class Reach:
    def __init__(self, kin):
        self.kin = kin
        self.vf = {s: v_frame(kin, s) for s in K.SIDES}
        self.keys = {s: load_key_poses(kin, s) for s in K.SIDES}
        self.mesh = {s: arm_meshes(s, 9) for s in K.SIDES} if MODE in ("level", "side") else {}  # for the IK barrier
        self.mesh_chk = {}  # finer, loaded on the first check
        self.floor = None  # counter top, set by plan()
        self.top = False  # True while planning / checking a top grasp (open hand = the human top-grasp open hand)
        self.obstacles = None  # other items (see ITEM_MARGIN); None: not checked
        self.hd_rot = 0.0  # rad: side-grasp palm heading turned from the default (kept for plan_place)

    def open_hand(self, side):
        """hand joints of the open hand of the current grasp: the user's V (side) or the human top-grasp open hand."""
        if self.top:
            return K.grasp_pose(0.0, side)
        return {f"{side}_{j}": v for j, v in V_OPEN.items()}

    def mesh_low(self, side, q, hand=None, fine=False, W=None):
        """lowest collision-mesh point (elbow, forearm, hand) over the counter (|x| >= COUNTER_EDGE), at chain joints q
        with the hand joints `hand` (default: the open V)."""
        if fine and side not in self.mesh_chk:
            self.mesh_chk[side] = arm_meshes(side, 2)
        if W is None:
            d = dict(zip(self.kin.chain(side), q))
            d.update(hand if hand is not None else self.open_hand(side))
            W = self.kin.fk(d)
        best = 9.0
        for n, v in (self.mesh_chk if fine else self.mesh)[side].items():
            if n in W:
                p = v @ W[n][:3, :3].T + W[n][:3, 3]
                p = p[np.abs(p[:, 0]) >= COUNTER_EDGE - 0.005]
                if len(p):
                    best = min(best, float(p[:, 2].min()))
        return best

    def body_pen(self, side, q, hand=None, W=None):
        """deepest point of the arm (link2 .. hand collision meshes) inside the robot's stand / head boxes grown by
        BODY_MARGIN, at chain joints q (hand joints `hand`, default the open hand): (depth m, "link/box"); 0 = clear."""
        if not hasattr(self, "body"):
            self.body = body_boxes()
            self.body_mesh = {}
        if side not in self.body_mesh:
            self.body_mesh[side] = arm_meshes_body(side, 3)
        if W is None:
            d = dict(zip(self.kin.chain(side), q))
            d.update(hand if hand is not None else self.open_hand(side))
            W = self.kin.fk(d)
        best, what = 0.0, ""
        for n, v in self.body_mesh[side].items():
            if n not in W:
                continue
            p = v @ W[n][:3, :3].T + W[n][:3, 3]
            for bn, c, h in self.body:
                d = np.min(h + BODY_MARGIN - np.abs(p - c), axis=1)
                k = int(np.argmax(d))
                if d[k] > best:
                    best, what = float(d[k]), f"{n.replace(side + '_', '')}/{bn}"
        return best, what

    def items_pen(self, side, q, hand=None, W=None):
        """deepest point of the arm / hand collision meshes inside another item (self.obstacles, grown by ITEM_MARGIN)
        at chain joints q, hand joints `hand` (default the open hand): (depth m, "link/item"); 0 = clear."""
        if not self.obstacles:
            return 0.0, ""
        if side not in self.mesh_chk:
            self.mesh_chk[side] = arm_meshes(side, 2)
        if W is None:
            d = dict(zip(self.kin.chain(side), q))
            d.update(hand if hand is not None else self.open_hand(side))
            W = self.kin.fk(d)
        best, what = 0.0, ""
        for n, v in self.mesh_chk[side].items():
            if n not in W:
                continue
            p = v @ W[n][:3, :3].T + W[n][:3, 3]
            for name, c, yaw, ext, z0, z1 in self.obstacles:
                pz = p[(p[:, 2] > z0) & (p[:, 2] < z1 + ITEM_MARGIN)]
                if not len(pz):
                    continue
                dxy = pz[:, :2] - np.asarray(c)
                if np.isscalar(ext):  # round item
                    dep = ext + ITEM_MARGIN - np.linalg.norm(dxy, axis=1)
                else:  # box, turned by yaw
                    cy, sy = np.cos(yaw), np.sin(yaw)
                    lx, ly = dxy[:, 0] * cy + dxy[:, 1] * sy, -dxy[:, 0] * sy + dxy[:, 1] * cy
                    dep = np.minimum(ext[0] + ITEM_MARGIN - np.abs(lx), ext[1] + ITEM_MARGIN - np.abs(ly))
                k = int(np.argmax(dep))
                if dep[k] > best:
                    best, what = float(dep[k]), f"{n.replace(side + '_', '')}/{name}"
        return best, what

    def items_hit(self, side, qs, hand=None):
        """the deepest items_pen over joint waypoints qs: None when clear, else "link/item x.x cm"."""
        if not self.obstacles:
            return None
        worst = max((self.items_pen(side, q_, hand=hand) for q_ in qs), key=lambda r: r[0])
        return None if worst[0] <= 0 else f"{worst[1]} {100 * worst[0]:.1f} cm"

    def vee(self, side, q):
        """world-frame (robot base) V vertex and axis at chain joints q."""
        p, R = self.kin.palm(side, dict(zip(self.kin.chain(side), q)))
        w, v = self.vf[side]
        return p + R @ w, R @ v

    def low_z(self, side, q, edge=EDGE_X):
        """lowest point of the hand and wrist (joint bodies of the open V hand, the wrist and the tower) at or past
        the counter edge (|x| >= edge), robot frame (the stand is on the centre line, so x is the world x)."""
        d = dict(zip(self.kin.chain(side), q))
        d.update({f"{side}_{j}": v for j, v in V_OPEN.items()})
        W = self.kin.fk(d)
        zs = [M[2, 3] for k, M in W.items()
              if k.startswith(f"{side}_") and "yellowarm" not in k and abs(M[0, 3]) >= edge]
        return min(zs) if zs else 9.0

    def finger_z(self, side, q):
        """(highest index-finger joint, lowest fingertip) of the closed hand at chain joints q."""
        d = dict(zip(self.kin.chain(side), q))
        d.update(K.grasp_pose(1.0, side))
        W = self.kin.fk(d)
        return (max(W[f"{side}_index_{l}"][2, 3] for l in ("pp", "mp", "ip")),
                min(W[f"{side}_{f}_fingertip"][2, 3] for f in ("index", "middle", "ring", "pinky")))

    def plan(self, side, centre, radius, n_in=20, floor_z=None, clear=CLEAR, top_z=None):
        """Joint waypoints pose_1, pose_2, pre-grasp (pose_2's hand BACK behind the item), then n_in straight steps in.
        centre: item centre at grasp height, robot frame. floor_z: counter top; the grasp point is raised until every
        hand / wrist point at the counter edge stays `clear` above it along the whole move from pose_2 (user
        2026-12-03: the wrist caught the counter edge, 1 cm above the top). top_z: item top; refused if the index
        finger would come over it. Returns (dict, "ok") or (None, reason)."""
        centre = np.asarray(centre, float).copy()
        self.floor = floor_z
        if MODE == "level" and floor_z is not None:
            return self._plan_level(side, centre, radius, n_in, floor_z, top_z)
        if MODE == "side":  # counter at 1.10 m (IK 2026-12-04): 5 cm over the counter is 0.5-1 mm out of reach with
            # the approach; 1.5-2 cm higher solves to 1-1.5 mm. Raised while 2.5 cm stay under the item top.
            whys = []
            for rot in (SIDE_HEADINGS_DEG if self.obstacles else (0.0,)):  # other items: turn the palm heading
                self.hd_rot = np.radians(rot)
                wr = []
                for dz in SIDE_RAISE:
                    if dz > 0 and top_z is not None and centre[2] + dz > top_z - SIDE_TOP_IN:
                        break
                    out, why = self._plan_side(side, centre + np.array([0.0, 0.0, dz]), floor_z)
                    if out is not None:
                        if rot:
                            why += f", palm heading turned {rot:+.0f} deg (other items)"
                        return out, why
                    wr.append(f"+{100 * dz:.1f} cm: {why}")
                whys.append((f"heading {rot:+.0f}: " if self.obstacles else "") + "; ".join(wr))
            self.hd_rot = 0.0
            return None, " | ".join(whys)
        for _ in range(8):
            out, why = (self._plan if MODE == "translate" else self._plan_fore)(side, centre, radius, n_in)
            if out is None or floor_z is None:
                return out, why
            q2 = out["pose_2"]
            leg = [q2 + (out["pre"] - q2) * t for t in np.linspace(0, 1, 11)[1:]]  # pose_2 itself is the user's
            low = min(self.low_z(side, q) for q in leg + out["approach"])
            ix, tip = self.finger_z(side, out["approach"][-1])
            lift = max(floor_z + clear - low, floor_z + TIP_FLOOR - tip)  # wrist over the edge, fingertips over the top
            if lift <= 1e-3:
                if top_z is not None and ix > top_z - INDEX_IN + 1e-3:
                    return None, (f"grasp point {centre[2] - floor_z:.3f} m up: the index finger would be over the "
                                  f"item top (wrist / fingertips over the counter)")
                out["centre"] = centre
                return out, why
            centre[2] += lift
        return None, "hand below the counter top"

    def plan_top(self, side, item_xy, floor_z, top_z):
        """Top grasp of the item standing at item_xy (robot frame): pose_1, pose_2, the pre-grasp TOP_PRE_DZ above the
        grasp point, then straight down. Needs K.set_side_hand(False, top=True) (the human top-grasp hand) while
        planning and playing. Returns (dict, why) like plan()."""
        q1, q2 = self.keys[side]
        g = np.r_[np.asarray(item_xy, float)[:2], top_z - TOP_UNDER]
        off0 = K.GRASP_OBJ_OFFSET
        K.GRASP_OBJ_OFFSET = TOP_OBJ_OFFSET  # ik_down reads it at call time
        self.top, self.floor = True, floor_z
        try:
            # the IK branch nearest pose_2 among the good ones (user 2026-12-04: the left arm swung through a far
            # branch, shoulder +137 deg, joint3 -278 deg, the palm 78 cm off the straight line and under the counter)
            best, good = None, []
            # seeds around pose_2 (SIDE_SEEDS were solved for the old shoulder range, joint1 near -5.9 rad)
            rng = np.random.default_rng(0)
            for s0 in [q2, q1] + [q2 + rng.normal(0.0, 0.35, K.N_CHAIN) for _ in range(10)]:
                q, pe, tl = self.kin.ik_down(side, g, q0=s0)
                if best is None or pe + 0.01 * tl < best[1] + 0.01 * best[2]:
                    best = (q, pe, tl)
                if pe <= 3e-3 and tl <= 0.1:
                    good.append((float(np.sum(np.abs(q - q2) * TOP_BRANCH_W)), q, pe, tl))
            q_g, pe, tl = min(good, key=lambda r: r[0])[1:] if good else best
            if pe > 3e-3 or tl > 0.1:
                return None, f"top grasp IK ({pe * 1000:.1f} mm, tilt {np.degrees(tl):.0f} deg)"
            path, q = [q_g], q_g
            k = int(np.ceil(TOP_PRE_DZ / SIDE_STEP))
            for t in np.linspace(0, 1, k + 1)[1:]:
                q, pe, tl = self.kin.ik_down(side, g + np.array([0.0, 0.0, TOP_PRE_DZ * t]), q0=q)
                if pe > 3e-3 or tl > 0.1:
                    return None, f"top descent IK ({pe * 1000:.1f} mm)"
                path.append(q)
            path = path[::-1]
            jump = max(float(np.max(np.abs(b_ - a_))) for a_, b_ in zip(path, path[1:]))
            if jump > LEVEL_MAX_JUMP:
                return None, f"descent joint jump {np.degrees(jump):.0f} deg"
            out = {"pose_1": q1, "pose_2": q2, "pre": path[0], "approach": path[1:], "centre": g, "top": True}
            hit = self.items_hit(side, path) or self.items_hit(side, path[-1:], hand=K.grasp_pose(1.0, side))
            if hit:
                return None, f"top: hand hits another item ({hit})"
            legq = [q2 + (path[0] - q2) * t for t in np.linspace(0, 1, 21)[1:]]
            if min(self.mesh_low(side, q_, fine=True) for q_ in legq) < floor_z + MESH_CLEAR:
                mid_ = self._leg(side, q2, path[0])
                if mid_ is None:
                    return None, "no clear move from pose_2 to above the item"
                out["leg"] = mid_
                pts = [q2] + mid_ + [path[0]]
                legq = [a_ + (b_ - a_) * t for a_, b_ in zip(pts, pts[1:]) for t in (0.25, 0.5, 0.75, 1.0)]
            m = min(min(self.mesh_low(side, q_, fine=True) for q_ in legq + path),
                    self.mesh_low(side, path[-1], hand=K.grasp_pose(1.0, side), fine=True))
            out["mesh_low"] = m - floor_z
            if m < floor_z + SIDE_FLOOR:
                return None, f"hand / forearm {100 * (floor_z - m):.1f} cm into the counter"
            return out, f"ok, top grasp {100 * TOP_UNDER:.1f} cm under the top, arm >= {100 * (m - floor_z):+.1f} cm over the counter"
        finally:
            K.GRASP_OBJ_OFFSET = off0
            self.top = False

    def plan_place(self, side, q_grasp, g, spot_xy, floor_z, lift=PLACE_LIFT, top=True, place_dz=PLACE_DZ):
        """After the hand closed at q_grasp with the object point at g: lift `lift` straight up, carry level to above
        spot_xy (robot frame, on the counter in front, user 2026-12-04: "pick it up and set it down in front"), lower
        until the item stands PLACE_DZ above the counter, open there, then leave: top grasp straight up, side grasp
        (top=False, palm vertical) back out the way the open V came in, then up. Returns (dict, why): up, carry, down,
        away (joint waypoints, the hand closed in up/carry/down, open in away)."""
        off0 = K.GRASP_OBJ_OFFSET
        if top:
            K.GRASP_OBJ_OFFSET = TOP_OBJ_OFFSET
        ik = (lambda o, q0: self.kin.ik_down(side, o, q0=q0)) if top else (lambda o, q0: self._side_ik(side, o, q0))
        tol = 3e-3 if top else SIDE_PLACE_TOL
        self.floor = floor_z
        try:
            hi_g = g + np.array([0.0, 0.0, lift])
            dst = np.r_[np.asarray(spot_xy, float)[:2], g[2] + place_dz]
            hi_d = dst + np.array([0.0, 0.0, lift])
            segs, q = {}, np.asarray(q_grasp, float)
            legs = [("up", g, hi_g), ("carry", hi_g, hi_d), ("down", hi_d, dst)]
            if top:
                legs.append(("away", dst, hi_d))
            rng = np.random.default_rng(0)
            for name, a, b in legs:
                k = max(2, int(np.ceil(np.linalg.norm(b - a) / SIDE_STEP)))
                pts = []
                if K.N_ARM > 5:  # U8 forearm version: solve the leg's end first, then seed each waypoint on the blend
                    q_end, best_e = None, None
                    for s0 in [q] + list(self.keys[side]) + [q + rng.normal(0.0, 0.3, K.N_CHAIN) for _ in range(3)]:
                        q_e, pe_e, tl_e = ik(b, s0)
                        e_ = pe_e + 0.01 * tl_e + 0.002 * float(np.abs(q_e - q).sum())
                        if pe_e <= tol and tl_e <= 0.1 and (best_e is None or e_ < best_e):
                            q_end, best_e = q_e, e_
                    q_start = q
                ok_blend = K.N_ARM > 5 and q_end is not None
                for t in np.linspace(0, 1, k + 1)[1:]:
                    if ok_blend:
                        q_b, pe_b, tl_b = ik(a + (b - a) * t, q_start + (q_end - q_start) * t)
                        if pe_b <= tol and tl_b <= 0.1 and float(np.max(np.abs(q_b - q))) <= LEVEL_MAX_JUMP:
                            q = q_b
                            pts.append(q)
                            continue
                    q_prev = q
                    q, pe, tl = ik(a + (b - a) * t, q_prev)
                    if (pe > tol or tl > 0.1) and K.N_ARM > 5:
                        # U8 forearm version (2026-12-12): the step-by-step IK of the redundant arm can stall on a
                        # joint limit; restart around the last waypoint, keep a solution without a joint jump
                        for _ in range(4):
                            q_, pe_, tl_ = ik(a + (b - a) * t, q_prev + rng.normal(0.0, 0.15, K.N_CHAIN))
                            if pe_ <= tol and tl_ <= 0.1 and float(np.max(np.abs(q_ - q_prev))) <= LEVEL_MAX_JUMP:
                                q, pe, tl = q_, pe_, tl_
                                break
                    if pe > tol or tl > 0.1:
                        return None, f"place {name} IK ({pe * 1000:.1f} mm)"
                    pts.append(q)
                segs[name] = pts
            if not top:  # out along the side approach (SIDE_BACK behind, SIDE_OUT off the palm), then up
                _, Rd = self.kin.palm(side, dict(zip(self.kin.chain(side), q)))
                n = Rd[:, 1] * [1, 1, 0]
                n /= np.linalg.norm(n)
                f = Rd[:, 0] * [1, 1, 0]
                f /= np.linalg.norm(f)
                # (back, out, up) scale of the way out; the U8 forearm version (2026-12-12, hand 17 cm further from
                # joint5) cannot pull the hand 8 cm back toward the body at the set-down spot: shorter ways out after
                # the approved one
                ways = [(1.0, 1.0, 1.0)] + ([(0.6, 1.0, 1.0), (0.4, 1.2, 0.7), (0.2, 1.4, 0.5)] if K.N_ARM > 5 else [])
                q_dst = q
                for wb, wo, wl in ways:
                    out_ = dst - wb * SIDE_BACK * f - wo * SIDE_OUT * n
                    pts, q, bad = [], q_dst, None
                    for a, b in ((dst, out_), (out_, out_ + np.array([0.0, 0.0, wl * lift]))):
                        k = max(2, int(np.ceil(np.linalg.norm(b - a) / SIDE_STEP)))
                        q_a, seg = q, []
                        for t in np.linspace(0, 1, k + 1)[1:]:
                            q, pe, tl = ik(a + (b - a) * t, q)
                            if pe > tol or tl > 0.1:
                                bad = f"place away IK ({pe * 1000:.1f} mm)"
                                break
                            seg.append(q)
                        if bad and K.N_ARM > 5:  # U8 forearm version: the leg's end solved first, waypoints on the blend
                            q_e = min((ik(b, s0) for s0 in [q_a] + list(self.keys[side]) + SIDE_SEEDS[:2]),
                                      key=lambda r_: r_[1] + 0.002 * float(np.abs(r_[0] - q_a).sum()))
                            if q_e[1] <= tol and q_e[2] <= 0.1:
                                seg, q, bad = [], q_a, None
                                for t in np.linspace(0, 1, k + 1)[1:]:
                                    q_n, pe, tl = ik(a + (b - a) * t, q_a + (q_e[0] - q_a) * t)
                                    if pe > tol or tl > 0.1 or float(np.max(np.abs(q_n - q))) > LEVEL_MAX_JUMP:
                                        bad = f"place away IK ({pe * 1000:.1f} mm, blend)"
                                        break
                                    q = q_n
                                    seg.append(q)
                        if bad:
                            break
                        pts += seg
                    if not bad:
                        break
                if bad:
                    return None, bad
                segs["away"] = pts
            path = [q_grasp] + segs["up"] + segs["carry"] + segs["down"] + segs["away"]
            jump = max(float(np.max(np.abs(b_ - a_))) for a_, b_ in zip(path, path[1:]))
            if jump > LEVEL_MAX_JUMP:
                return None, f"place joint jump {np.degrees(jump):.0f} deg"
            closed = K.grasp_pose(1.0, side)
            m = min(self.mesh_low(side, q_, hand=closed, fine=True) for q_ in path[:-len(segs["away"])])
            if m < floor_z + SIDE_FLOOR:
                return None, f"place: hand {100 * (floor_z - m):.1f} cm into the counter"
            hit = (self.items_hit(side, segs["up"] + segs["carry"] + segs["down"], hand=closed)
                   or self.items_hit(side, segs["away"]))
            if hit:
                return None, f"place: hand hits another item ({hit})"
            return segs, "ok"
        finally:
            K.GRASP_OBJ_OFFSET = off0

    def _side_ik(self, side, obj, q0):
        """Kin.ik_side with the palm normal pulled toward the robot's middle (+x for the left arm)."""
        hd = (1.0, 0.0) if side == "left" else (-1.0, 0.0)
        if self.hd_rot:  # other items in the way (see SIDE_HEADINGS_DEG)
            c_, s_ = np.cos(self.hd_rot), np.sin(self.hd_rot)
            hd = (c_ * hd[0] - s_ * hd[1], s_ * hd[0] + c_ * hd[1])
        return self.kin.ik_side(side, obj, q0=q0, heading=hd, w_head=0.02, iters=150 if K.N_ARM <= 5 else 200)

    def _plan_side(self, side, centre, floor_z):
        """MODE "side": see SIDE_BACK. Solved backwards from the grasp so the approach stays on the grasp's IK branch
        (as dual_orca_shop_plan); pose_2 -> pre-grasp is a joint move, replaced by clear waypoints (_leg) if the
        forearm or hand would dip into the counter."""
        q1, q2 = self.keys[side]
        g = np.asarray(centre, float)
        best = None
        rng = np.random.default_rng(0)
        seeds = [q1, q2] + (SIDE_SEEDS if SIDE_SEED_SET == "old" else [q2 + rng.normal(0.0, 0.35, K.N_CHAIN) for _ in range(10)])
        if K.N_ARM > 5:  # U8 forearm version (2026-12-12): the extra joint6 also tried bent, the grasp that keeps the
            # forearm / hand highest over the counter wins among those within tolerance (the 5-DOF arm: unchanged)
            seeds = seeds + [np.r_[s_[:5], j6, s_[6:]] for s_ in seeds[2:4] for j6 in (-0.4, 0.4)]
        for s0 in seeds:
            q, pe, tl = self._side_ik(side, g, s0)
            if K.N_ARM > 5 and floor_z is not None and pe <= SIDE_TOL and tl <= 0.1:
                low = self.mesh_low(side, q)
                if best is None or len(best) < 4 or low > best[3]:
                    best = (q, pe, tl, low)
            elif best is None or (len(best) < 4 and pe + 0.01 * tl < best[1] + 0.01 * best[2]):
                best = (q, pe, tl)
        q_g, pe, tl = best[:3]
        if pe > SIDE_TOL or tl > 0.1:
            return None, f"side grasp IK ({pe * 1000:.1f} mm, tilt {np.degrees(tl):.0f} deg)"
        _, Rg = self.kin.palm(side, dict(zip(self.kin.chain(side), q_g)))
        n = Rg[:, 1] * [1, 1, 0]
        n /= np.linalg.norm(n)  # palm normal, horizontal (toward the item)
        f = Rg[:, 0] * [1, 1, 0]
        f /= np.linalg.norm(f)  # fingers, horizontal
        u = (f + n) / np.linalg.norm(f + n)  # the open V's bisector
        mid = g - SIDE_MID_OUT * u
        pre = g - SIDE_BACK * f - SIDE_OUT * n
        path, q = [q_g], q_g
        for a, b in ((g, mid), (mid, pre)):
            k = max(2, int(np.ceil(np.linalg.norm(b - a) / SIDE_STEP)))
            for t in np.linspace(0, 1, k + 1)[1:]:
                q, pe, tl = self._side_ik(side, a + (b - a) * t, q)
                if pe > SIDE_TOL or tl > 0.1:
                    return None, f"side approach IK ({pe * 1000:.1f} mm)"
                path.append(q)
        path = path[::-1]
        out = {"pose_1": q1, "pose_2": q2, "pre": path[0], "approach": path[1:], "axis": u, "centre": g}
        jump = max(float(np.max(np.abs(b_ - a_))) for a_, b_ in zip(path, path[1:]))
        if jump > LEVEL_MAX_JUMP:
            return None, f"approach joint jump {np.degrees(jump):.0f} deg"
        if floor_z is None:
            return out, "ok"
        legq = [q2 + (path[0] - q2) * t for t in np.linspace(0, 1, 21)[1:]]
        if min(self.mesh_low(side, q_, fine=True) for q_ in legq) < floor_z + MESH_CLEAR:
            mid_ = self._leg(side, q2, path[0])
            if mid_ is None:
                return None, "no clear move from pose_2 to the pre-grasp"
            out["leg"] = mid_
            pts = [q2] + mid_ + [path[0]]
            legq = [a_ + (b_ - a_) * t for a_, b_ in zip(pts, pts[1:]) for t in (0.25, 0.5, 0.75, 1.0)]
        m_leg = min(self.mesh_low(side, q_, fine=True) for q_ in legq)
        m_app = min(self.mesh_low(side, q_, fine=True) for q_ in path)
        m_cl = self.mesh_low(side, path[-1], hand=K.grasp_pose(1.0, side), fine=True)
        m = min(m_leg, m_app, m_cl)
        out["mesh_low"] = m - floor_z
        if m < floor_z + SIDE_FLOOR:
            return None, (f"hand / forearm {100 * (floor_z - m):.1f} cm into the counter "
                          f"(leg {100 * (m_leg - floor_z):+.1f}, approach {100 * (m_app - floor_z):+.1f}, closed {100 * (m_cl - floor_z):+.1f})")
        hit = self.items_hit(side, legq + path) or self.items_hit(side, path[-1:], hand=K.grasp_pose(1.0, side))
        if hit:
            return None, f"hand hits another item ({hit})"
        return out, f"ok, side grasp +{100 * (g[2] - floor_z):.1f} cm, arm >= {100 * (m - floor_z):+.1f} cm over the counter"

    def _plan_level(self, side, centre, radius, n_in, floor_z, top_z):
        """MODE "level": tries the grasp point at LEVEL_RAISE above the given centre, in order, and keeps the first
        plan whose approach solves, whose closed index finger stays LEVEL_INDEX_IN under the item top and whose
        collision meshes (elbow, forearm, hand; pose_2 -> pre-grasp -> grasp, open and closed) stay over the counter
        top. At the item's mid-height the 9 cm forearm tube cannot be level above the counter with the V there: the
        grasp goes 1.5-2.5 cm higher (IK 2026-12-03)."""
        why = []
        for dz in LEVEL_RAISE:
            c = centre + np.array([0.0, 0.0, dz])
            tag = f"+{100 * (c[2] - floor_z):.1f} cm"
            if top_z is not None and c[2] > top_z - LEVEL_TOP_IN:
                why.append(f"{tag}: grasp point too near the item top")
                continue
            out, w = self._plan_fore(side, c, radius, n_in)
            if out is None:
                why.append(f"{tag}: {w}")
                continue
            ix, tip = self.finger_z(side, out["approach"][-1])
            if top_z is not None and ix > top_z - LEVEL_INDEX_IN:
                why.append(f"{tag}: index over the item top")
                continue
            if tip < floor_z + TIP_FLOOR:
                why.append(f"{tag}: fingertips on the counter")
                continue
            q2 = out["pose_2"]
            mid = self._leg(side, q2, out["pre"])
            if mid is None:
                why.append(f"{tag}: no clear move from pose_2")
                continue
            pts = [q2] + mid + [out["pre"]] + out["approach"]
            jump = max(float(np.max(np.abs(b - a))) for a, b in zip(pts, pts[1:]))
            if jump > LEVEL_MAX_JUMP:  # the solver switched arm configuration between two waypoints
                why.append(f"{tag}: joint jump {np.degrees(jump):.0f} deg")
                continue
            fine = [a + (b - a) * t for a, b in zip(pts, pts[1:]) for t in (0.5, 1.0)]
            m = min(self.mesh_low(side, q, fine=True) for q in fine)
            m = min(m, self.mesh_low(side, out["approach"][-1], hand=K.grasp_pose(1.0, side), fine=True))
            if m < floor_z + 0.003:
                why.append(f"{tag}: mesh {100 * (floor_z - m):.1f} cm into the counter")
                continue
            out.update(leg=mid, centre=c, mesh_low=m - floor_z)
            return out, f"ok, grasp {tag}, arm >= {100 * (m - floor_z):.1f} cm over the counter"
        return None, "; ".join(why)

    def vertex_ik(self, side, target, q0, iters=100):
        """Joints with the V vertex at `target`. MODE "forearm": joint1-4 move, joint5 and the wrist keep pose_2's
        values (the hand fixed on the forearm as the user set it). MODE "level": _level_ik. Returns (q, pos_err_m)."""
        if MODE == "level":
            return self._level_ik(side, target, q0)
        q2 = self.keys[side][1]
        names = self.kin.chain(side)
        lo = np.array([self.kin.limits[n][0] for n in names]) + 0.02
        hi = np.array([self.kin.limits[n][1] for n in names]) - 0.02
        free = [0, 1, 2, 3]
        q = np.array(q0, float).copy()
        q[4:] = q2[4:]
        for _ in range(iters):
            f = self.vee(side, q)[0]
            e = np.asarray(target, float) - f
            if np.linalg.norm(e) < 5e-4:
                break
            J = np.zeros((3, len(free)))
            for i, k in enumerate(free):
                dq = q.copy()
                dq[k] += 1e-5
                J[:, i] = (self.vee(side, dq)[0] - f) / 1e-5
            Jp = J.T @ np.linalg.inv(J @ J.T + 4e-4 * np.eye(3))
            rest = 0.2 * (q2[free] - q[free])
            q[free] = np.clip(q[free] + Jp @ e + (np.eye(len(free)) - Jp @ J) @ rest, lo[free], hi[free])
        return q, float(np.linalg.norm(target - self.vee(side, q)[0]))

    def _level_ik(self, side, target, q0, ref=None, level=True, step=None):
        """MODE "level" (user 2026-12-03: the elbow -> hand sweep level at the item's height, the whole forearm above
        the counter top). SLSQP over all 6 joints: V vertex at `target` (equality); every collision-mesh point of the
        elbow, forearm and open hand over the counter MESH_CLEAR above its top; the V opening within LEVEL_V_TILT of
        level; cost: the forearm's slope, then the distance to q0 (the neighbouring waypoint, so the path is smooth).
        level=False (the move from pose_2): only the vertex and the clearance, cost the distance to `ref`.
        A DLS with the elbow joint at the vertex height put the 9 cm thick forearm tube 3 cm into the counter."""
        from scipy.optimize import minimize  # Isaac Sim's python has scipy

        names = self.kin.chain(side)
        lo = np.array([self.kin.limits[n][0] for n in names]) + 0.02
        hi = np.array([self.kin.limits[n][1] for n in names]) - 0.02
        hand = self.open_hand(side)
        w, vv = self.vf[side]
        q0 = np.clip(np.asarray(q0, float), lo, hi)
        ref = q0 if ref is None else np.asarray(ref, float)
        if step is not None:  # continuity: a path waypoint stays within `step` rad of its neighbour
            lo, hi = np.maximum(lo, q0 - step), np.minimum(hi, q0 + step)
        wq = chain_vec([1.0, 1.0, 0.3, 0.3, 0.3, 0.3], 0.3)
        memo = {}

        def parts(q):
            k = q.tobytes()
            if k not in memo:
                d = dict(zip(names, q))
                d.update(hand)
                W = self.kin.fk(d)
                p, R = self.kin.palm(side, dict(zip(names, q)), W)
                memo[k] = (p + R @ w, R @ vv, W)
            return memo[k]

        cons = [{"type": "eq", "fun": lambda q: (parts(q)[0] - target) * 100.0}]
        if level:
            cons.append({"type": "ineq", "fun": lambda q: LEVEL_V_TILT - abs(parts(q)[1][2])})
        if self.floor is not None:
            cons.append({"type": "ineq", "fun": lambda q: (self.mesh_low(side, q, W=parts(q)[2])
                                                           - (self.floor + MESH_CLEAR)) * 100.0})

        def cost(q):
            slope = parts(q)[2][f"{side}_yellowarm_link5"][2, 2] ** 2 if level else 0.0
            return LEVEL_SLOPE_W * slope + float(np.sum(wq * (q - ref) ** 2))

        q, err = q0, 9.0
        for _ in range(3):  # SLSQP sometimes stops a few mm short; restart from where it stopped
            r = minimize(cost, q, method="SLSQP", bounds=list(zip(lo, hi)), constraints=cons,
                         options={"maxiter": 200, "ftol": 1e-7})
            q = np.clip(r.x, lo, hi)
            err = float(np.linalg.norm(target - self.vee(side, q)[0]))
            if err < 1e-3:
                break
        return q, err

    def _leg(self, side, qa, qb, n=10, lift=0.03):
        """Waypoints strictly between pose_2 (qa) and the pre-grasp (qb): the V vertex on the straight line between
        them raised by up to `lift`, the joints as close as allowed to the straight joint-space blend, every mesh point
        over the counter clear of it (the plain joint blend took the forearm 3 cm into the counter, 2026-12-03)."""
        va, vb = self.vee(side, qa)[0], self.vee(side, qb)[0]
        out, q = [], np.asarray(qa, float)
        for s_ in np.linspace(0.0, 1.0, n + 1)[1:-1]:
            t = va + (vb - va) * s_ + np.array([0.0, 0.0, lift * np.sin(np.pi * s_)])
            q, pe = self._level_ik(side, t, q, ref=qa + (qb - qa) * s_, level=False, step=3 * LEVEL_STEP)
            if pe > 3e-3:
                return None
            out.append(q)
        return out

    def elbow_dir(self, side, q):
        """unit vector elbow (joint4) -> V vertex."""
        el = self.kin.fk(dict(zip(self.kin.chain(side), q)))[f"{side}_yellowarm_link4"][:3, 3]
        f = self.vee(side, q)[0] - el
        return f / np.linalg.norm(f)

    def _plan_fore(self, side, centre, radius, n_in):
        """User 2026-12-03 ('pose_2 simply: keep the shoulder-to-elbow part, only point elbow -> hand at the item'): the
        hand stays fixed on the forearm as in pose_2 (joint5, wrist), the shoulder and the elbow bring the V vertex to
        the item, so the forearm points at it. The hand comes in along the forearm's heading, level (a forearm sloping
        up would bring the fingers in from under the counter top)."""
        q1, q2 = self.keys[side]
        c = np.asarray(centre, float)
        c0, q, h = c, q2, None
        for _ in range(3):  # heading of the approach at the grasp
            if h is not None:  # sideways toward the bay: the fingers clear the item behind / outside the target
                lat = np.cross([0.0, 0.0, 1.0], h)
                lat *= (1.0 if (lat[0] > 0) == (side == "left") else -1.0) * SHIFT_FORE
                c = c0 + lat
            tgt = c if h is None else c - (radius + SEAT) * h
            q, pe = self.vertex_ik(side, tgt, q)
            f = self.elbow_dir(side, q) if APPROACH == "forearm" else self.vee(side, q)[1]
            h = np.array([f[0], f[1], 0.0]) / np.linalg.norm(f[:2])
        path = []  # solved from the grasp outward (each step seeded by its neighbour), then reversed
        for i in range(n_in, -1, -1):
            d = radius + SEAT + (LEVEL_BACK if MODE == "level" else BACK) * (1 - i / n_in)
            q, pe = (self._level_ik(side, c - d * h, q, step=LEVEL_STEP) if MODE == "level" and i < n_in
                     else self.vertex_ik(side, c - d * h, q, iters=200))
            if pe > 3e-3:
                return None, f"vertex IK {i}/{n_in}: {pe * 1000:.0f} mm"
            path.append(q)
        path = path[::-1]
        return {"pose_1": q1, "pose_2": q2, "pre": path[0], "approach": path[1:], "axis": h}, "ok"

    def _plan(self, side, centre, radius, n_in):
        """User 2026-12-03 (rolling the hand looked wrong; 'the V must always stay open to take the item'): the hand
        keeps exactly its pose_2 orientation and only translates. It moves to BACK behind the item on pose_2's V axis,
        then straight along that axis until the item is SEAT past the vertex, SHIFT toward the bay so the thumb and
        the index finger straddle the item evenly (the pinky clears the outer row)."""
        q1, q2 = self.keys[side]
        p2, R2 = self.kin.palm(side, dict(zip(self.kin.chain(side), q2)))
        wg, vg = self.vf[side]
        a = R2 @ vg
        lat = np.cross([0.0, 0.0, 1.0], a)
        lat /= np.linalg.norm(lat)
        if lat[0] * (1.0 if side == "left" else -1.0) < 0:  # toward the bay
            lat = -lat
        c = np.asarray(centre, float) + SHIFT * lat
        d_end = radius + SEAT
        path, q = [], q2
        for i in range(n_in + 1):
            d = d_end + BACK * (1 - i / n_in)
            q, pe, re = self.kin.ik(side, (c - d * a) - R2 @ wg, R=R2, q0=q)
            if pe > IK_TOL[0] or re > IK_TOL[1]:
                return None, f"IK {i}/{n_in}: pos {pe * 1000:.0f} mm rot {np.degrees(re):.1f} deg"
            path.append(q)
        return {"pose_1": q1, "pose_2": q2, "pre": path[0], "approach": path[1:], "axis": a}, "ok"


if __name__ == "__main__":
    kin = K.Kin()
    r = Reach(kin)
    for s in K.SIDES:
        w, v = r.vf[s]
        print(s, "V vertex (grasp frame)", np.round(w, 3), "axis", np.round(v, 2))
        for nm, q in zip(KEY_POSES, r.keys[s]):
            ww, vv = r.vee(s, q)
            print(f"  {nm}: vertex {np.round(ww, 3)} axis {np.round(vv, 2)}")
