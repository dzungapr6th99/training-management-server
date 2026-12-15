"""Pick planner of the TwinBelt robot (49 DOF: 2 x (6 arm joints + ORCA wrist), waist_yaw). numpy only, no Isaac Sim.

Idea (Dung 2026-12-12): the arm has one more joint (joint6, side tilt of the wrist) and the body one more (waist_yaw), so the
arm does not swing to the side any more. The WAIST turns until the item stands straight ahead of the shoulder; the arm goes
out in front of it with the palm already facing down (the palms face the back at Home); the item is lifted; the WAIST
alone turns it to the front counter (the arm keeps its pose); the same joint path goes down again and the hand opens.

Frames: "robot" = turns with the waist (origin on the waist axis, floor z 0, +y ahead); "world offset" = world minus stand.
  python twinbelt_plan.py        offline check over the shop layout (STUDIO_DUAL_EMBODIMENT defaults to the TwinBelt robot)
"""
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from mhh_paths import ROOT as STUDIO_ROOT

ROOT = STUDIO_ROOT
EMBODIMENT = ROOT / "robot-resource/yellowarm_orca_dual_u8_twinbelt/embodiment_twinbelt.yaml"
os.environ.setdefault("STUDIO_DUAL_EMBODIMENT", str(EMBODIMENT))
os.environ.setdefault("STUDIO_HAND_SYNERGY", "egodex_v2")

import numpy as np  # noqa: E402

import dual_orca_kin as K  # noqa: E402
from shop2_reach import _stl  # noqa: E402

WAIST = "waist_yaw"
SHOULDER_X = 0.305                       # m: the arm's own plane
LANES = (0.305, 0.36, 0.42, 0.48, 0.54, 0.25)  # m: |x| of the item in the robot frame. Further out = less ahead = less load on joint1
J1_SHARE = 0.90                          # of joint1's torque limit (23.6 Nm) the pose may take, the item included
UNDER_TOP = 0.035                        # m: grasp point under the item's top
PRE = 0.10                               # m: pre-grasp above the grasp point
LIFT = 0.22                              # m: carried this high, over every other item (tallest 19.4 cm)
STEP = 0.01
PLACE_DZ = 0.005
READY = (0.305, 0.40, 1.42)              # robot frame: hand in front of the chest, over the counter, while the waist turns
MARGIN = 0.012                           # m: arm meshes to counter / stand
JUMP = 0.45                              # rad between two waypoints
COST_W = np.array([0.1, 0.5, 1.0, 0.2, 1.0, 0.6, 0.3])   # joint3 / joint5 (twist of the arm) cost the most
POS_TOL, TILT_TOL = 3e-3, 0.1


# One Orbbec Astra on each ORCA box (2026-12-13; design/yellowarm_orca_dual/sim_u8_as5047p/hand_depth_cameras.py holds the same numbers)
HAND_CAMERAS = os.environ.get("TWINBELT_HAND_CAMERAS", "1") == "1"


def hand_camera_points(side):
    """grid over the camera body in the <side>_tower frame."""
    m = np.array([1.0 if side == "left" else -1.0, 1.0, 1.0])
    p, t, u, size = np.array([0.105, -0.005, 0.245]) * m, np.array([0.0, -0.005, 0.410]) * m, np.array([1.0, 0.0, 0.0]) * m, np.array([0.040, 0.165, 0.030])
    f = (t - p) / np.linalg.norm(t - p)
    left = np.cross(u, f) / np.linalg.norm(np.cross(u, f))
    g = np.stack(np.meshgrid(*[np.linspace(-0.5, 0.5, k) for k in (4, 9, 3)], indexing="ij"), -1).reshape(-1, 3) * size
    return p + (g - [size[0] / 2, 0, 0]) @ np.c_[f, left, np.cross(f, left)].T


def rot2(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


class Planner:
    def __init__(self, kin, counter_top, counter_boxes, waist_limit=None):
        """counter_boxes in world offset coordinates: (x0, x1, y0, y1) = slab with its top at counter_top, solid below; (.., z0, z1) = free box."""
        self.kin, self.top = kin, counter_top
        self.boxes = [tuple(map(float, b if len(b) == 6 else (*b, -9.0, counter_top))) for b in counter_boxes]
        lim = waist_limit or kin.limits[WAIST]
        self.waist = (lim[0] + 0.03, lim[1] - 0.03)
        self.mesh = {s: self._meshes(s) for s in K.SIDES}
        self.fixed, self.turning = self._body()
        self.hang = np.array([np.clip(0.0, *self.kin.limits[n]) for n in kin.chain("right")])
        self._raise = {}
        self.mass = self._masses()
        self.tau1 = float(kin.limits[kin.chain("right")[0]]["effort"]) if isinstance(kin.limits[kin.chain("right")[0]], dict) else self._effort1()

    # ---------------- geometry ----------------
    def _meshes(self, side, per_link=500):
        base, rng, out = Path(K.DUAL_URDF).parent, np.random.default_rng(0), {}
        for ln in ET.parse(str(K.DUAL_URDF)).getroot().findall("link"):
            n = ln.get("name")
            if not n.startswith(side + "_") or n.endswith(("yellowarm_link0", "yellowarm_link1")):
                continue
            pts = []
            for c in ln.findall("collision"):
                m, o = c.find("geometry/mesh"), c.find("origin")
                if m is None:
                    continue
                v = _stl(str(base / m.get("filename"))) * np.array([float(t) for t in m.get("scale", "1 1 1").split()])
                T = K._T(o)
                pts.append(v @ T[:3, :3].T + T[:3, 3])
            if not pts:
                continue
            v = np.vstack(pts)
            d = np.random.default_rng(1).normal(size=(60, 3))
            ext = np.unique(np.argmax(v @ d.T, axis=0))            # hull points always kept
            keep = v[rng.choice(len(v), min(per_link, len(v)), replace=False)]
            out[n] = np.vstack([v[ext], keep])
        if HAND_CAMERAS:
            out[f"{side}_tower"] = np.vstack([out[f"{side}_tower"], hand_camera_points(side)])
        return out

    @staticmethod
    def _effort1():
        j = next(j for j in ET.parse(str(K.DUAL_URDF)).getroot().findall("joint") if j.get("name") == "right_yellowarm_joint1")
        return float(j.find("limit").get("effort"))

    def _body(self):
        """collision boxes / cylinders of the stand: (fixed with the floor, turning with the waist) as (centre, half)."""
        W = self.kin.fk({})
        out = {"dual_base": [], "waist_link": []}
        for ln in ET.parse(str(K.DUAL_URDF)).getroot().findall("link"):
            if ln.get("name") not in out:
                continue
            for c in ln.findall("collision"):
                xyz = (W[ln.get("name")] @ K._T(c.find("origin")))[:3, 3]
                g = c.find("geometry")[0]
                half = (np.array([float(t) for t in g.get("size").split()]) / 2 if g.tag == "box" else
                        np.array([float(g.get("radius"))] * 2 + [float(g.get("length")) / 2]))
                out[ln.get("name")].append((xyz, half))
        out["waist_link"].append((np.array([0.0, 0.0275, 1.565]), np.array([0.125, 0.125, 0.055])))   # pan / tilt head
        return out["dual_base"], out["waist_link"]

    def clearance(self, side, q, yaw, hand, items=()):
        """smallest distance (m, negative = inside) of the arm and hand to the counter, the stand and `items`
        [(xy world offset, radius, z_top)]. Counter and stand count MARGIN as contact."""
        d = dict(zip(self.kin.chain(side), q))
        d.update(hand)
        W = self.kin.fk(d)
        R, low = rot2(yaw), 9.0
        low_i = 9.0
        for n, v in self.mesh[side].items():
            p = v @ W[n][:3, :3].T + W[n][:3, 3]
            for c, h in self.turning:
                low = min(low, float(np.max(np.abs(p - c) - h, axis=1).min()))
            w = p.copy()
            w[:, :2] = p[:, :2] @ R.T
            for c, h in self.fixed:
                low = min(low, float(np.max(np.abs(w - c) - h, axis=1).min()))
            for x0, x1, y0, y1, z0, z1 in self.boxes:
                dist = np.max(np.stack([x0 - w[:, 0], w[:, 0] - x1, y0 - w[:, 1], w[:, 1] - y1, w[:, 2] - z1, z0 - w[:, 2]]), axis=0)
                low = min(low, float(dist.min()))
            for c, r, zt in items:
                dist = np.maximum(np.linalg.norm(w[:, :2] - c, axis=1) - r, w[:, 2] - zt)
                low_i = min(low_i, float(dist.min()))
        return low, low_i

    def clear_path(self, side, pts, yaw, hand, step=0.06, margin=MARGIN):
        for a, b in zip(pts, pts[1:]):
            n = max(1, int(np.ceil(np.max(np.abs(b - a)) / step)))
            for t in np.linspace(0, 1, n + 1)[1:]:
                if self.clearance(side, a + (b - a) * t, yaw, hand)[0] < margin:
                    return False
        return True

    # ---------------- joint load ----------------
    def _masses(self):
        out = {s: [] for s in K.SIDES}
        for ln in ET.parse(str(K.DUAL_URDF)).getroot().findall("link"):
            n, i = ln.get("name"), ln.find("inertial")
            if i is not None and n.startswith(("left_", "right_")) and not n.endswith("link0"):
                out[n.split("_")[0]].append((n, float(i.find("mass").get("value")), K._T(i.find("origin"))[:3, 3]))
        return out

    def load_j1(self, side, q, held=0.0):
        """Nm joint1 (horizontal axis across the shoulders) carries against gravity, with `held` kg in the hand."""
        W = self.kin.fk(dict(zip(self.kin.chain(side), q)))
        y0 = W[f"{side}_yellowarm_link1"][1, 3]
        t = sum(m * ((W[n] @ np.r_[c, 1.0])[1] - y0) for n, m, c in self.mass[side])
        return 9.81 * float(t + held * (W[f"{side}_middle_ip"][1, 3] - y0))

    # ---------------- inverse kinematics ----------------
    def _ik(self, side, obj, seeds, cost_from=None, held=0.0):
        """best palm-down solution at `obj` (robot frame) that joint1 can carry: least arm twist and load among the good ones."""
        best, self.low_load = None, 9.0
        for s0 in seeds:
            q, pe, tl = self.kin.ik_down(side, obj, q0=s0)
            if pe > POS_TOL or tl > TILT_TOL:
                continue
            load = self.load_j1(side, q, held) / self.tau1
            if load > J1_SHARE:
                self.low_load = min(self.low_load, load)
                continue
            c = 2.0 * max(load, 0.6) + float(np.sum(COST_W * np.abs(q))) + (0.0 if cost_from is None else float(np.abs(q - cost_from).sum()))
            if best is None or c < best[0]:
                best = (c, q)
        return None if best is None else best[1]

    def _column(self, side, g, q_g):
        """joint poses straight up from the grasp, one per STEP up to LIFT; a string when it stops on the way."""
        col, q = [q_g], q_g
        for dz in np.arange(STEP, LIFT + 1e-6, STEP):
            q2, pe, tl = self.kin.ik_down(side, g + [0, 0, dz], q0=q)
            if pe > POS_TOL or tl > TILT_TOL or np.max(np.abs(q2 - q)) > JUMP:
                return f"lift stops at {100 * dz:.0f} cm"
            col.append(q2)
            q = q2
        return col

    @staticmethod
    def seeds(n=8):
        rng = np.random.default_rng(0)
        deg = [[78, 25, -3, -40, 0, -5, -10], [75, 40, 5, -60, 0, -8, 5], [65, 55, 12, -90, 0, 0, 10], [75, 10, 8, -30, 0, 0, 10],
               [45, 54, 37, -100, -15, 22, 14], [82, 65, -5, -77, -1, -35, 5], [76, 53, 4, -71, -1, -16, 8], [60, 47, 28, -98, -15, 30, 25]]
        base = [np.radians(d) for d in deg]
        return base + [base[i % 8] + rng.normal(0, 0.25, 7) for i in range(n)]

    # ---------------- hang <-> ready ----------------
    def raise_path(self, side, hand):
        """joint polyline hang -> ready with the waist at the front (RRT-connect on the arm, then shortened). Both arms
        take the same joint values (mirrored axes)."""
        if side in self._raise:
            return self._raise[side]
        sgn = 1.0 if side == "right" else -1.0
        heading, K.DOWN_HEADING = K.DOWN_HEADING, None
        offset, K.GRASP_OBJ_OFFSET = K.GRASP_OBJ_OFFSET, (-0.030, 0.030, 0.0)
        try:
            goal = self._ik(side, np.array([sgn * READY[0], READY[1], READY[2]]), self.seeds(16))
        finally:
            K.DOWN_HEADING, K.GRASP_OBJ_OFFSET = heading, offset
        if goal is None or self.clearance(side, goal, 0.0, hand)[0] < MARGIN:
            raise RuntimeError(f"{side}: no clear ready pose")
        lo = np.array([self.kin.limits[n][0] for n in self.kin.chain(side)]) + 0.02
        hi = np.array([self.kin.limits[n][1] for n in self.kin.chain(side)]) - 0.02
        lo, hi = np.maximum(lo, np.radians([-20, -30, -60, -130, -60, -60, -40])), np.minimum(hi, np.radians([130, 110, 60, 10, 60, 60, 30]))
        rng = np.random.default_rng(1)
        lift = lambda a, b: self.clear_path(side, [a, b], 0.0, hand)  # noqa: E731
        trees = [[(self.hang, -1)], [(goal, -1)]]
        path = [self.hang, goal] if lift(self.hang, goal) else None
        for it in range(3000):
            if path is not None:
                break
            A_, B_ = trees[it % 2], trees[1 - it % 2]
            x = lo + (hi - lo) * rng.random(7)
            i = int(np.argmin([np.abs(x - q).max() for q, _ in A_]))
            d = x - A_[i][0]
            new = A_[i][0] + d * min(1.0, 0.35 / np.abs(d).max())
            if not lift(A_[i][0], new):
                continue
            A_.append((new, i))
            j = int(np.argmin([np.abs(new - q).max() for q, _ in B_]))
            if lift(new, B_[j][0]):
                def back(tree, k):
                    out = []
                    while k >= 0:
                        out.append(tree[k][0])
                        k = tree[k][1]
                    return out
                a, b = back(A_, len(A_) - 1)[::-1], back(B_, j)
                path = a + b
                if it % 2:
                    path = path[::-1]
        if path is None:
            raise RuntimeError(f"{side}: no clear way from hanging to the ready pose")
        for _ in range(150):                                         # shorten
            if len(path) < 3:
                break
            i, j = sorted(rng.choice(len(path), 2, replace=False))
            if j - i > 1 and lift(path[i], path[j]):
                path = path[:i + 1] + path[j:]
        self._raise[side] = path
        return path

    # ---------------- one pick and place ----------------
    def plan(self, side, item, item_top, open_hand, closed_hand, obj_offset, others=(), heading=None, front_y=(-9.0, 9.0), held=0.0, under=UNDER_TOP):
        """item: xy in world offset. others: [(xy, radius, z_top)]. heading(yaw) -> K.DOWN_HEADING or None.
        front_y: allowed world-offset y of the set-down spot (x 0). Returns (dict, why) or (None, why)."""
        item = np.asarray(item, float)[:2]
        r, th = float(np.linalg.norm(item)), float(np.arctan2(item[1], item[0]))
        sgn = 1.0 if side == "right" else -1.0
        r_place = float(np.clip(r, *front_y))       # the arm only stretches / draws in when the item's own distance has no spot
        off0, head0 = K.GRASP_OBJ_OFFSET, K.DOWN_HEADING
        K.GRASP_OBJ_OFFSET = obj_offset
        whys, best = [], None
        try:
            for lane in LANES:
                ahead = np.arctan2(np.sqrt(max(r * r - lane * lane, 1e-9)), sgn * lane)     # item's angle in the robot frame
                yaw = (th - ahead + np.pi) % (2 * np.pi) - np.pi
                yaw_place = np.pi / 2 - np.arctan2(np.sqrt(max(r_place ** 2 - lane * lane, 1e-9)), sgn * lane)
                tag = f"lane {lane:.2f}"
                if not (self.waist[0] <= yaw <= self.waist[1]):
                    whys.append(f"{tag}: waist {np.degrees(yaw):+.0f} deg")
                    continue
                g = np.r_[sgn * lane, np.sqrt(r * r - lane * lane), item_top - under]
                K.DOWN_HEADING = None if heading is None else heading(yaw)
                q_g = self._ik(side, g, self.seeds(), held=held)
                if q_g is None:
                    whys.append(f"{tag}: " + ("grasp out of reach" if self.low_load > 8 else f"joint1 {100 * self.low_load:.0f}% of its torque"))
                    continue
                col = self._column(side, g, q_g)
                if isinstance(col, str):
                    whys.append(f"{tag}: {col}")
                    continue
                col_p, g_p = col, g
                if abs(r_place - r) > 1e-3:
                    g_p = np.r_[sgn * lane, np.sqrt(r_place ** 2 - lane * lane), g[2]]
                    K.DOWN_HEADING = None
                    q_p = self._ik(side, g_p, [q_g, *self.seeds(0)], cost_from=q_g, held=held)
                    col_p = "out of reach" if q_p is None else self._column(side, g_p, q_p)
                    if isinstance(col_p, str):
                        whys.append(f"{tag}: set-down {col_p}")
                        continue
                load = max(self.load_j1(side, q_, held) for q_ in (*col[::4], *col_p[::4])) / self.tau1
                if load > J1_SHARE + 0.04:
                    whys.append(f"{tag}: joint1 {100 * load:.0f}% of its torque on the way up")
                    continue
                k_pre = int(round(PRE / STEP))
                low = min(self.clearance(side, q_, yaw, open_hand)[0] for q_ in col[:k_pre + 1:2])
                low = min(low, self.clearance(side, q_g, yaw, closed_hand)[0], self.clearance(side, col_p[0], yaw_place, closed_hand)[0])
                if low < 0.0:
                    whys.append(f"{tag}: {-100 * low:.1f} cm into the counter")
                    continue
                gap = min(self.clearance(side, q_, yaw, open_hand, others)[1] for q_ in (col[0], col[3], col[6]))
                ready = self.raise_path(side, open_hand)[-1]
                via, over_p = None, col_p[-1]
                for pts in ([ready, col[-1]], [ready, 0.5 * (ready + col[-1]) + np.radians([8, 0, 0, 0, 0, 0, 0]), col[-1]]):
                    if self.clear_path(side, pts, yaw, open_hand) and self.clear_path(side, [over_p, *pts[::-1]], yaw_place, open_hand):
                        via = pts
                        break
                if via is None:
                    whys.append(f"{tag}: no clear move from ready to over the item")
                    continue
                out = dict(side=side, lane=lane, yaw=float(yaw), yaw_place=float(yaw_place), column=col, column_place=col_p, out=via, g=g, g_place=g_p, off=obj_offset,
                           spot=np.array([0.0, r_place]), low=float(low), gap=float(gap), load=float(load), twist=float(np.degrees(np.abs(q_g[[2, 4]]).sum())))
                score = min(gap, 0.004) * 1000 - 0.02 * out["twist"] - LANES.index(lane) * 0.5 - 10 * max(load - 0.8, 0)
                if best is None or score > best[0]:
                    best = (score, out)
                if gap >= 0.004 and load < 0.85:
                    break
        finally:
            K.GRASP_OBJ_OFFSET, K.DOWN_HEADING = off0, head0
        if best is None:
            return None, "; ".join(whys)
        o = best[1]
        return o, (f"ok, waist {np.degrees(o['yaw']):+.0f} deg, item {o['g'][1]:.2f} m ahead, arm twist {o['twist']:.0f} deg, "
                   f"joint1 {100 * o['load']:.0f}%, {100 * o['low']:.1f} cm over the counter, {100 * o['gap']:+.1f} cm to the next item")


def shop_boxes(stand, bay_half):
    """the three counter slabs of shop2_sim in world offset coordinates."""
    sx, sy = float(stand[0]), float(stand[1])
    return [(bay_half - sx, bay_half + 0.39 - sx, -1.05 - sy, 0.57 - sy), (-bay_half - 0.39 - sx, -bay_half - sx, -1.05 - sy, 0.57 - sy),
            (-bay_half - 0.39 - sx, bay_half + 0.39 - sx, 0.19 - sy, 0.57 - sy)]


def _offline(bays):
    """which of the 8 clusters (inner column, 3 items each) the arm gets to, per counter width."""
    sys.stdout.reconfigure(line_buffering=True)
    top, stand = 1.10, np.array([0.0, -0.44])
    kin = K.Kin()
    K.DOWN_PITCH = np.radians(20.0)
    K.set_side_hand(False, top=True)
    for bay in bays:
        pl = Planner(kin, top, shop_boxes(stand, bay / 2))
        ok = n = 0
        for side, sg in (("right", 1), ("left", -1)):
            print(f"bay {bay:.2f}", side, "hang -> ready", [np.degrees(q).round().astype(int).tolist() for q in pl.raise_path(side, K.grasp_pose(0.0, side))])
            for yc in (-0.85, -0.45, 0.13, 0.42):
                for y in (yc - 0.1, yc, yc + 0.1):
                    o, why = pl.plan(side, np.array([sg * (bay / 2 + 0.035), y]) - stand, top + 0.12, K.grasp_pose(0.0, side), K.grasp_pose(1.0, side),
                                     (-0.030, 0.030, 0.0), front_y=(0.19 + 0.045 + 0.44, 0.57 - 0.045 + 0.44), held=0.38)
                    n += 1
                    ok += o is not None
                    print(f"  {side:5s} y {y:+.2f}: {why[:230]}")
        print(f"bay {bay:.2f}: {ok}/{n} spots planned")


if __name__ == "__main__":
    _offline([float(a) for a in sys.argv[1:]] or [1.50])
