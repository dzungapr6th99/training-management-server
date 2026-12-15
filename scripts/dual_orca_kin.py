"""Kinematics of the dual YellowArm+ORCA robot from its URDF (numpy only; runs in env python and Isaac python).

  Kin.fk(q)                    -> {link: 4x4 world transform} (q: {joint: rad}, missing joints = 0)
  Kin.palm(side, q)            -> (grasp-centre position, R) ; R columns = (finger dir, palm normal, side axis)
  Kin.ik(side, pos, R, q0)     -> N_CHAIN joint values (arm joints + wrist) with damped least squares, limits respected
  grasp_pose(g, side)          -> {hand joint: rad}, g = 0 open ... 1 closed power grasp (synergy primitive)

Frames (robot base 'dual_base' = world when the robot stands at the origin): +Z up, left arm at -X, right arm at +X.
Limits/efforts = URDF + embodiment.yaml sim_overrides (Kin(sim=True), default): J1 range moved so the robot faces +Y
(thumbs forward, J1 increasing swings the arm forward), industrial-class arm torques. Kin(sim=False) = raw URDF (the
v1 dataset was recorded with it, robot facing -Y). See dual_robot_probe.py for the checks.
The arm joints come from the embodiment's `right_arm` group (yellowarm_joint1..7 on the original dual robot,
yellowarm_joint1..5 on the U8 dual arm): ARM, N_ARM and N_CHAIN = N_ARM + 1 (the ORCA wrist).
"""
from __future__ import annotations

import json
import os
import sys  # noqa: E402
import xml.etree.ElementTree as ET
from pathlib import Path  # noqa: E402

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))  # app.config: paths from .env
from app.config import DUAL_EMBODIMENT, DUAL_URDF  # noqa: E402

SIDES = ("left", "right")


def _arm_joints():
    import json

    spec = json.load(open(DUAL_EMBODIMENT, encoding="utf-8"))
    return [n.removeprefix("right_") for n in spec["joint_groups"]["right_arm"]]


ARM = _arm_joints()  # without the side prefix
N_ARM = len(ARM)
N_CHAIN = N_ARM + 1  # arm joints + the ORCA wrist
FINGERS = ("index", "middle", "ring", "pinky")


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _T(o):
    M = np.eye(4)
    if o is not None:
        M[:3, :3] = _rpy(*[float(v) for v in o.get("rpy", "0 0 0").split()])
        M[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
    return M


def _rot(axis, t):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def rot_err(R, Rt):
    """Rotation vector taking R to Rt (world frame)."""
    E = Rt @ R.T
    c = np.clip((np.trace(E) - 1) / 2, -1.0, 1.0)
    th = np.arccos(c)
    if th < 1e-9:
        return np.zeros(3)
    v = np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
    if np.pi - th < 1e-4:  # ~180 deg: axis from the symmetric part
        w, V = np.linalg.eigh((E + np.eye(3)) / 2)
        return V[:, -1] * th
    return v * th / (2 * np.sin(th))


class Kin:
    def __init__(self, urdf=DUAL_URDF, sim=True):
        root = ET.parse(str(urdf)).getroot()
        self.joints = {}  # name -> (parent, child, T_origin, axis or None)
        self.children = {}
        self.limits = {}
        child_links = set()
        for j in root.findall("joint"):
            a = j.find("axis")
            mov = j.get("type") in ("revolute", "continuous", "prismatic")
            ax = np.array([float(v) for v in a.get("xyz").split()]) if (mov and a is not None) else None
            p, c = j.find("parent").get("link"), j.find("child").get("link")
            self.joints[j.get("name")] = (p, c, _T(j.find("origin")), ax)
            self.children.setdefault(p, []).append(j.get("name"))
            child_links.add(c)
            if mov:
                lim = j.find("limit")
                self.limits[j.get("name")] = (float(lim.get("lower")), float(lim.get("upper")))
        self.root = next(l.get("name") for l in root.findall("link") if l.get("name") not in child_links)
        self.effort = {j.get("name"): float(j.find("limit").get("effort")) for j in root.findall("joint")
                       if j.get("type") == "revolute"}
        self.inertial = {}  # link -> (mass, com in link frame)
        for l in root.findall("link"):
            i = l.find("inertial")
            if i is not None and float(i.find("mass").get("value")) > 0:
                self.inertial[l.get("name")] = (float(i.find("mass").get("value")), _T(i.find("origin"))[:3, 3])
        if sim:
            ov = _overrides()
            for n, (lo, hi) in ov.get("joint_limits_rad", {}).items():
                self.limits[n] = (float(lo), float(hi))
            for n, e in ov.get("effort_nm", {}).items():
                self.effort[n] = float(e)
        self.parent_joint = {c: jn for jn, (p, c, _, _) in self.joints.items()}
        self._palm_local = {}
        for s in SIDES:
            self._palm_local[s] = self._calibrate_palm(s)

    # ---------------- forward kinematics ----------------
    def fk(self, q, base=None):
        W = {self.root: np.eye(4) if base is None else base}
        stack = [self.root]
        while stack:
            pl = stack.pop()
            for jn in self.children.get(pl, []):
                p, c, To, ax = self.joints[jn]
                M = W[p] @ To
                if ax is not None:
                    R = np.eye(4)
                    R[:3, :3] = _rot(ax, q.get(jn, 0.0))
                    M = M @ R
                W[c] = M
                stack.append(c)
        return W

    def chain(self, side):
        return [f"{side}_{j}" for j in ARM] + [f"{side}_wrist"]

    def _calibrate_palm(self, side):
        """Grasp frame in palm-link coordinates: origin between palm and curled fingers, x = finger direction,
        y = palm normal (side the fingers curl to), z = x cross y."""
        W0 = self.fk({})
        Wc = self.fk(grasp_pose(1.0, side))
        Pi = np.linalg.inv(W0[f"{side}_palm"])
        loc = lambda W, l: (Pi @ W[l])[:3, 3]  # noqa: E731 (palm does not move with the fingers)
        base = np.mean([loc(W0, f"{side}_{f}_pp") for f in FINGERS], 0)
        tip_open = np.mean([loc(W0, f"{side}_{f}_fingertip") for f in FINGERS], 0)
        tip_closed = np.mean([loc(Wc, f"{side}_{f}_fingertip") for f in FINGERS], 0)
        x = tip_open - base
        x /= np.linalg.norm(x)
        y = tip_closed - tip_open
        y -= x * (x @ y)
        y /= np.linalg.norm(y)
        z = np.cross(x, y)
        R = np.stack([x, y, z], 1)
        palm_c = np.zeros(3)  # palm link origin
        # grasp centre: ~55% along the open finger length, half-way between palm surface and curled tips
        off = base + 0.45 * (tip_open - base) + 0.5 * ((tip_closed - base) @ y) * y
        M = np.eye(4)
        M[:3, :3] = R
        M[:3, 3] = off if np.isfinite(off).all() else palm_c
        return M

    def palm(self, side, q, W=None):
        if W is None:  # only the joints from the root to the palm (same products as fk, 2026-12-12: IK speed)
            M = self.link_pose(f"{side}_palm", q)
        else:
            M = W[f"{side}_palm"]
        M = M @ self._palm_local[side]
        return M[:3, 3].copy(), M[:3, :3].copy()

    def link_pose(self, link, q):
        """World transform of one link (fk restricted to its chain from the root)."""
        path = self._paths.get(link) if hasattr(self, "_paths") else None
        if path is None:
            self._paths = getattr(self, "_paths", {})
            path, l = [], link
            while l in self.parent_joint:
                jn = self.parent_joint[l]
                path.append(jn)
                l = self.joints[jn][0]
            path = path[::-1]
            self._paths[link] = path
        M = np.eye(4)
        for jn in path:
            p, c, To, ax = self.joints[jn]
            M = M @ To
            if ax is not None:
                R = np.eye(4)
                R[:3, :3] = _rot(ax, q.get(jn, 0.0))
                M = M @ R
        return M

    def _subtree(self, link):
        out, st = [], [link]
        while st:
            l = st.pop()
            out.append(l)
            st += [self.joints[j][1] for j in self.children.get(l, [])]
        return out

    def gravity_load(self, side, q):
        """Static gravity torque / URDF effort for each arm joint (|value| > 1: the motor cannot hold)."""
        W = self.fk(q)
        out = []
        for jn in self.chain(side)[:N_ARM]:
            p, c, To, ax = self.joints[jn]
            Mj = W[p] @ To
            axis, org = Mj[:3, :3] @ (ax / np.linalg.norm(ax)), Mj[:3, 3]
            tau = 0.0
            for l in self._subtree(c):
                if l in self.inertial:
                    m, com = self.inertial[l]
                    pc = (W[l] @ np.r_[com, 1.0])[:3]
                    tau += np.cross(pc - org, [0, 0, -9.81 * m]) @ axis
            out.append(abs(tau) / self.effort[jn])
        return np.array(out)

    def ik_best(self, side, pos, R, seeds, free_yaw=False, mode="down", **kw):
        """ik() (ik_down() with free_yaw: pos is then the object point and R is ignored; ik_side() with free_yaw and
        mode="side") from several seeds; returns the best (q, pos_err, rot_err)."""
        best = None
        for s in seeds:
            if free_yaw:
                r = (self.ik_side if mode == "side" else self.ik_down)(side, pos, q0=s, **kw)
            else:
                r = self.ik(side, pos, R, q0=s, **kw)
            if best is None or r[1] + 0.05 * r[2] < best[1] + 0.05 * best[2]:
                best = r
            if r[1] < 2e-3 and r[2] < 0.03:
                break
        return best

    # ---------------- inverse kinematics ----------------
    def ik_down(self, side, obj, q0=None, iters=150, w_rot=0.3, damping=0.02, tol=1e-3):
        """Top-down grasp with a free finger heading: the power_v1 object point (GRASP_OBJ_OFFSET in the grasp frame) at
        `obj` and the palm normal pointing straight down; the rotation about the vertical is left to the arm. For arms
        with too few joints for a fixed palm orientation (U8: 5 arm joints + wrist = 6 for a full 6-D pose, reachable
        only at isolated poses) and round items. Returns (q, pos_err_m, tilt_rad)."""
        names = self.chain(side)
        lo = np.array([self.limits[n][0] for n in names]) + 0.02
        hi = np.array([self.limits[n][1] for n in names]) - 0.02
        q = np.clip(np.array(q0 if q0 is not None else np.zeros(N_CHAIN), float), lo, hi)
        off, down = np.array(GRASP_OBJ_OFFSET), np.array([0.0, 0.0, -1.0])

        pitch = DOWN_PITCH  # read at call time (0: palm straight down, the default for every older task)
        line = DOWN_HEADING  # read at call time; None: heading free (the default for every older task)
        if line is not None:
            line = np.array([line[0], line[1], 0.0]) / np.hypot(line[0], line[1])

        def err(qv):
            p, Rc = self.palm(side, dict(zip(names, qv)))
            if pitch:  # fingers tilted down by `pitch`, heading free: palm normal and finger axis vs the vertical
                # palm normal (grasp-frame y, toward the object) cos(pitch) DOWN: the sign was flipped until
                # 2026-12-04 and the hand came palm UP (user)
                hd = 0.0
                if line is not None:  # DOWN_HEADING: the row of fingertips (grasp-frame z) along `line`, either way
                    zh = Rc[:, 2] - down * (Rc[:, 2] @ down)
                    zh /= np.linalg.norm(zh) + 1e-9
                    hd = W_HEADING * float(zh[0] * line[1] - zh[1] * line[0])
                return np.r_[obj - (p + Rc @ off), w_rot * (Rc[:, 1] @ down - np.cos(pitch)),
                             w_rot * (Rc[:, 0] @ -down + np.sin(pitch)), hd]
            return np.r_[obj - (p + Rc @ off), w_rot * np.cross(Rc[:, 1], down)]

        e = err(q)
        for _ in range(iters):
            if np.linalg.norm(e[:3]) < tol and np.linalg.norm(e[3:]) / w_rot < 10 * tol:
                break
            J = np.zeros((6, N_CHAIN))
            h = 1e-5
            for k in range(N_CHAIN):
                dq = q.copy()
                dq[k] += h
                J[:, k] = (e - err(dq)) / h
            step = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), e)
            n = np.linalg.norm(step)
            if n > 0.3:
                step *= 0.3 / n
            q = np.clip(q + step, lo, hi)
            e = err(q)
        return q, float(np.linalg.norm(e[:3])), float(np.arcsin(min(1.0, np.linalg.norm(e[3:]) / w_rot)))

    def _index_up(self, side):
        """Sign s such that s * (grasp-frame z) points from the pinky side to the index side of the hand."""
        W0 = self.fk({})
        M = W0[f"{side}_palm"] @ self._palm_local[side]
        d = W0[f"{side}_index_pp"][:3, 3] - W0[f"{side}_pinky_pp"][:3, 3]
        return 1.0 if d @ M[:3, 2] > 0 else -1.0

    def ik_side(self, side, obj, q0=None, iters=150, w_rot=0.3, w_head=0.05, heading=(0.0, 1.0), damping=0.02,
                tol=1e-3):
        """Side grasp of an upright item, as people grasp cups, bottles and cans (EgoDex: palm 76 deg from facing
        down, median of 20 right-hand grasps): the palm stands vertical, fingers horizontal, index finger on top
        (grasp-frame z vertical), the power object point at `obj`. The heading about the vertical is left to the arm
        like ik_down (U8 has 6 joints), with a weak pull of the palm normal toward `heading` (x, y: away from the
        robot), so the hand approaches from the robot's side instead of between two items.
        Returns (q, pos_err_m, tilt_rad)."""
        names = self.chain(side)
        lo = np.array([self.limits[n][0] for n in names]) + 0.02
        hi = np.array([self.limits[n][1] for n in names]) - 0.02
        q = np.clip(np.array(q0 if q0 is not None else np.zeros(N_CHAIN), float), lo, hi)
        off, up = np.array(GRASP_OBJ_OFFSET), np.array([0.0, 0.0, 1.0])
        sgn = self._index_up(side)
        hd = np.array([heading[0], heading[1], 0.0])
        hd /= np.linalg.norm(hd)

        def err(qv):
            p, Rc = self.palm(side, dict(zip(names, qv)))
            n_h = Rc[:, 1] - up * (Rc[:, 1] @ up)
            n_h /= np.linalg.norm(n_h) + 1e-9
            if SIDE_PALM_TILT:  # palm faces down by this angle (fingers horizontal), like the EgoDex median grasp
                rot = np.r_[Rc[:, 0] @ up, Rc[:, 1] @ up + np.sin(SIDE_PALM_TILT),
                            sgn * Rc[:, 2] @ up - np.cos(SIDE_PALM_TILT)]
            else:
                rot = up - sgn * Rc[:, 2]
            return np.r_[obj - (p + Rc @ off), w_rot * rot, w_head * (hd - n_h)]

        e = err(q)
        for _ in range(iters):
            if np.linalg.norm(e[:3]) < tol and np.linalg.norm(e[3:6]) / w_rot < 10 * tol:
                break
            J = np.zeros((len(e), N_CHAIN))
            h = 1e-5
            for k in range(N_CHAIN):
                dq = q.copy()
                dq[k] += h
                J[:, k] = (e - err(dq)) / h
            step = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(len(e)), e)
            n = np.linalg.norm(step)
            if n > 0.3:
                step *= 0.3 / n
            q = np.clip(q + step, lo, hi)
            e = err(q)
        _, Rc = self.palm(side, dict(zip(names, q)))
        tilt = abs(float(np.arccos(np.clip(sgn * Rc[:, 2] @ up, -1.0, 1.0))) - SIDE_PALM_TILT)  # from the target
        return q, float(np.linalg.norm(e[:3])), tilt

    def ik(self, side, pos, R=None, q0=None, iters=200, w_rot=0.3, damping=0.02, tol=1e-3, rest=None, w_rest=0.0):
        """Damped least squares on the N_CHAIN-joint chain (arm joints + wrist). R=None: position only.
        Returns (q8, pos_err_m, rot_err_rad)."""
        names = self.chain(side)
        lo = np.array([self.limits[n][0] for n in names]) + 0.02
        hi = np.array([self.limits[n][1] for n in names]) - 0.02
        q = np.clip(np.array(q0 if q0 is not None else np.zeros(N_CHAIN), float), lo, hi)
        rest = None if rest is None else np.asarray(rest, float)

        def err(qv):
            qq = dict(zip(names, qv))
            p, Rc = self.palm(side, qq)
            e = [pos - p]
            if R is not None:
                e.append(w_rot * rot_err(Rc, R))
            return np.concatenate(e)

        e = err(q)
        for _ in range(iters):
            if np.linalg.norm(e[:3]) < tol and (R is None or np.linalg.norm(e[3:]) / w_rot < 10 * tol):
                break
            J = np.zeros((len(e), N_CHAIN))
            h = 1e-5
            for k in range(N_CHAIN):
                dq = q.copy()
                dq[k] += h
                J[:, k] = (e - err(dq)) / h  # d(-e)/dq = J of the pose
            A = J @ J.T + damping ** 2 * np.eye(len(e))
            step = J.T @ np.linalg.solve(A, e)
            if rest is not None and w_rest > 0:  # null-space pull toward the rest pose
                N = np.eye(N_CHAIN) - np.linalg.pinv(J) @ J
                step += N @ (w_rest * (rest - q))
            n = np.linalg.norm(step)
            if n > 0.3:
                step *= 0.3 / n
            q = np.clip(q + step, lo, hi)
            e = err(q)
        pe = float(np.linalg.norm(e[:3]))
        re = float(np.linalg.norm(e[3:]) / w_rot) if R is not None else 0.0
        return q, pe, re


# ---------------- grasp synergy 'power_v1' (top-down cage grasp of a ~50 mm object) ----------------
# Joint values (rad, same for both hands: the left URDF is the mirror with mirrored axes). Chosen from URDF FK, NOT
# from hardware (P3.1 will tune them):
#   g = 0    open: fingers straight, thumb folded back toward the wrist in the palm plane (at URDF zero the thumb
#            points 8.6 cm out of the palm and hits the table before the palm reaches the object)
#   g = 0.5  pre-shape: thumb tip at grasp-frame (-0.066, 0, 0) beside the object's near face, nothing more than
#            1.6 cm below the palm; fingers still straight. The thumb's swing from open to here dips ~6 cm below
#            the palm (its base is under the palm), so the expert pre-shapes while the hand is still high.
#   g = 1    closed: fingers curl onto the far face; thumb abducts to (-0.059, 0, 0) and squeezes the near face.
# Object centre in the grasp frame for this synergy: GRASP_OBJ_OFFSET (used by dual_orca_pick_plan).
HAND_OPEN = {"thumb_mcp": -0.85, "thumb_abd": -1.0, "thumb_pip": -0.75, "thumb_dip": 0.0,
             "index_mcp": 0.0, "index_pip": 0.0, "middle_mcp": 0.0, "middle_pip": 0.0,
             "ring_mcp": 0.0, "ring_pip": 0.0, "pinky_mcp": 0.0, "pinky_pip": 0.0,
             "index_abd": 0.0, "middle_abd": 0.0, "ring_abd": 0.0, "pinky_abd": 0.0}
THUMB_PRE = {"thumb_mcp": 0.68, "thumb_abd": -1.07, "thumb_pip": 1.22, "thumb_dip": 1.44}
HAND_CLOSED = {"thumb_mcp": 0.68, "thumb_abd": -0.72, "thumb_pip": 1.22, "thumb_dip": 1.44,
               "index_mcp": 1.17, "index_pip": 1.25, "middle_mcp": 1.17, "middle_pip": 1.25,
               "ring_mcp": 1.17, "ring_pip": 1.25, "pinky_mcp": 1.17, "pinky_pip": 1.25,
               "index_abd": 0.0, "middle_abd": 0.0, "ring_abd": 0.0, "pinky_abd": 0.0}
GRASP_OBJ_OFFSET = (-0.035, 0.0, 0.0)  # object centre in the grasp frame when grasped with power_v1
G_PRESHAPE = 0.5
HAND = ["wrist", "thumb_mcp", "thumb_abd", "thumb_pip", "thumb_dip", "index_abd", "index_mcp", "index_pip",
        "middle_abd", "middle_mcp", "middle_pip", "ring_abd", "ring_mcp", "ring_pip", "pinky_abd", "pinky_mcp",
        "pinky_pip"]
_LIM = None


def _overrides():
    import json

    from app.config import DUAL_EMBODIMENT

    return json.load(open(DUAL_EMBODIMENT, encoding="utf-8")).get("sim_overrides", {})


def _limits():
    global _LIM
    if _LIM is None:
        _LIM = {}
        for j in ET.parse(str(DUAL_URDF)).getroot().findall("joint"):
            l = j.find("limit")
            if l is not None and j.get("type") == "revolute":
                _LIM[j.get("name")] = (float(l.get("lower")), float(l.get("upper")))
        for n, (lo, hi) in _overrides().get("joint_limits_rad", {}).items():
            _LIM[n] = (float(lo), float(hi))
    return _LIM


# ---------------- grasp synergy 'egodex_v2' (learned from human EgoDex grasps, ORCA v2 hand) ----------------
# power_v1 above was set by hand for the ORCA v1 hand; on the v2 hand of the U8 its thumb values are outside the joint
# limits (thumb_abd -1.07 / -0.72 vs v2 -0.31..0.96, thumb_mcp 0.68 vs 0.58) and get clipped. egodex_v2 takes its open
# and closed hand postures from human cylinder grasps in Apple EgoDex, retargeted onto the ORCA v2 hand
# (egodex_grasp_library.py --synergy-out data/egodex_synergy_v2.json). As in the human data, the thumb and the fingers
# close together (no thumb pre-shape). Select it with STUDIO_HAND_SYNERGY=egodex_v2 (read at import).
SYNERGY = os.environ.get("STUDIO_HAND_SYNERGY", "power_v1")
_HUMAN = None


_SYN_FILES = {"side": "egodex_synergy_v2.json",  # 20 EgoDex cylinder picks, 80 % side grasps
              # 13 EgoDex vertical_pick_place picks of an upright purell bottle, palm < 40 deg from facing down
              # (median 30): the hand comes from above and sets the bottle down standing
              "top": "egodex_synergy_top_v2.json",
              # 5 EgoDex pour clips: a person holds a coke can from the side (palm 81-86 deg from facing down)
              "side_can": "human_synergy_side_can.json"}  # the user's own V grasp (4 WiLoR takes, 2026-11-28)
_SYN_CACHE = {}
HAND_MODE = "side"  # which human synergy grasp_pose uses; the shop expert sets it per episode (set_side_hand)


def human_synergy(mode=None):
    m = mode or HAND_MODE
    if m not in _SYN_CACHE:
        f = Path(__file__).resolve().parent / "data" / _SYN_FILES[m]
        _SYN_CACHE[m] = json.loads(f.read_text(encoding="utf-8"))
    return _SYN_CACHE[m]


if SYNERGY == "egodex_v2":
    GRASP_OBJ_OFFSET = tuple(human_synergy("side").get("grasp_obj_offset", GRASP_OBJ_OFFSET))
elif SYNERGY != "power_v1":
    raise ValueError(f"STUDIO_HAND_SYNERGY={SYNERGY!r}: expected power_v1 or egodex_v2")


# Thumb swung wide for the side approach (egodex_v2). EgoDex people reach for a can from above, so their open thumb is
# already near its closed pose (abd 0.18); coming in sideways, that thumb went through the far-back side of the can
# and tipped it (PhysX overlap: left_thumb_dp, 2026-11-28). At abd 0.95 the thumb tip is behind the palm plane; it
# closes to the human value together with the fingers (no early thumb).
# User (GUI, 2026-11-28, teddy): "the thumb is not open". abd +0.95 turns the thumb in across the palm, not out: the
# user's own V pose (slider window) opens it at the low limit, abd -0.31 (-18 deg). The side grasp of the teddy and
# the chips takes the user's open thumb.
SIDE_OPEN_OVERRIDE = {j: v for j, v in json.loads((Path(__file__).resolve().parent / "data" / "user_hand_pose_v_open.json")
                      .read_text(encoding="utf-8")).items() if j.startswith("thumb")}
EGODEX_OPEN_OVERRIDE = dict(SIDE_OPEN_OVERRIDE)  # active overrides: the shop expert sets them per episode (side grasp only)
SIDE_PALM_TILT = 0.0  # rad, set per item by the shop planner (ik_side reads it at call time)
# Fingers that start closing later (user 2026-12-09, water bottle: "close in order from the index to the little finger"):
# {finger: g at which it starts}, each finger then closes over the rest of g. None: all together (every older task).
CLOSE_STAGGER = None
DOWN_PITCH = 0.0  # rad, ik_down: fingers tilted down by this angle (elbow up, forearm sloping down to the item); shop2_sim sets it
# ik_down with DOWN_PITCH: (x, y) direction the row of fingertips must lie along (a box's long side, shop2_sim
# SHOP2_SNACK_GRASP); None = heading free as before. W_HEADING weights it against the position (m).
DOWN_HEADING = None
W_HEADING = 0.3
# ... and closed harder at the middle joint: the human thumb hardly bends (pip 0.29 -> 0.24) and its tip stopped ~2 mm
# short of the can, so only the fingertips touched and pulled the can over toward the wrist (sim seed 1). At 0.7 the
# tip presses the far back of the can toward the palm.
SIDE_CLOSED_OVERRIDE = {"thumb_pip": float(os.environ.get("STUDIO_THUMB_PIP_CLOSED", "0.7"))}
EGODEX_CLOSED_OVERRIDE = dict(SIDE_CLOSED_OVERRIDE)
# Top grasp (human top-grasp synergy): the people grasped a purell bottle wider than the cans, so the human closed
# thumb stops 6.4 cm from the index/middle fingertips (FK) and in sim it never touched the 5.2 cm cola (tip 1.2 cm off
# the surface, squeeze 0.3-1.2 Nm, the can stayed on the counter, 2026-11-28). As for the side grasp, the thumb closes
# past the surface: mcp 0.45 + pip 0.7 leave a 3.8 cm gap (cola 5.2, soda 4.6 cm wide).
# User 2026-12-04: on top the thumb must push against the fingers along the same line. mcp 0.45 / pip 0.7 left the
# thumb tip on the item's top face (FK: 5.6 cm above the centre, pointing at the fingers), so only the fingers held the
# near-round items and they slipped. Thumb scan (FK, milk / cola / snack): mcp 0.58, abd -0.31, pip 0.29, dip 0.8 puts
# the tip on the near face (y -1.6 cm, z +2.5 cm from the centre), opposite the index..pinky tips (y +1.6..3.2 cm,
# z +1.3..2.1 cm); the thumb meets the face at g ~0.8 and presses 1.1 (milk) .. 2.4 cm (cola) past it when closed.
TOP_CLOSED_OVERRIDE = {"thumb_mcp": float(os.environ.get("STUDIO_TOP_THUMB_MCP_CLOSED", "0.58")),
                       "thumb_abd": float(os.environ.get("STUDIO_TOP_THUMB_ABD_CLOSED", "-0.31")),
                       "thumb_pip": float(os.environ.get("STUDIO_TOP_THUMB_PIP_CLOSED", "0.29")),
                       "thumb_dip": float(os.environ.get("STUDIO_TOP_THUMB_DIP_CLOSED", "0.8"))}


# Top grasp open hand (user 2026-12-04: "spread the hand, then close everything at once"): fingers straight as in the
# human top data, the thumb spread out in the palm plane (power_v1 open thumb); every joint then closes together.
# ... the thumb as in the robot's initial hand (all thumb joints 0; user 2026-12-04: "for the top grasp the hand as in
# the initial position"), not the wide power_v1 spread (mcp -0.85, abd -1.0) used before. FK: the thumb clears the
# item while the hand comes down (snack 0.6 cm) and meets it from ~40 % of the closing.
TOP_OPEN_OVERRIDE = {j: 0.0 for j in ("thumb_mcp", "thumb_abd", "thumb_pip", "thumb_dip")}
# ... with the fingertips curled in (pip of index..pinky; the ORCA fingers have no separate dip): the snack boxes stand
# close together and the straight open fingers reached over the neighbours (user 2026-12-04)
TOP_OPEN_OVERRIDE.update({f"{f}_pip": float(os.environ.get("STUDIO_TOP_OPEN_PIP", "1.5"))
                          for f in ("index", "middle", "ring", "pinky")})


def set_side_hand(on, top=False, can=False):
    """Side-grasp thumb overrides on/off (in place: grasp_pose reads these dicts at call time); top=True switches
    grasp_pose to the human top-grasp synergy, can=True (with on) to the human side grasp of a can."""
    global HAND_MODE
    HAND_MODE = "top" if top else "side_can" if (on and can) else "side"
    for active, side_vals in ((EGODEX_OPEN_OVERRIDE, SIDE_OPEN_OVERRIDE), (EGODEX_CLOSED_OVERRIDE, SIDE_CLOSED_OVERRIDE)):
        active.clear()
        if on:
            active.update(side_vals)
    if top:
        EGODEX_CLOSED_OVERRIDE.update(TOP_CLOSED_OVERRIDE)
        EGODEX_OPEN_OVERRIDE.clear()
        EGODEX_OPEN_OVERRIDE.update(TOP_OPEN_OVERRIDE)
    if HAND_MODE == "side_can":  # the user's V: the human open thumb is already wide (abd 0.62), keep it as shown
        EGODEX_OPEN_OVERRIDE.clear()


def free_fingers(fingers):
    """Fingers left out of the grasp stay straight (mcp, pip 0) while the hand opens and closes (user 2026-12-04: the
    yakult, small, from above with thumb + index + middle, from the side with thumb + index; the unused fingers
    straight and free). Call after set_side_hand, which clears the overrides."""
    for f in fingers:
        for j in ("mcp", "pip"):
            EGODEX_OPEN_OVERRIDE[f"{f}_{j}"] = 0.0
            EGODEX_CLOSED_OVERRIDE[f"{f}_{j}"] = 0.0


def grasp_pose(g, side):
    """Hand joint targets (the 16 hand joints except the wrist) for synergy value g in [0, 1].
    power_v1: 0..G_PRESHAPE moves only the thumb (open -> pre-shape), G_PRESHAPE..1 closes the fingers and squeezes
    the thumb. egodex_v2: every joint moves from the human open posture to the human closed posture together."""
    L = _limits()
    g = float(np.clip(g, 0.0, 1.0))
    out = {}
    if SYNERGY == "egodex_v2":
        H = human_synergy()
        for j in HAND_CLOSED:
            lo, hi = L[f"{side}_{j}"]
            o = EGODEX_OPEN_OVERRIDE.get(j, H["open"][j])
            gj = g
            s0 = (CLOSE_STAGGER or {}).get(j.split("_")[0])
            if s0:  # this finger waits until g reaches s0, then closes fully by g = 1
                gj = float(np.clip((g - s0) / (1.0 - s0), 0.0, 1.0))
            v = o + gj * (EGODEX_CLOSED_OVERRIDE.get(j, H["closed"][j]) - o)
            out[f"{side}_{j}"] = float(np.clip(v, lo + 1e-3, hi - 1e-3))
        return out
    a = min(g / G_PRESHAPE, 1.0)  # thumb pre-shape phase
    b = max((g - G_PRESHAPE) / (1.0 - G_PRESHAPE), 0.0)  # closing phase
    for j in HAND_CLOSED:
        lo, hi = L[f"{side}_{j}"]
        if j in THUMB_PRE:
            v = HAND_OPEN[j] + a * (THUMB_PRE[j] - HAND_OPEN[j]) + b * (HAND_CLOSED[j] - THUMB_PRE[j])
        else:
            v = HAND_OPEN[j] + b * (HAND_CLOSED[j] - HAND_OPEN[j])
        out[f"{side}_{j}"] = float(np.clip(v, lo + 1e-3, hi - 1e-3))
    return out


def grasp_closure(qmap, side):
    """Measured synergy value (inverse of grasp_pose, 0..1): thumb pre-shape progress below G_PRESHAPE, mean finger
    flexion (mcp/pip of the 4 fingers) above it."""
    if SYNERGY == "egodex_v2":
        H = human_synergy()
        return float(np.clip(np.mean([(qmap[f"{side}_{f}_{j}"] - H["open"][f"{f}_{j}"])
                                      / (H["closed"][f"{f}_{j}"] - H["open"][f"{f}_{j}"])
                                      for f in FINGERS for j in ("mcp", "pip")]), 0.0, 1.0))
    fing = np.mean([(qmap[f"{side}_{f}_{j}"] - HAND_OPEN[f"{f}_{j}"]) / (HAND_CLOSED[f"{f}_{j}"] - HAND_OPEN[f"{f}_{j}"])
                    for f in FINGERS for j in ("mcp", "pip")])
    if fing > 0.02:
        return float(np.clip(G_PRESHAPE + (1 - G_PRESHAPE) * fing, 0.0, 1.0))
    th = (qmap[f"{side}_thumb_mcp"] - HAND_OPEN["thumb_mcp"]) / (THUMB_PRE["thumb_mcp"] - HAND_OPEN["thumb_mcp"])
    return float(np.clip(G_PRESHAPE * th, 0.0, G_PRESHAPE))


if __name__ == "__main__":
    k = Kin()
    for s in SIDES:
        p, R = k.palm(s, {})
        print(s, "grasp centre at zero pose", np.round(p, 3), "finger dir", np.round(R[:, 0], 2), "palm normal",
              np.round(R[:, 1], 2))
    # IK self-test: right hand, palm down, fingers forward, 20 cm in front of the right shoulder at 0.55 m
    Rt = np.stack([[0, -1, 0], [0, 0, -1], np.cross([0, -1, 0], [0, 0, -1])], 1).astype(float)
    for s, x in (("left", -0.25), ("right", 0.25)):
        q, pe, re = k.ik(s, np.array([x, -0.35, 0.55]), Rt, q0=np.r_[-0.6, 0, 0, -1.0, 0, 0, 0, 0])
        print(s, "IK", np.round(q, 2), f"pos err {pe * 1000:.1f} mm rot err {np.degrees(re):.1f} deg")
