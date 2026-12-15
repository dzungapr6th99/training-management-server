"""Kinematic reach scan: which shelf bins can an arm pick from, with the tool going straight into the bin?

For a parametric pod-style shelf (columns x rows of open bins) and an arm from its URDF, each bin passes when, for some
mount (base height, distance to the shelf face):
  1. the tool can point horizontally into the bin (approach = +x, roll free) at the pick point, within joint limits;
  2. a straight insertion from `--pre` metres in front of the bin face to the pick point is solvable as one continuous
     joint path (no joint jumps > `--max-jump` rad between neighbouring points);
  3. along that path no link touches a shelf board: links are capsules between consecutive joint origins (radius per
     arm, smaller for the tool), boards are boxes (bin floors, side walls, back).
Kinematics only (no dynamics, no self-collision, no cable / gripper geometry beyond a capsule): a first cut to choose a
robot and a mount before building the Isaac scene, not a substitute for testing in sim.

    python shelf_reach_scan.py --urdf <franka robot.urdf> --tip right_gripper --tool 0.0 --radius 0.065 --name franka
    python shelf_reach_scan.py --urdf <ur10e.urdf> --tip tool0 --tool 0.15 --radius 0.075 --name ur10e

Writes `<out>/<name>.json` (every mount, every bin) and prints the best mount with a bin map (# = pass).
URDFs: Isaac Sim ships both (Franka: isaacsim.robot_motion.cumotion/robot_configurations/franka/robot.urdf;
UR: extsDeprecated/.../motion_policy_configs/universal_robots/<model>/<model>.urdf).
"""

from __future__ import annotations

import argparse
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


# ------------------------------------------------------------------------------------------------ kinematics
def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _tf(xyz, rpy):
    T = np.eye(4)
    T[:3, :3] = _rpy(*rpy)
    T[:3, 3] = xyz
    return T


def _rot(axis, q):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    T = np.eye(4)
    T[:3, :3] = np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * K @ K
    return T


class Chain:
    """Serial chain root -> tip from a URDF; revolute joints move, fixed joints are folded in. `tool` adds a straight
    extension along the tip's z axis (gripper / suction length the URDF does not model)."""

    def __init__(self, urdf: str, tip: str, tool: float):
        root = ET.parse(urdf).getroot()
        by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
        chain, link = [], tip
        while link in by_child:
            j = by_child[link]
            chain.append(j)
            link = j.find("parent").get("link")
        chain.reverse()
        self.steps = []  # (fixed origin T, axis or None)
        self.lower, self.upper, self.names = [], [], []
        for j in chain:
            o = j.find("origin")
            xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
            rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
            moving = j.get("type") in ("revolute", "continuous")
            axis = [float(v) for v in j.find("axis").get("xyz").split()] if moving else None
            self.steps.append((_tf(xyz, rpy), axis))
            if moving:
                lim = j.find("limit")
                lo, hi = (float(lim.get("lower")), float(lim.get("upper"))) if lim is not None else (-np.pi, np.pi)
                self.lower.append(lo)
                self.upper.append(hi)
                self.names.append(j.get("name"))
        self.tool = _tf([0, 0, tool], [0, 0, 0])
        self.lower, self.upper = np.array(self.lower), np.array(self.upper)
        self.n = len(self.names)

    def fk(self, q, base):
        """(tool frame 4x4, joint frames [(origin, world axis)], points along the arm for capsules)."""
        T, i, joints, pts = base.copy(), 0, [], [base[:3, 3].copy()]
        for origin, axis in self.steps:
            T = T @ origin
            if axis is not None:
                joints.append((T[:3, 3].copy(), T[:3, :3] @ np.asarray(axis, float)))
                T = T @ _rot(axis, q[i])
                i += 1
                pts.append(T[:3, 3].copy())
        flange = T[:3, 3].copy()
        T = T @ self.tool
        pts += [flange, T[:3, 3].copy()]
        return T, joints, pts


def ik(chain, base, target, approach, q0, iters=150, tol=2e-3, rng=None, lateral=None, either_sign=True):
    """Damped least squares on position (3) + approach direction (tool z -> `approach`). Roll about the approach is
    free unless `lateral` is given: then the tool y axis (a parallel gripper's finger axis) is also held along
    +-`lateral` (either sign: the fingers are symmetric), or exactly `lateral` with either_sign=False (a camera on
    one side of the hand must stay on that side)."""
    q = q0.copy()
    P = np.eye(3) - np.outer(approach, approach) if lateral is None else np.eye(3)
    for _ in range(iters):
        T, joints, _ = chain.fk(q, base)
        p, z = T[:3, 3], T[:3, 2]
        rot = np.cross(z, approach)
        if lateral is not None:
            y = T[:3, 1]
            lat = np.asarray(lateral, float)
            rot = rot + np.cross(y, lat if (y @ lat >= 0 or not either_sign) else -lat)
        e = np.concatenate([target - p, rot])
        if np.linalg.norm(e[:3]) < tol and np.linalg.norm(e[3:]) < 2e-2:
            return q, True
        J = np.zeros((6, chain.n))
        for k, (o, w) in enumerate(joints):
            J[:3, k] = np.cross(w, p - o)
            J[3:, k] = P @ w
        lam = 0.05
        dq = J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(6), e)
        q = np.clip(q + np.clip(dq, -0.3, 0.3), chain.lower, chain.upper)
    return q, False


# ------------------------------------------------------------------------------------------------ shelf
class Shelf:
    """Open bins, front face at x = `face`, centred on y = 0. Boards: bin floors / tops, side walls, back wall."""

    def __init__(self, a, face):
        self.a, self.face = a, face
        W, H, D, t = a.bin_w, a.bin_h, a.bin_d, a.board
        width = a.cols * W
        y0 = -width / 2
        boxes = []
        for r in range(a.rows + 1):  # horizontal boards
            z = a.bottom + r * H
            boxes.append(((face, face + D), (y0, y0 + width), (z - t, z)))
        for c in range(a.cols + 1):  # vertical walls
            y = y0 + c * W
            boxes.append(((face, face + D), (y - t / 2, y + t / 2), (a.bottom - t, a.bottom + a.rows * H)))
        boxes.append(((face + D, face + D + t), (y0, y0 + width), (a.bottom - t, a.bottom + a.rows * H)))  # back
        self.boxes = [np.array(b) for b in boxes]

    def bin_target(self, r, c):
        a = self.a
        y = -a.cols * a.bin_w / 2 + (c + 0.5) * a.bin_w
        z = a.bottom + r * a.bin_h + a.pick_height
        return np.array([self.face + a.depth * a.bin_d, y, z]), np.array([self.face - a.pre, y, z])

    def hits(self, pts, radii):
        for (p0, p1), rad in zip(zip(pts[:-1], pts[1:]), radii):
            for s in np.linspace(0, 1, 8):
                x = p0 + s * (p1 - p0)
                for b in self.boxes:
                    d = np.linalg.norm(np.maximum(np.maximum(b[:, 0] - x, x - b[:, 1]), 0))
                    if d < rad:
                        return True
        return False


# ------------------------------------------------------------------------------------------------ scan
def check_bin(chain, base, shelf, r, c, a, rng, seeds):
    target, pre = shelf.bin_target(r, c)
    approach = np.array([1.0, 0.0, 0.0])
    for q0 in seeds:
        q, ok = ik(chain, base, pre, approach, q0)
        if not ok:
            continue
        path_ok, qs = True, [q]
        for s in np.linspace(0, 1, a.path_points)[1:]:
            qn, ok = ik(chain, base, pre + s * (target - pre), approach, qs[-1], iters=60)
            if not ok or np.abs(qn - qs[-1]).max() > a.max_jump:
                path_ok = False
                break
            qs.append(qn)
        if not path_ok:
            continue
        clear = True
        for qq in qs:
            _, _, pts = chain.fk(qq, base)
            radii = [a.radius] * (len(pts) - 2) + [a.tool_radius]
            if shelf.hits(pts, radii):
                clear = False
                break
        if clear:
            margin = float(np.min(np.minimum(qs[-1] - chain.lower, chain.upper - qs[-1])))
            return {"pass": True, "q": np.round(qs[-1], 3).tolist(), "limit_margin": round(margin, 3)}
    return {"pass": False}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--urdf", required=True)
    ap.add_argument("--tip", required=True, help="tip link (Franka: right_gripper = TCP; UR: tool0 = flange)")
    ap.add_argument("--tool", type=float, default=0.0, help="tool length beyond the tip along its z (m)")
    ap.add_argument("--radius", type=float, default=0.07, help="capsule radius of the arm links (m)")
    ap.add_argument("--tool-radius", type=float, default=0.04)
    ap.add_argument("--name", required=True)
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--bin-w", type=float, default=0.33)
    ap.add_argument("--bin-h", type=float, default=0.30)
    ap.add_argument("--bin-d", type=float, default=0.35)
    ap.add_argument("--board", type=float, default=0.02)
    ap.add_argument("--bottom", type=float, default=0.15, help="height of the lowest bin floor (m)")
    ap.add_argument("--pick-height", type=float, default=0.10, help="pick point above the bin floor (m)")
    ap.add_argument("--depth", type=float, default=0.55, help="pick point depth as a fraction of the bin depth")
    ap.add_argument("--pre", type=float, default=0.10, help="start of the straight insertion, in front of the face (m)")
    ap.add_argument("--path-points", type=int, default=8)
    ap.add_argument("--max-jump", type=float, default=0.35)
    ap.add_argument("--mount-heights", default="0.0,0.4,0.7,1.0")
    ap.add_argument("--distances", default="0.35,0.45,0.55,0.65,0.75,0.85,0.95")
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--out", default="results/shelf_reach")
    a = ap.parse_args()

    chain = Chain(a.urdf, a.tip, a.tool)
    rng = np.random.default_rng(0)
    seeds = [np.clip(np.zeros(chain.n), chain.lower, chain.upper)] + [
        rng.uniform(np.maximum(chain.lower, -np.pi), np.minimum(chain.upper, np.pi)) for _ in range(a.seeds)]
    print(f"[reach] {a.name}: {chain.n} joints {chain.names}; shelf {a.cols}x{a.rows} bins "
          f"{a.bin_w}x{a.bin_h}x{a.bin_d} m, floors from {a.bottom} m", flush=True)
    mounts, t0 = [], time.time()
    for h in map(float, a.mount_heights.split(",")):
        base = np.eye(4)
        base[2, 3] = h
        for dist in map(float, a.distances.split(",")):
            shelf = Shelf(a, dist)
            bins = {f"{r},{c}": check_bin(chain, base, shelf, r, c, a, rng, seeds)
                    for r in range(a.rows) for c in range(a.cols)}
            n = sum(b["pass"] for b in bins.values())
            mounts.append({"mount_height": h, "distance": dist, "pass": n, "bins": bins})
            print(f"[reach] mount {h:.1f} m, face at {dist:.2f} m: {n}/{a.rows * a.cols} bins "
                  f"({time.time() - t0:.0f}s)", flush=True)
    best = max(mounts, key=lambda m: (m["pass"], -abs(m["mount_height"] - 0.7)))
    grid = []
    for r in reversed(range(a.rows)):
        z = a.bottom + r * a.bin_h
        grid.append(f"  {z:4.2f} m | " + " ".join("#" if best["bins"][f"{r},{c}"]["pass"] else "." for c in range(a.cols)))
    print(f"[reach] best: mount {best['mount_height']} m, face at {best['distance']} m: {best['pass']}/"
          f"{a.rows * a.cols}\n" + "\n".join(grid), flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.name}.json").write_text(json.dumps(
        {"robot": a.name, "urdf": Path(a.urdf).name, "tip": a.tip, "tool": a.tool, "joints": chain.names,
         "shelf": {k: getattr(a, k) for k in ("cols", "rows", "bin_w", "bin_h", "bin_d", "board", "bottom",
                                                 "pick_height", "depth", "pre")},
         "radius": a.radius, "tool_radius": a.tool_radius, "best": {k: best[k] for k in ("mount_height", "distance", "pass")},
         "grid_best": grid, "mounts": mounts}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
