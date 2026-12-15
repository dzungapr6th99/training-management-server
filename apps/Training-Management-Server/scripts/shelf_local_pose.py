"""Object-pose stress suites of task `shelfpicking_local_data` (P01 target pose, P02 clutter): the geometry, without Isaac.

The suites replay the saved E01 scenes (scenario id `P0x:<E01 id>`, as the fault suites F0x) and change the pose of the
target (P01) or of several items (P02) after the scene is placed, so the scenario files stay unchanged. The training data
has no such poses (every item stands upright, unturned): these are edge-case tests, reported as warnings, never part of
the pass / fail verdict.

Levels (measured on the settled pose, never on the commanded one, since a tilted item can fall further):
- P01 dev:  `lean`  - tilted 10-30 deg against a real support (the bin's side wall or the item in the other lane), plus a
                      turn about the vertical the gripper can still take; `yaw` - upright, turned within that limit.
- P01 test: `lying` (80-100 deg), `upside_down` (> 150 deg), `tumbled` (dropped from an unbalanced pose, any rest pose),
            `yaw_wide` (upright box turned past what the 8 cm gripper can take, up to 90 deg).
- P02 test only: `neighbour_lean` (an item of the other lane leans onto the target), `jumbled` (every item of the bin
                 tumbled).

`feasible`: a plain horizontal grasp at the expert's grip height can still close on the target: the target's section at
that height, across the fingers (world y), is narrower than the open gripper less a margin, and its top is above that
height. Approximate (sampled volume), for the report's "success on feasible trials" only.
"""

from __future__ import annotations

import math
import zlib

import numpy as np

POSE_SUITES = ("P01", "P02")  # src/services/shelf_local.POSE_SUITES
GRIP_OPEN = 0.08  # widest finger gap (shelf_local_sim.GRIP_MAX)
GRIP_MARGIN = 0.005  # room left between the open fingers and the item
DEV_LEAN = (10.0, 30.0)
DEV_YAW_MAX = 30.0
TEST_LYING = (80.0, 100.0)
TEST_UPSIDE_DOWN = 150.0
UPRIGHT = 5.0  # tilt under this counts as upright
KINDS = {("P01", "dev"): ("lean", "lean", "yaw"),  # lean twice as often as yaw
         ("P01", "test"): ("lying", "upside_down", "tumbled", "yaw_wide"),
         ("P02", "test"): ("neighbour_lean", "jumbled")}


# ------------------------------------------------------------------------------------------------ quaternions (w, x, y, z)
def quat_axis_angle(axis, deg: float) -> np.ndarray:
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    h = math.radians(deg) / 2
    return np.r_[math.cos(h), math.sin(h) * a]


def quat_mul(a, b) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_matrix(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def random_quat(rng: np.random.Generator) -> np.ndarray:
    u1, u2, u3 = rng.random(3)
    return np.array([math.sqrt(u1) * math.cos(2 * math.pi * u3), math.sqrt(1 - u1) * math.sin(2 * math.pi * u2),
                     math.sqrt(1 - u1) * math.cos(2 * math.pi * u2), math.sqrt(u1) * math.sin(2 * math.pi * u3)])


def tilt_deg(q) -> float:
    """Angle between the item's own up axis and the world's up axis."""
    return math.degrees(math.acos(float(np.clip(quat_matrix(q)[2, 2], -1.0, 1.0))))


def yaw_deg(q) -> float:
    """Turn about the vertical, folded to 0-90 deg (a box looks the same turned by 180 deg; 90 deg is crosswise): the
    heading of the item's own depth axis (x) in the horizontal plane. Meaningful while the item is near upright."""
    x = quat_matrix(q)[:, 0]
    a = abs(math.degrees(math.atan2(x[1], x[0]))) % 180.0
    return round(min(a, 180.0 - a), 2)


# ------------------------------------------------------------------------------------------------ item volume
def body_points(shape: str, dims, n: int = 9) -> np.ndarray:
    """Points of the item's volume in its own frame (centre at the origin): a grid for a box, a polar grid for a
    cylinder (dims = (diameter, diameter, height))."""
    d = np.asarray(dims, float)
    t = np.linspace(-0.5, 0.5, n)
    if shape == "box":
        g = np.stack(np.meshgrid(t, t, t, indexing="ij"), -1).reshape(-1, 3)
        return g * d
    r = np.linspace(0.0, d[0] / 2, n)
    a = np.linspace(0.0, 2 * math.pi, 2 * n, endpoint=False)
    rr, aa, zz = np.meshgrid(r, a, t * d[2], indexing="ij")
    return np.stack([rr * np.cos(aa), rr * np.sin(aa), zz], -1).reshape(-1, 3)


def world_points(shape: str, dims, pos, quat, n: int = 9) -> np.ndarray:
    return body_points(shape, dims, n) @ quat_matrix(quat).T + np.asarray(pos, float)


def section_width(shape: str, dims, pos, quat, z: float, band: float = 0.01) -> float | None:
    """Extent across the fingers (world y) of the item's volume within `band` of height `z`; None if the item does not
    reach that height."""
    p = world_points(shape, dims, pos, quat, 13)
    sel = p[np.abs(p[:, 2] - z) <= band]
    return float(sel[:, 1].max() - sel[:, 1].min()) if len(sel) else None


def graspable(shape: str, dims, pos, quat, grip_z: float) -> dict:
    """Plain horizontal grasp at `grip_z`: section narrower than the open gripper less the margin, top above it."""
    top = float(world_points(shape, dims, pos, quat)[:, 2].max())
    w = section_width(shape, dims, pos, quat, grip_z)
    ok = w is not None and w <= GRIP_OPEN - GRIP_MARGIN and top >= grip_z + 0.005
    return {"feasible": bool(ok), "section_width_m": None if w is None else round(w, 4), "top_m": round(top, 4)}


def yaw_limit_deg(shape: str, dims) -> float | None:
    """Largest turn about the vertical an upright item can take and still fit the open gripper (less the margin): depth
    x sin + width x cos <= 0.075 m. None = any turn (a cylinder). 0 = none (the cracker box is 7 cm wide already)."""
    if shape != "box":
        return None
    d0, d1 = float(dims[0]), float(dims[1])
    best = 0.0
    for tenth in range(0, 901):
        a = math.radians(tenth / 10)
        if d0 * math.sin(a) + d1 * math.cos(a) <= GRIP_OPEN - GRIP_MARGIN + 1e-9:
            best = tenth / 10
        else:
            break
    return best


# ------------------------------------------------------------------------------------------------ plans and labels
def stress_rng(suite: str, scenario_id: str) -> np.random.Generator:
    """Same draws for the same (suite, scene) on every run: a re-run reproduces the pose."""
    return np.random.default_rng(zlib.crc32(f"{suite}:{scenario_id}".encode()))


def kinds(suite: str, split: str, shape: str, dims, has_neighbour: bool) -> tuple[str, ...]:
    """Kinds this suite can draw for this target. P02 runs on test only (dev: none)."""
    out = KINDS.get((suite, split), ())
    lim = yaw_limit_deg(shape, dims)
    if "yaw" in out and lim is not None and lim < UPRIGHT:  # a turn the gripper can take does not exist
        out = tuple(k for k in out if k != "yaw")
    if "yaw_wide" in out and lim is None:  # any turn fits a cylinder
        out = tuple(k for k in out if k != "yaw_wide")
    if not has_neighbour:
        out = tuple(k for k in out if k != "neighbour_lean")
    return out


def yaw_for(kind: str, shape: str, dims, rng: np.random.Generator) -> float:
    """Turn about the vertical (deg, signed) drawn for a kind: within the gripper's limit on dev, past it on test."""
    lim = yaw_limit_deg(shape, dims)
    top = DEV_YAW_MAX if lim is None else min(DEV_YAW_MAX, lim)
    sign = 1.0 if rng.random() < 0.5 else -1.0
    if kind == "lean":
        return sign * float(rng.uniform(0.0, top))
    if kind == "yaw":
        return sign * float(rng.uniform(min(UPRIGHT, top), top))
    if kind == "yaw_wide":
        return sign * float(rng.uniform(min((lim or 0.0) + 3.0, 90.0), 90.0))
    return 0.0


def measured_class(tilt: float) -> str:
    if tilt < UPRIGHT:
        return "upright"
    if tilt <= 45.0:
        return "lean"
    if tilt <= 135.0:
        return "lying"
    return "upside_down"


def reached(kind: str, tilt: float, yaw: float, want_yaw: float, shape: str, dims) -> bool:
    """Is the settled pose the one this kind asks for?"""
    if kind in ("lean", "neighbour_lean"):
        return DEV_LEAN[0] <= tilt <= DEV_LEAN[1]
    if kind == "yaw":
        lim = yaw_limit_deg(shape, dims)
        return tilt < UPRIGHT and (lim is None or yaw <= lim)
    if kind == "yaw_wide":
        lim = yaw_limit_deg(shape, dims) or 0.0
        return tilt < UPRIGHT and yaw > lim
    if kind == "lying":
        return TEST_LYING[0] <= tilt <= TEST_LYING[1]
    if kind == "upside_down":
        return tilt > TEST_UPSIDE_DOWN
    return True  # tumbled / jumbled: any rest pose in the bin


def lean_pose(shape: str, dims, pos, tilt: float, yaw: float, side: float, support_y: float, floor_z: float,
              front_x: float):
    """Pose of an item leaning `tilt` deg toward `side` (+1 = +y) with its top touching a support face at `support_y`:
    turned `yaw` about the vertical, tilted about the world x axis, lowest point 1 mm above the floor, nearest point to
    the support 1 mm short of it, front no closer than `front_x`. Returns (position, quaternion)."""
    q = quat_mul(quat_axis_angle((1.0, 0.0, 0.0), -side * tilt), quat_axis_angle((0.0, 0.0, 1.0), yaw))
    p = body_points(shape, dims) @ quat_matrix(q).T
    x = max(float(pos[0]), front_x - float(p[:, 0].min()))
    z = floor_z + 0.001 - float(p[:, 2].min())
    y = support_y - side * 0.001 - (float(p[:, 1].max()) if side > 0 else float(p[:, 1].min()))
    return np.array([x, y, z]), q
