"""Classical RGB-D perception for the BT baselines of `shelfpicking_local_data` (PRD v1.3: `classic_bt`, `hybrid_bt`).

No learning anywhere in this file: the wrist camera's depth image, taken with the hand parked in front of the bin, is
turned into world points, cut to the bin's inside, split into segments where the depth jumps, and each segment is
measured (front face, lateral extent, height). The target is then found by its catalog size (`classic_bt`) or by the
VLM's box (`hybrid_bt`). numpy only, so it runs on Isaac's python and in the backend's tests.

Conventions: world z up; the robot faces +x, so an item's front face is its smallest x. USD cameras look along -Z of
their frame with +Y up and +X right; `distance_to_image_plane` is the depth along the optical axis.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

STRIDE = 2  # segment on every 2nd pixel: 320 x 240 is plenty for 6-20 cm items at 10-45 cm
JUMP_M = 0.010  # two neighbouring pixels belong to the same item when their world points are closer than this
MIN_PIXELS = 40  # smaller segments are noise or slivers of an item hidden behind another
FLOOR_CLEAR = 0.008  # points this close to the bin floor are the floor
WALL_CLEAR = 0.006  # ... and to the side walls, the back and the board above are the bin


@dataclass
class Segment:
    """One item as the camera sees it (world frame, metres)."""

    front_x: float  # nearest face (5th percentile of x: robust to a few stray points)
    y_min: float
    y_max: float
    top_z: float
    n: int
    pixels: np.ndarray = field(repr=False)  # (k, 2) row, col in the full image

    @property
    def width(self) -> float:
        return self.y_max - self.y_min

    @property
    def y_center(self) -> float:
        return (self.y_min + self.y_max) / 2


def intrinsics(width: int, height: int, focal_mm: float, h_aperture_mm: float) -> tuple[float, float, float, float]:
    """Pinhole intrinsics of a USD camera with square pixels: fx = fy from the horizontal aperture."""
    fx = width * focal_mm / h_aperture_mm
    return fx, fx, width / 2.0, height / 2.0


def quat_to_rot(q_wxyz) -> np.ndarray:
    w, x, y, z = (float(v) for v in q_wxyz)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def backproject(depth: np.ndarray, K, cam_pos, cam_rot) -> np.ndarray:
    """(H, W, 3) world points of a depth image; NaN where there is no finite depth."""
    fx, fy, cx, cy = K
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w].astype(np.float64)
    d = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan).astype(np.float64)
    cam = np.stack([(u + 0.5 - cx) / fx * d, -(v + 0.5 - cy) / fy * d, -d], axis=-1)
    return cam @ np.asarray(cam_rot, float).T + np.asarray(cam_pos, float)


def bin_mask(points: np.ndarray, bin_box, lip: float = 0.0) -> np.ndarray:
    """Points inside the bin, off its floor, walls, back and the board above. `bin_box`: (x0, x1, y0, y1, z0, z1)
    of the bin's inside (x0 = shelf face, z0 = floor). `lip`: height of the board along the bin's front edge; points
    below its top are dropped too, or every item standing against the lip joins it into one segment (items are measured
    by their front face and their top, so their lowest centimetres are not needed)."""
    x0, x1, y0, y1, z0, z1 = bin_box
    x, y, z = points[..., 0], points[..., 1], points[..., 2]
    with np.errstate(invalid="ignore"):
        return ((x > x0 - 0.01) & (x < x1 - WALL_CLEAR) & (y > y0 + WALL_CLEAR) & (y < y1 - WALL_CLEAR)
                & (z > z0 + max(FLOOR_CLEAR, lip + FLOOR_CLEAR)) & (z < z1 - WALL_CLEAR))


def segment(points: np.ndarray, mask: np.ndarray, floor_z: float, stride: int = STRIDE,
            jump: float = JUMP_M, min_pixels: int = MIN_PIXELS) -> list[Segment]:
    """Connected components of the masked pixels (4-neighbours on a `stride` grid) where neighbouring world points are
    within `jump`: an item standing in front of another breaks at the depth step between them. Largest first."""
    pts = points[::stride, ::stride]
    m = mask[::stride, ::stride]
    h, w = m.shape
    label = np.full((h, w), -1, np.int32)
    segs: list[Segment] = []
    for r0, c0 in zip(*np.nonzero(m)):
        if label[r0, c0] >= 0:
            continue
        k = len(segs)
        label[r0, c0] = k
        queue, members = deque([(r0, c0)]), []
        while queue:
            r, c = queue.popleft()
            members.append((r, c))
            p = pts[r, c]
            for rr, cc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if 0 <= rr < h and 0 <= cc < w and m[rr, cc] and label[rr, cc] < 0:
                    if np.abs(pts[rr, cc] - p).max() < jump:
                        label[rr, cc] = k
                        queue.append((rr, cc))
        idx = np.array(members)
        segs.append(_measure(pts[idx[:, 0], idx[:, 1]], idx * stride, floor_z))
    keep = [s for s in segs if s.n >= min_pixels]
    return sorted(keep, key=lambda s: -s.n)


def _measure(p: np.ndarray, pixels: np.ndarray, floor_z: float) -> Segment:
    return Segment(front_x=float(np.percentile(p[:, 0], 5)), y_min=float(np.percentile(p[:, 1], 2)),
                   y_max=float(np.percentile(p[:, 1], 98)), top_z=float(np.percentile(p[:, 2], 98)), n=len(p),
                   pixels=pixels)


def catalog_dims(shape: str, size) -> tuple[float, float, float]:
    """(depth x, width y, height z) of a catalog item; a cylinder is (diameter, diameter, height)."""
    return (size[0], size[1], size[2]) if shape == "box" else (size[0], size[0], size[1])


def match_by_size(segs: list[Segment], dims, floor_z: float, max_err: float = 0.35) -> tuple[int | None, float | None]:
    """`classic_bt`: the segment whose visible width and height fit the target's catalog size best (relative error,
    summed). None when nothing fits within `max_err` (a hidden or merged item cannot be told apart by size alone)."""
    best, best_err = None, None
    for i, s in enumerate(segs):
        err = abs(s.width - dims[1]) / dims[1] + abs((s.top_z - floor_z) - dims[2]) / dims[2]
        if best_err is None or err < best_err:
            best, best_err = i, err
    if best is None or best_err is None or best_err > max_err:
        return None, best_err
    return best, best_err


def match_by_box(segs: list[Segment], box_px, min_share: float = 0.3) -> int | None:
    """`hybrid_bt`: the segment with the largest share of its pixels inside the VLM's box (x1, y1, x2, y2 pixels)."""
    x1, y1, x2, y2 = box_px
    best, best_share = None, min_share
    for i, s in enumerate(segs):
        rows, cols = s.pixels[:, 0], s.pixels[:, 1]
        share = float(np.mean((cols >= x1) & (cols <= x2) & (rows >= y1) & (rows <= y2)))
        if share > best_share:
            best, best_share = i, share
    return best


OBSTACLE_DEPTH = 0.06  # the camera sees a neighbour's front only: give it this depth behind its front face


def world_model(segs: list[Segment], target_idx: int, target_name: str, target_shape: str, target_dims,
                floor_z: float) -> dict[str, tuple[np.ndarray, np.ndarray, str]]:
    """What the hand-written skill plans with: the target at its catalog size behind the front face the camera saw,
    every other segment as an obstacle box (measured front, width and height). name -> (centre, dims, shape)."""
    out: dict[str, tuple[np.ndarray, np.ndarray, str]] = {}
    t = segs[target_idx]
    d = np.asarray(target_dims, float)
    out[target_name] = (np.array([t.front_x + d[0] / 2, t.y_center, floor_z + d[2] / 2]), d, target_shape)
    for i, s in enumerate(segs):
        if i == target_idx:
            continue
        h = max(0.01, s.top_z - floor_z)
        out[f"obstacle_{i}"] = (np.array([s.front_x + OBSTACLE_DEPTH / 2, s.y_center, floor_z + h / 2]),
                                np.array([OBSTACLE_DEPTH, max(0.01, s.width), h]), "box")
    return out
