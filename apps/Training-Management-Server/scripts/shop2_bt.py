"""Perception of the shop2 behaviour-tree baselines (classic_bt, bt_vlm): which item the request asks for, and where it
stands, from the head RGB-D camera only (no sim ground truth). The sim (shop2_sim.py, BtAgent) owns the tree and the
skill; this module is plain numpy so it can be checked offline on saved views.

The tree, per request (like the shelf task's baselines, shelf_local_sim.baseline_skill):
  1. read the request: the item name and, when the text says it, the wing (`parse_request`);
  2. look at that wing with the head camera and find the item's candidates by their catalog size: the top surface at the
     item's height, eroded by a disc of the item's half-width, leaves one blob per item (`find_candidates`);
  3. tell the item from others of the same size: classic_bt by the colour of its side (the three cans share one size),
     bt_vlm by the box a VLM draws around it (`match_box`);
  4. take the candidate nearest the robot on that wing (`pick`), then run the expert's hand-written reach skill on it.
"""

from __future__ import annotations

import re

import numpy as np

CELL = 0.005  # m: grid of the top-surface map
CAP_BAND = (-0.015, 0.010)  # m around the item's catalog height: its top surface
SIDE_BAND = (0.03, 0.02)  # m above the counter / below the item top: its side, where the colour is
CAN_COLOUR = {"coca_cola": "red", "pepsi": "blue", "lime_soda": "green"}  # same size; the label colour tells them apart
VLM_PROMPT = (  # bt_vlm: vlm_client.ask(rgb, name, prompt=VLM_PROMPT); same reply format as the shelf's question
    "You are the eyes of a shop robot. The image is from the robot's head camera, looking down at one wing of a shop "
    "counter where grocery items stand in rows. A customer asked for the \"{target}\".\n"
    "Answer \"yes\" if a {target} is clearly visible, \"no\" if there is none, \"unsure\" if you cannot tell. If "
    "there are several, choose the one nearest the camera (lowest in the image) that nothing stands in front of.\n"
    "Reply with JSON only: {{\"decision\": \"yes\" | \"no\" | \"unsure\", {box_spec}, \"reason\": \"<short reason>\"}}. "
    "If it is not visible, use null for the box."
)
REACH_AHEAD = (0.36, 0.62)  # m ahead of the stand: the reach band (the expert's own target rule is 0.42-0.55)


def parse_request(task: str, types: dict) -> tuple[str | None, str | None]:
    """(item key, wing or None) from the request text. Names are matched longest first ("lime soda" before "soda")
    inside "put the <name> on ..." when the text has it, else anywhere. The wing: "the X is on the left wing" (loc
    prompts), or the zone list "left wing has ...; right wing has ..." (zones prompts)."""
    text = task.lower()
    names = sorted(((w, k) for k, v in types.items() for w in v[0]), key=lambda nk: -len(nk[0]))
    m = re.search(r"put the (.+?) on the", text)
    scope = m.group(1) if m else text
    key = next((k for w, k in names if re.search(rf"\b{re.escape(w)}\b", scope)), None)
    if key is None:
        return None, None
    m = re.search(r"is on the (left|right) wing", text)
    if m:
        return key, m.group(1)
    for wing in ("left", "right"):
        z = re.search(rf"{wing} wing has ([^;.]*)", text)
        if z and any(re.search(rf"\b{re.escape(w)}\b", z.group(1)) for w in types[key][0]):
            return key, wing
    return key, None


def _erode(occ: np.ndarray, radius_cells: int) -> np.ndarray:
    """Cells whose whole disc of `radius_cells` is occupied."""
    out = occ.copy()
    h, w = occ.shape
    r = radius_cells
    pad = np.pad(occ, r, constant_values=False)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r:
                out &= pad[r + dy:r + dy + h, r + dx:r + dx + w]
    return out


def _components(mask: np.ndarray) -> list[np.ndarray]:
    """4-connected components of a boolean grid, as (n, 2) arrays of (row, col)."""
    seen = np.zeros_like(mask, bool)
    out = []
    for r0, c0 in zip(*np.nonzero(mask), strict=True):
        if seen[r0, c0]:
            continue
        stack, cells = [(r0, c0)], []
        seen[r0, c0] = True
        while stack:
            r, c = stack.pop()
            cells.append((r, c))
            for rr, cc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if 0 <= rr < mask.shape[0] and 0 <= cc < mask.shape[1] and mask[rr, cc] and not seen[rr, cc]:
                    seen[rr, cc] = True
                    stack.append((rr, cc))
        out.append(np.array(cells))
    return out


def hue_class(rgb: np.ndarray) -> tuple[str | None, dict]:
    """red / blue / green / None from (n, 3) uint8 pixels: the hue of the saturated pixels, by majority."""
    if len(rgb) == 0:
        return None, {"n": 0}
    x = rgb.astype(np.float64) / 255.0
    mx, mn = x.max(1), x.min(1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-9), 0.0)
    keep = (sat > 0.35) & (mx > 0.12)
    if keep.sum() < 20:
        return None, {"n": int(len(rgb)), "saturated": int(keep.sum())}
    r, g, b = x[keep].T
    d = np.maximum(mx[keep] - mn[keep], 1e-9)
    hue = np.where(mx[keep] == r, ((g - b) / d) % 6, np.where(mx[keep] == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    votes = {"red": int(((hue < 25) | (hue > 330)).sum()), "green": int(((hue > 65) & (hue < 170)).sum()),
             "blue": int(((hue > 190) & (hue < 265)).sum())}
    best = max(votes, key=votes.get)
    share = votes[best] / int(keep.sum())
    return (best if share >= 0.4 else None), {"n": int(len(rgb)), "saturated": int(keep.sum()), **votes}


def find_candidates(points: np.ndarray, rgb: np.ndarray, top: float, key: str, types: dict) -> list[dict]:
    """Blobs that fit item `key`'s catalog size, from one head view. points: (H, W, 3) world points (NaN where no
    depth), rgb: (H, W, 3) the same render. Each candidate: centre xy, yaw of its long side (boxes), the side colour
    (cans) and how many top-surface cells it has."""
    _, fp, h = types[key][:3]
    pts = points.reshape(-1, 3)
    cols = rgb.reshape(-1, 3)
    ok = np.isfinite(pts).all(1)
    pts, cols = pts[ok], cols[ok]
    z = pts[:, 2] - top
    cap = (z > h + CAP_BAND[0]) & (z < h + CAP_BAND[1])
    if cap.sum() < 10:
        return []
    xy = pts[cap, :2]
    lo = xy.min(0) - 0.05
    ij = np.floor((xy - lo) / CELL).astype(int)
    shape = ij.max(0) + 1
    occ = np.zeros((shape[1], shape[0]), bool)  # rows = y, cols = x
    occ[ij[:, 1], ij[:, 0]] = True
    # fill pinholes left by the sampling before eroding (a cell between occupied neighbours on both sides)
    occ |= (np.roll(occ, 1, 0) & np.roll(occ, -1, 0)) | (np.roll(occ, 1, 1) & np.roll(occ, -1, 1))
    half = min(fp) / 2
    radius = max(1, int(0.8 * half / CELL))
    out = []
    for comp in _components(_erode(occ, radius)):
        centre = lo + (comp[:, ::-1].mean(0) + 0.5) * CELL
        yaw = 0.0
        if fp[0] != fp[1] and len(comp) > 2:  # boxes: the long side's heading from the blob's main axis
            c = comp[:, ::-1] - comp[:, ::-1].mean(0)
            w, v = np.linalg.eigh(c.T @ c)
            yaw = float(np.arctan2(v[1, -1], v[0, -1]))
        out.append({"xy": centre, "yaw": yaw, "cells": int(len(comp))})
    if key in CAN_COLOUR and out:
        # side points on a thin ring around each can, each given to the nearest can: a touching neighbour's label
        # must not vote for this one
        side = (z > SIDE_BAND[0]) & (z < h - SIDE_BAND[1])
        centres = np.array([c["xy"] for c in out])
        d = np.linalg.norm(pts[side, None, :2] - centres[None], axis=2)
        near = d.argmin(1)
        ring = np.abs(d.min(1) - half) < 0.006
        for i, cand in enumerate(out):
            cand["colour"], cand["colour_votes"] = hue_class(cols[side][ring & (near == i)])
    return out


def on_wing(cands: list[dict], wing: str | None, bay_half: float) -> list[dict]:
    if wing is None:
        return [c for c in cands if abs(c["xy"][0]) >= bay_half - 0.02]
    sign = -1.0 if wing == "left" else 1.0
    return [c for c in cands if sign * c["xy"][0] >= bay_half - 0.02]


def pick(cands: list[dict], stand: np.ndarray) -> dict | None:
    """The expert's own target rule on what the camera saw: among the candidates in the reach band, the column next to
    the bay (smallest |x|, 3 cm slack), and in it the one nearest the robot. None when none is in reach."""
    ahead = [c for c in cands if REACH_AHEAD[0] <= c["xy"][1] - stand[1] <= REACH_AHEAD[1]]
    if not ahead:
        return None
    x_in = min(abs(float(c["xy"][0])) for c in ahead)
    inner = [c for c in ahead if abs(float(c["xy"][0])) <= x_in + 0.03]
    return min(inner, key=lambda c: float(c["xy"][1]))


def project(p_world: np.ndarray, K, cam_pos, cam_rot) -> tuple[float, float]:
    """Pixel (u, v) of a world point for the camera of shelf_perception.backproject (looking down its -z)."""
    fx, fy, cx, cy = K
    c = (np.asarray(p_world, float) - np.asarray(cam_pos, float)) @ np.asarray(cam_rot, float)
    d = -c[2]
    return float(c[0] / d * fx + cx - 0.5), float(-c[1] / d * fy + cy - 0.5)


def match_box(cands: list[dict], box_px, top_z: float, K, cam_pos, cam_rot) -> dict | None:
    """The candidate whose top centre falls in the VLM's box (x1, y1, x2, y2 pixels); several: the one nearest the box
    centre."""
    if not box_px:
        return None
    x1, y1, x2, y2 = box_px
    inside = []
    for c in cands:
        u, v = project(np.r_[c["xy"], top_z], K, cam_pos, cam_rot)
        if x1 - 4 <= u <= x2 + 4 and y1 - 4 <= v <= y2 + 4:
            inside.append((abs(u - (x1 + x2) / 2) + abs(v - (y1 + y2) / 2), c))
    return min(inside, key=lambda t: t[0])[1] if inside else None
