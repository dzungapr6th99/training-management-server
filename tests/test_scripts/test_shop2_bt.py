"""BT baselines of shop2 (classic_bt, bt_vlm): reading the request and finding the item from the head RGB-D view.

`shop2_bt` is plain numpy (the sim imports it on Isaac's python), so it is tested on a synthetic view: points sampled on
the items' surfaces the way the head camera's back-projected depth gives them, with the label colour on their sides.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[2] / "apps" / "Training-Management-Server" / "scripts"
spec = importlib.util.spec_from_file_location("shop2_bt", SCRIPTS / "shop2_bt.py")
bt = importlib.util.module_from_spec(spec)
sys.modules["shop2_bt"] = bt
spec.loader.exec_module(bt)

TYPES = {  # as shop2_sim.TYPES: (names, footprint, height)
    "coca_cola": (["coca", "coke", "coca cola"], (0.066, 0.066), 0.12),
    "pepsi": (["pepsi"], (0.066, 0.066), 0.12),
    "lime_soda": (["lime soda", "soda"], (0.066, 0.066), 0.12),
    "milk_carton": (["milk", "milk carton"], (0.052, 0.040), 0.124),
    "snack_box": (["snack", "snack box"], (0.104, 0.046), 0.15),
}
TOP = 1.1
RED, BLUE, GREY = (200, 30, 30), (30, 60, 200), (150, 150, 150)


def can(xy, rgb, r=0.033, h=0.12):
    """Points on a can's top disc (grey lid) and its side (label colour), 1 mm apart."""
    g = np.arange(-r, r, 0.001)
    gx, gy = np.meshgrid(g, g)
    disc = np.c_[gx.ravel(), gy.ravel()]
    disc = disc[np.linalg.norm(disc, axis=1) < r]
    lid = np.c_[disc + xy, np.full(len(disc), TOP + h)]
    a = np.linspace(0, 2 * np.pi, 400)
    zs = np.arange(TOP + 0.01, TOP + h, 0.004)
    side = np.array([(xy[0] + r * np.cos(t), xy[1] + r * np.sin(t), z) for t in a for z in zs])
    return np.r_[lid, side], np.r_[np.tile(GREY, (len(lid), 1)), np.tile(rgb, (len(side), 1))]


def box(xy, size, h, yaw=0.0):
    gx, gy = np.meshgrid(np.arange(-size[0] / 2, size[0] / 2, 0.001), np.arange(-size[1] / 2, size[1] / 2, 0.001))
    c, s = np.cos(yaw), np.sin(yaw)
    p = np.c_[gx.ravel() * c - gy.ravel() * s, gx.ravel() * s + gy.ravel() * c] + xy
    return np.c_[p, np.full(len(p), TOP + h)], np.tile(GREY, (len(p), 1))


def view(*parts):
    pts = np.concatenate([p for p, _ in parts])
    rgb = np.concatenate([c for _, c in parts]).astype(np.uint8)
    return pts.reshape(-1, 1, 3), rgb.reshape(-1, 1, 3)


def test_parse_request_reads_item_and_wing_in_both_prompt_styles():
    assert bt.parse_request("the coca is on the left wing. put the coca on the front counter", TYPES) == (
        "coca_cola", "left")
    assert bt.parse_request("the lime soda is on the right wing. put the lime soda on the front counter", TYPES) == (
        "lime_soda", "right")
    zones = "zones: left wing has pepsi, milk; right wing has coca, snack. put the snack on the front counter"
    assert bt.parse_request(zones, TYPES) == ("snack_box", "right")
    assert bt.parse_request("bring me something", TYPES) == (None, None)


def test_touching_cans_split_and_colour_tells_coca_from_pepsi():
    """Two cans touching (66 mm apart) and a milk carton of almost the same height: the disc erosion keeps one blob
    per can and none for the carton; the side colour names each can."""
    pts, rgb = view(can((-0.40, 0.10), RED), can((-0.40, 0.166), BLUE), box((-0.30, 0.10), (0.052, 0.040), 0.124))
    cands = bt.find_candidates(pts, rgb, TOP, "coca_cola", TYPES)
    assert len(cands) == 2
    by_colour = {c["colour"]: c["xy"] for c in cands}
    assert set(by_colour) == {"red", "blue"}
    assert np.allclose(by_colour["red"], (-0.40, 0.10), atol=0.006)
    assert np.allclose(by_colour["blue"], (-0.40, 0.166), atol=0.006)


def test_box_yaw_and_wing_and_reach_filters():
    pts, rgb = view(box((0.45, 0.05), (0.104, 0.046), 0.15, yaw=0.5))
    (c,) = bt.find_candidates(pts, rgb, TOP, "snack_box", TYPES)
    assert np.allclose(c["xy"], (0.45, 0.05), atol=0.006)
    assert abs(((c["yaw"] - 0.5 + np.pi / 2) % np.pi) - np.pi / 2) < 0.05  # the long side, either way round
    assert bt.on_wing([c], "right", 0.3) == [c] and bt.on_wing([c], "left", 0.3) == []
    stand = np.array([0.0, -0.44])
    assert bt.pick([c], stand) is c  # 0.49 m ahead: in reach
    assert bt.pick([c], np.array([0.0, -0.9])) is None  # 0.95 m ahead: out of reach


def test_vlm_box_picks_the_candidate_it_covers():
    k, cam_pos, cam_rot = (500.0, 500.0, 360.0, 360.0), np.array([0.0, -0.5, 1.7]), np.diag([1.0, -1.0, -1.0])
    cands = [{"xy": np.array([-0.4, 0.1])}, {"xy": np.array([0.4, 0.1])}]
    u, v = bt.project(np.r_[cands[1]["xy"], TOP + 0.12], k, cam_pos, cam_rot)
    assert bt.match_box(cands, [u - 20, v - 20, u + 20, v + 20], TOP + 0.12, k, cam_pos, cam_rot) is cands[1]
    assert bt.match_box(cands, None, TOP + 0.12, k, cam_pos, cam_rot) is None
