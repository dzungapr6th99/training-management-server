"""BT baselines of shelf picking (PRD v1.3): the classical RGB-D perception and the VLM reply parsing.

Both modules are plain Python (the sim imports them on Isaac's python), so they are tested here on a synthetic wrist
view: boxes standing in a bin, ray-cast into a depth image the way Isaac's `distance_to_image_plane` reports it.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "apps" / "Training-Management-Server" / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses look their module up while the class is built
    spec.loader.exec_module(mod)
    return mod


sp = _load("shelf_perception")
vlm = _load("vlm_client")

# a bin like the sim's gripper layout: face at x = 0.55, floor at z = 0.45, inner width 0.46 m, depth 0.35 m
FACE_X, FLOOR, Y_LEFT, BIN_W, BIN_D, BIN_H = 0.55, 0.45, 0.23, 0.46, 0.35, 0.28
INSIDE = (FACE_X, FACE_X + BIN_D, Y_LEFT - BIN_W, Y_LEFT, FLOOR, FLOOR + BIN_H)
# wrist camera parked 10 cm in front of the bin, looking along +x with z up (USD camera: -Z forward, +Y up, +X right)
CAM_P = np.array([FACE_X - 0.10, 0.0, FLOOR + 0.15])
CAM_R = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # columns: camera x, y, z in the world
W, H = 320, 240
K = sp.intrinsics(W, H, 12.0, 20.955)


def _render(boxes):
    """Depth (along the optical axis) of axis-aligned boxes [(lo, hi)], the bin floor and its back wall."""
    fx, fy, cx, cy = K
    v, u = np.mgrid[0:H, 0:W].astype(float)
    d_cam = np.stack([(u + 0.5 - cx) / fx, -(v + 0.5 - cy) / fy, -np.ones_like(u)], -1)
    d = d_cam @ CAM_R.T  # world direction per pixel, scaled so t = depth
    best = np.full((H, W), np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        for lo, hi in boxes:
            t0 = (np.asarray(lo) - CAM_P) / d
            t1 = (np.asarray(hi) - CAM_P) / d
            tn = np.nanmax(np.minimum(t0, t1), -1)
            tf = np.nanmin(np.maximum(t0, t1), -1)
            hit = (tn <= tf) & (tn > 0)
            best = np.where(hit & (tn < best), tn, best)
        for axis, value in ((2, FLOOR), (0, FACE_X + BIN_D)):  # floor and back wall
            t = (value - CAM_P[axis]) / d[..., axis]
            best = np.where((t > 0) & (t < best), t, best)
    return best


def _box(front_x, y_center, dims):
    dx, dy, dz = dims
    return (front_x, y_center - dy / 2, FLOOR), (front_x + dx, y_center + dy / 2, FLOOR + dz)


SUGAR = (0.08, 0.065, 0.16)
CRACKER = (0.10, 0.07, 0.12)
PUDDING = (0.12, 0.06, 0.10)
SCENE = [_box(0.62, 0.09, SUGAR), _box(0.60, -0.08, CRACKER), _box(0.75, 0.09, PUDDING)]  # pudding behind the sugar


def _segments():
    pts = sp.backproject(_render(SCENE), K, CAM_P, CAM_R)
    return sp.segment(pts, sp.bin_mask(pts, INSIDE), FLOOR)


def test_backproject_recovers_the_front_faces():
    segs = _segments()
    assert len(segs) >= 2
    fronts = sorted(round(s.front_x, 2) for s in segs)
    assert fronts[0] == pytest.approx(0.60, abs=0.01) and 0.62 in [pytest.approx(f, abs=0.01) for f in fronts]


def test_classic_finds_the_target_by_catalog_size():
    segs = _segments()
    idx, err = sp.match_by_size(segs, SUGAR, FLOOR)
    assert idx is not None and err < 0.2
    s = segs[idx]
    assert s.front_x == pytest.approx(0.62, abs=0.01)
    assert s.y_center == pytest.approx(0.09, abs=0.01)
    assert s.width == pytest.approx(SUGAR[1], abs=0.012)
    assert s.top_z - FLOOR == pytest.approx(SUGAR[2], abs=0.012)


def test_classic_tells_neighbours_apart_and_refuses_a_missing_item():
    segs = _segments()
    idx_cracker, _ = sp.match_by_size(segs, CRACKER, FLOOR)
    idx_sugar, _ = sp.match_by_size(segs, SUGAR, FLOOR)
    assert idx_cracker is not None and idx_cracker != idx_sugar
    assert segs[idx_cracker].y_center == pytest.approx(-0.08, abs=0.01)
    tall = (0.06, 0.06, 0.26)  # nothing that tall in the bin
    assert sp.match_by_size(segs, tall, FLOOR)[0] is None


def test_world_model_puts_the_target_behind_its_front_face_and_neighbours_as_obstacles():
    segs = _segments()
    idx, _ = sp.match_by_size(segs, SUGAR, FLOOR)
    world = sp.world_model(segs, idx, "sugar box", "box", SUGAR, FLOOR)
    centre, dims, shape = world["sugar box"]
    assert centre == pytest.approx([0.62 + SUGAR[0] / 2, 0.09, FLOOR + SUGAR[2] / 2], abs=0.012)
    assert shape == "box" and tuple(dims) == SUGAR
    obstacles = [v for k, v in world.items() if k.startswith("obstacle_")]
    assert any(abs(c[1] + 0.08) < 0.015 and abs(c[0] - c_dims[0] / 2 - 0.60) < 0.015 for c, c_dims, _ in obstacles)


def test_hybrid_picks_the_segment_inside_the_vlm_box():
    segs = _segments()
    idx, _ = sp.match_by_size(segs, SUGAR, FLOOR)
    rows, cols = segs[idx].pixels[:, 0], segs[idx].pixels[:, 1]
    box = (cols.min() - 3, rows.min() - 3, cols.max() + 3, rows.max() + 3)
    assert sp.match_by_box(segs, box) == idx
    assert sp.match_by_box(segs, (0, 0, 2, 2)) is None


def test_vlm_parse_reads_qwen_boxes_in_0_1000():
    d, box, reason = vlm.parse('{"decision": "yes", "bbox_2d": [100, 200, 300, 500], "reason": "front, narrow"}',
                               "ollama", 640, 480)
    assert d == "yes" and box == [64.0, 96.0, 192.0, 240.0] and reason == "front, narrow"


def test_vlm_parse_reorders_gemini_boxes():
    d, box, _ = vlm.parse('```json\n{"decision": "yes", "box_2d": [200, 100, 500, 300]}\n```', "gemini", 640, 480)
    assert d == "yes" and box == [64.0, 96.0, 192.0, 240.0]


@pytest.mark.parametrize("text", ["not json at all", '{"decision": "maybe"}', '{"decision": "yes", "bbox_2d": null}',
                                  '{"decision": "yes", "bbox_2d": [1, 2, 3]}'])
def test_vlm_parse_anything_unclear_is_unsure(text):
    d, box, _ = vlm.parse(text, "ollama", 640, 480)
    assert d == "unsure" and box is None


def test_vlm_parse_keeps_no_without_a_box():
    assert vlm.parse('{"decision": "no", "bbox_2d": null, "reason": "blocked"}', "ollama", 640, 480)[:2] == ("no", None)


def test_vlm_unreachable_server_is_an_unsure_answer(monkeypatch):
    monkeypatch.setenv("SHELF_VLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:9")  # nothing listens on the discard port
    monkeypatch.setenv("SHELF_VLM_TIMEOUT", "2")
    monkeypatch.setattr(vlm, "encode_jpeg", lambda rgb: "")  # PIL is on Isaac's python, not necessarily here
    ans = vlm.ask(np.zeros((48, 64, 3), np.uint8), "sugar box")
    assert ans.decision == "unsure" and ans.box_px is None and "URLError" in ans.reason


@pytest.mark.parametrize("k", [-1, 1])
def test_vlm_box_on_an_upright_image_maps_back_to_the_camera_image(k):
    img = np.zeros((480, 640), int)
    img[100:150, 300:400] = 1
    rows, cols = np.nonzero(np.rot90(img, k))
    box = [cols.min(), rows.min(), cols.max(), rows.max()]
    assert vlm.unrotate_box(box, k, 480, 640) == [300, 100, 399, 149]
