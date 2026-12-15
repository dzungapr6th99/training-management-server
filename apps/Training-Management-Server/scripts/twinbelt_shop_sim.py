"""Shop expert of the TwinBelt robot (49 DOF): the waist turns to the item, the arm picks straight ahead (twinbelt_plan.py).

Reuses shop2_sim as a library (scene, items, head camera, recording, success limits, saving) and
replaces its reach expert. Same command line as shop2_sim --reach:
  D:\\Isaac\\isaacsim\\python.bat twinbelt_shop_sim.py --episodes 3                         GUI, watch
  D:\\Isaac\\isaacsim\\python.bat twinbelt_shop_sim.py --headless --episodes 40 --record DIR --results-json F
  ... --headless --port 5560 --agent-cameras camera1,camera1_depth --episodes 20 --seed 900000 --results-json F   evaluate a policy

Episode: head looks for the item -> arm from hanging to the ready pose in front of the chest -> waist turns (item straight ahead of
the shoulder) -> hand over the item, down, close, lift -> the waist alone turns the item to the front counter -> same joint path
down, open, up -> waist to the front, arm down. joint_full has 47 joints (arms, hands, waist_yaw last) + head pan / tilt.
An episode is kept only when the item stands on the front counter near the spot and nothing else was knocked (shop2_sim limits).
"""
import os
import sys

from twinbelt_plan import WAIST  # noqa: E402  (sets STUDIO_DUAL_EMBODIMENT)

SETTINGS = {  # the approved hand shapes and grip of the v2 data; top grasps only
    "SHOP2_YAKULT_TRIPOD": "1", "SHOP2_TRIPOD_KEYS": "yakult,brown_coffee", "SHOP2_SNACK_GRASP": "4m",
    "SHOP2_ITEM_FRICTION": "1.0", "SHOP2_PROMPT": "loc",
    "SHOP2_SCENE": "bay150",   # the wider counter (robot-resource/grocery_props/build_twinbelt_shop.py); cabinet150: two open cabinets (build_cabinet_shop.py)
}
for k_, v_ in SETTINGS.items():
    os.environ.setdefault(k_, v_)
for k_ in ("SHOP2_BASE_YAW", "SHOP2_CHAIN", "SHOP2_CROWD_RETRY"):  # switches of the old expert
    os.environ[k_] = "0"
for flag, val in (("--reach", None), ("--counter-top", "1.10"), ("--layout", "half")):
    if not any(a == flag or a.startswith(flag + "=") for a in sys.argv):
        sys.argv += [flag] if val is None else [flag, val]

import shop2_sim as Z  # noqa: E402  (starts Isaac Sim and builds the scene)

import numpy as np  # noqa: E402
import twinbelt_expert as X  # noqa: E402
import warp as wp  # noqa: E402

Z.YAW_J = WAIST            # control_step / aim_angles turn this joint
Z.YAW_VMAX = 0.57          # rad/s, limit only: turn_waist sets a smooth profile (joint limit 0.584)


def set_waist_drive():
    """shop2_sim's rig knows arms and hands only: the waist gets its own drive."""
    i = Z.dof.index(WAIST)
    dev = Z.art.get_dof_gains()[0].device
    val = lambda x: wp.array(np.array([[x]], np.float32), dtype=wp.float32, device=dev)  # noqa: E731
    lim = Z.E.limits[WAIST]
    Z.art.set_dof_gains(val(X.WAIST_KP), val(X.WAIST_KD), dof_indices=[i])
    Z.art.set_dof_max_efforts(val(lim["effort"]), dof_indices=[i])
    Z.art.set_dof_max_velocities(val(lim["velocity"]), dof_indices=[i])
    for sd in Z.SIDES:
        Z.art.set_dof_gains(val(X.WRIST_KP), val(X.WRIST_KD), dof_indices=[Z.dof.index(f"{sd}_wrist")])
    print(f"[twinbelt] {len(Z.ALL)} joints; waist drive {lim['effort']:.0f} Nm, {lim['velocity']:.2f} rad/s", flush=True)


# ---- hand cameras: one Orbbec Astra on each ORCA box (2026-12-13) ----
HAND_RES = int(os.environ.get("TWINBELT_HAND_RES", "360"))     # px, square: the middle of the Astra picture, as the head camera
HAND_CAMS = {}


def hand_cameras():
    """--record: RGB and depth of both hand Astras, depth registered to the colour picture (one render, as the head camera here)."""
    from isaacsim.sensors.experimental.rtx import CameraSensor
    from pxr import UsdGeom

    prims = {p.GetParent().GetName().split("_")[0]: p for p in Z.stage.Traverse()
             if p.GetName() == "hand_rgb_camera" and p.GetPath().pathString.startswith("/World/robot")}
    if sorted(prims) != ["left", "right"]:
        raise SystemExit(f"twinbelt_shop_sim: hand cameras missing in the robot USD ({sorted(prims)}), run hand_depth_cameras.py")
    for side, p in prims.items():
        c = UsdGeom.Camera(p)
        c.GetHorizontalApertureAttr().Set(c.GetVerticalApertureAttr().Get())
        HAND_CAMS[side] = CameraSensor(p.GetPath().pathString, resolution=(HAND_RES, HAND_RES), annotators=["rgb", "distance_to_image_plane"])
    print(f"[twinbelt] hand cameras recorded at {HAND_RES} px", flush=True)


if Z.args.record and os.environ.get("TWINBELT_HAND_CAMERAS", "1") == "1":
    hand_cameras()
_control_step, _save_episode = Z.control_step, Z.save_episode


def control_step(*a, **k):
    """the hand pictures of the same render and joint state as camera1 of this step."""
    if HAND_CAMS and Z.REC["on"]:
        if not Z.REC["camera1"]:
            Z.REC["hands"] = {s: ([], []) for s in HAND_CAMS}
        for s, cam in HAND_CAMS.items():
            rgb, d = cam.get_data("rgb")[0], cam.get_data("distance_to_image_plane")[0]
            Z.REC["hands"][s][0].append(np.zeros((HAND_RES, HAND_RES, 3), np.uint8) if rgb is None else rgb.numpy()[..., :3].astype(np.uint8))
            Z.REC["hands"][s][1].append(np.zeros((HAND_RES, HAND_RES), np.uint16) if d is None else
                                        np.clip(np.nan_to_num(d.numpy().reshape(HAND_RES, HAND_RES), nan=0, posinf=0, neginf=0) * 1000, 0, 65535).astype(np.uint16))
    return _control_step(*a, **k)


def save_episode(rec, path, info):
    """hand pictures next to the fields of shop2_sim: <side>_hand (T, H, W, 3) uint8, <side>_hand_depth_mm (T, H, W) uint16 (range limits are applied
    by the converter)."""
    extra = {}
    for s, (rgb, d) in rec.get("hands", {}).items():
        if len(rgb) != len(rec["camera1"]):
            raise RuntimeError(f"{s} hand camera: {len(rgb)} frames, head camera {len(rec['camera1'])}")
        extra[f"{s}_hand"], extra[f"{s}_hand_depth_mm"] = np.stack(rgb), np.stack(d)
    _np = np.savez_compressed
    np.savez_compressed = lambda f, **kw: _np(f, **kw, **extra)
    try:
        _save_episode(rec, path, info)
    finally:
        np.savez_compressed = _np


Z.control_step, Z.save_episode = control_step, save_episode
set_waist_drive()
X.bind(Z)
Z.reach_episode = X.safe_episode
Z.eval_task = X.eval_task     # --port: shop2_sim.evaluate_policy with the layouts and requests of this robot's data

_setup_eval_scene, _item_positions = Z.setup_eval_scene, Z.item_positions
EVAL = {"ep": None, "seen": []}


def item_positions():
    """Evaluation: keep the pose of every item at each policy step (twinbelt_eval_score.py reads them)."""
    p, q = _item_positions()
    if EVAL["ep"] is not None:
        EVAL["seen"].append((np.array(p, np.float32), np.array(q, np.float32)))
    return p, q


def save_item_track():
    if EVAL["ep"] is not None and EVAL["seen"]:
        ep, folder = EVAL["ep"], Z.args.results_json + ".tracks"
        os.makedirs(folder, exist_ok=True)
        np.savez_compressed(os.path.join(folder, f"{ep['seed']}.npz"), seed=ep["seed"], key=ep["key"], n_t=ep["n_t"], task=ep["task"],
                            side=ep["side"], start=ep["pos"], item_key=np.array(Z.ITEM_KEY), pos=np.stack([a for a, _ in EVAL["seen"]]),
                            quat=np.stack([b for _, b in EVAL["seen"]]))
    EVAL.update(ep=None, seen=[])


Z.item_positions = item_positions


def settle_camera():
    """The camera prim waits outside the robot until the first step and the renderer keeps a ghost of that view for some frames. A policy
    that saw it raised the arm before looking for the item: put the camera in the head and let the picture settle first."""
    if Z.head_cam is None:
        return
    eye, fwd = Z.head_pose()
    Z.XformPrim("/World/head_cam").set_world_poses(positions=np.array([eye]), orientations=np.array([Z.look_at_quat(eye, eye + fwd)]))
    for _ in range(40):
        Z.simulation_app.update()


def setup_eval_scene(ep):
    save_item_track()
    _setup_eval_scene(ep)
    settle_camera()
    EVAL["ep"] = ep


_evaluate_policy = Z.evaluate_policy


def evaluate_policy():
    try:
        _evaluate_policy()
    finally:
        save_item_track()


Z.evaluate_policy = evaluate_policy
Z.settle_camera = settle_camera
Z.setup_eval_scene = setup_eval_scene

if __name__ == "__main__":
    unsupported = [a for a in ("fr2_build", "fr2_cases", "bench_build", "bench", "agent_url", "chat", "still_check") if getattr(Z.args, a)]
    if unsupported:   # their target choice and grasp come from the old expert
        raise SystemExit(f"twinbelt_shop_sim: not supported yet with this robot: {unsupported}")
    Z.main()
