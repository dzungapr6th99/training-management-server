"""Shop v3 phase 1: the grocery counter scene with the pan/tilt U8, arms hanging (home), head scanning along the wings.

Visual check only (no data is written besides debug PNGs): GUI by default, --headless to just dump the head-camera
images. Run with Isaac python from this folder:
  set STUDIO_DUAL_EMBODIMENT=D:\\AI-20K\\P-005\\robot-resource\\yellowarm_orca_dual_u8_pantilt\\embodiment_pan_tilt.yaml
  D:\\Isaac\\isaacsim\\python.bat shop2_scene_check.py
"""
import argparse
import json
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--out", default=r"E:\AI-20K\results\shop2_phase1")
parser.add_argument("--stand", type=float, nargs=2, default=(0.0, -0.45), help="robot base x y in the scene")
parser.add_argument("--top", action="store_true", help="outside camera looks down from above")
parser.add_argument("--loop", action="store_true", help="GUI: keep repeating the head sweep")
args, _ = parser.parse_known_args()

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
os.environ.setdefault("STUDIO_DUAL_EMBODIMENT",
                      os.path.join(ROOT, "robot-resource", "yellowarm_orca_dual_u8_pantilt", "embodiment_pan_tilt.yaml"))
sys.stdout.reconfigure(line_buffering=True)

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": args.headless, "width": 1600, "height": 900})

import isaacsim.core.experimental.utils.stage as stage_utils  # noqa: E402
import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.experimental.objects import DomeLight  # noqa: E402
from isaacsim.core.experimental.prims import Articulation, XformPrim  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera  # noqa: E402
from pxr import Gf, UsdGeom, UsdPhysics  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dual_orca_rig as rig  # noqa: E402
from embodiment import Embodiment  # noqa: E402

E = Embodiment()
NAMES = E.action_space("joint_full")
PAN, TILT = "head_camera_pan_joint", "head_camera_tilt_joint"
# look targets in the scene frame (counter top 1.25 m + about half an item height): the wing clusters
ZONES = {"customer": (0.0, 1.45, 1.70),
         "left_a": (-0.88, -0.45, 1.31), "left_b": (-0.88, 0.0, 1.31), "left_c": (-0.88, 0.35, 1.31),
         "right_a": (0.88, -0.45, 1.31), "right_b": (0.88, 0.0, 1.31), "right_c": (0.88, 0.35, 1.31)}
GROCERY = os.path.join(ROOT, "robot-resource", "grocery_props", "grocery_shop.usda")
ROBOT_USD = str(E.path.parent / E.spec["usd"])
IMG = 720

os.makedirs(args.out, exist_ok=True)
stage_utils.create_new_stage()
SimulationManager.set_physics_dt(1.0 / 100.0)
stage = omni.usd.get_context().get_stage()
# the grocery scene (floor, counter, items, lights) as one reference
stage_utils.add_reference_to_stage(usd_path=GROCERY, path="/World/shop")
stage_utils.add_reference_to_stage(usd_path=ROBOT_USD, path="/World/robot")
rx = UsdGeom.Xformable(stage.GetPrimAtPath("/World/robot"))
rx.ClearXformOpOrder()
rx.AddTranslateOp().Set(Gf.Vec3d(args.stand[0], args.stand[1], 0.0))
root, n = rig.apply_rig(stage, "/World/robot", E)
print("[scene] rig", root, n, "joints")
for q in stage.Traverse():  # phase 1: items are visual only (the counter mesh has no collision yet)
    if q.GetPath().pathString.startswith("/World/shop/items") and q.HasAPI(UsdPhysics.RigidBodyAPI):
        UsdPhysics.RigidBodyAPI(q).CreateKinematicEnabledAttr(True)
DomeLight("/World/dome").set_intensities(600.0)  # keeps the head-camera image readable

art_prim = rig.find_articulation_root(stage, "/World/robot")
omni.timeline.get_timeline_interface().play()
simulation_app.update()
art = Articulation(art_prim.GetPath().pathString)
dof = list(art.dof_names)
ALL = NAMES + [PAN, TILT]
order = [dof.index(nm) for nm in ALL]
home = dict(zip(NAMES, E.home(NAMES)))  # CAD zero = arms hanging down, hands open
target = np.array([home.get(nm, 0.0) for nm in ALL])


def send(q, teleport=False):
    full = np.zeros(len(dof))
    full[order] = q
    if teleport:
        art.set_dof_positions(full)
        art.set_dof_velocities(np.zeros_like(full))
    art.set_dof_position_targets(full)


def look_at_quat(eye, tgt):
    m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*tgt), Gf.Vec3d(0, 0, 1)).GetInverse().ExtractRotationQuat()
    return np.array([m.GetReal(), *m.GetImaginary()])


def make_cam(path, pos, tgt, fov):
    cam = RtxCamera(path, translations=np.array(pos, float), orientations=look_at_quat(pos, tgt))
    c = UsdGeom.Camera(stage.GetPrimAtPath(path))
    ap = c.GetHorizontalApertureAttr().Get()
    c.GetVerticalApertureAttr().Set(ap)
    c.GetFocalLengthAttr().Set(float(ap / (2 * np.tan(np.deg2rad(fov) / 2))))
    c.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 100.0))
    return CameraSensor(cam, resolution=(IMG, IMG), annotators=["rgb"])


def head_pose():
    prim = next(p for p in stage.Traverse() if p.GetName() == "head_camera_link" and p.GetPath().pathString.startswith("/World/robot"))
    M = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
    fwd = np.array(M.TransformDir(Gf.Vec3d(1, 0, 0)), float)
    return np.array(M.ExtractTranslation(), float), fwd / np.linalg.norm(fwd)


eye0, fwd0 = head_pose()
head_pose0 = (eye0, fwd0)  # at pan 0 / tilt 0 (the pan axis is nearly the lens position)
head_cam = make_cam("/World/head_cam", eye0, eye0 + fwd0, 49.5)  # Orbbec Astra Pro vertical FOV
cx, cy = args.stand
out_cam = (make_cam("/World/out_cam", (cx, cy - 0.3, 4.2), (cx, cy + 0.2, 1.2), 55.0) if args.top else
           make_cam("/World/out_cam", (cx, cy + 2.4, 1.9), (cx, cy + 0.2, 1.0), 60.0))  # from above / customer side

if not args.headless:
    try:
        from isaacsim.core.rendering_manager import ViewportManager

        ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=[cx + 2.2, cy + 2.2, 2.4], target=[cx, cy + 0.1, 1.1])
    except Exception as e:  # noqa: BLE001
        print("[scene] viewport camera not set:", repr(e))


def step(n=1):
    for _ in range(n):
        eye, fwd = head_pose()
        XformPrim("/World/head_cam").set_world_poses(positions=np.array([eye]),
                                                     orientations=np.array([look_at_quat(eye, eye + fwd)]))
        simulation_app.update()


def save(sensor, name):
    from PIL import Image

    d, _ = sensor.get_data("rgb")
    if d is None:
        print("[scene] no frame for", name)
        return
    Image.fromarray(d.numpy()[..., :3].astype(np.uint8)).save(os.path.join(args.out, name))


send(target, teleport=True)
step(60)
log = {}


def aim(name):
    """pan (positive left) and tilt (positive down) that put the head camera axis on the zone centre."""
    eye, _ = head_pose0
    d = np.array(ZONES[name]) - eye
    pan = float(np.arctan2(-d[0], d[1]))
    tilt = float(np.arctan2(-d[2], np.hypot(d[0], d[1])))
    return float(np.clip(pan, -1.745, 1.745)), float(np.clip(tilt, -0.2618, 1.134))


def pose_head(name):
    pan, tilt = aim(name)
    target[ALL.index(PAN)], target[ALL.index(TILT)] = pan, tilt
    send(target)
    for _ in range(600):  # head servo: 0.6 rad/s; wait until it is there (max 6 s)
        step(1)
        q = art.get_dof_positions().numpy()[0]
        if abs(q[dof.index(PAN)] - pan) < 0.02 and abs(q[dof.index(TILT)] - tilt) < 0.02:
            break
    step(20)
    q = art.get_dof_positions().numpy()[0]
    log[name] = {"pan": round(float(q[dof.index(PAN)]), 3), "tilt": round(float(q[dof.index(TILT)]), 3)}
    save(head_cam, f"head_{name}.png")
    save(out_cam, f"outside_{name}.png")


def sweep():
    for nm in ("customer", "left_a", "left_c", "right_c", "right_a", "customer"):
        pose_head(nm)
        print("[scene] head at", nm, log[nm], flush=True)


sweep()
qa = art.get_dof_positions().numpy()[0]
print("[scene] arm joints (rad):", {nm: round(float(qa[dof.index(nm)]), 2) for nm in NAMES if "yellowarm_joint" in nm})
json.dump(log, open(os.path.join(args.out, "head_log.json"), "w"), indent=1)
if not args.headless:
    while simulation_app.is_running():
        if args.loop:
            sweep()
        else:
            step(1)
simulation_app.close()
