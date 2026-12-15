"""Shopkeeper task with the dual YellowArm + ORCA hand robot (Isaac Sim 6, Isaac python).

Four items stand in a row on the counter (red cola can, slim blue soda can, chip tube lying down, teddy bear), two on
each side of the customer tray in the middle; a customer asks for one of them in words ("hand me the teddy bear"). The
hand on the item's side must pick the NAMED item top-down with the power-grasp synergy (the other arm idles), carry it
over the tray and release it there, without squeezing too hard: the expert closes
the hand less on light / soft items and an episode fails when the hand's squeeze exceeds the item's limit. Layouts,
items and the expert plan: dual_orca_shop_plan.py (numpy). Language picks the item: train one ACT per item behind a
coordinator that reads the request, and SmolVLA on the same episodes for comparison.

Copy of dual_orca_pick_sim.py (cube task) with the cube replaced by the items; same modes, data format and wire:

  --expert --record DIR     scripted expert (IK + grasp synergy), saves successful episodes as episode_XXXX.npz
  --port P                  policy evaluation over wire.py (policy_server.py), one JSON line per episode
  --agent-url URL           Gate 2 evaluation against the Jetson Rust agent over HTTP and ROS 2
  (no headless) --expert    watch it in the Isaac Sim GUI (add --loop to keep going)

Data format (left then right; N = arm joints of the embodiment: 7 on yellowarm_two_orca_v1, 5 on the U8 dual arm):
  per side [yellowarm_joint1..N, wrist, grasp]   grasp 0 = open hand ... 1 = closed power grasp (dual_orca_kin.grasp_pose)
  state  2(N+2) = measured joints (rad) + measured grasp closure;  action 2(N+2) = targets, same order
    (18-D 'arm_synergy_v1' on the 7-joint robot, 14-D on U8)
  state_full / action_full = all joints in embodiment order (48 / 44): measured joints, and the joint targets the
    synergy action expands to (dual_orca_kin.grasp_pose). npz_to_lerobot.py --space joint_full converts these (GR00T:
    its ONNX export does not take synergy channels).
  The U8 robot takes its head camera pose from the robot USD (head_camera_link); the 7-joint robot keeps the fixed one.
  camera1 = head (the only camera of the U8, as on its CAD); the 7-joint robot also has camera2 = left wrist, camera3 = right
  wrist (720x720 RGB: the 720 rows of the Astra Pro 1280x720 colour stream), 25 Hz control, 100 Hz physics.

Idle arm (--idle-pose / --idle-drift / --idle-grasp, expert only): v1 recorded the LEFT arm at exactly the same rest pose
in every frame, so 9 state dims had std 0 and MEAN_STD normalisation turned any encoder noise on them into ~1e6 inputs
(gate 1 `state_variance`, plan 2026-11-19 section 2). These flags give the idle arm a random per-episode pose offset, a slow
per-step drift and a small hand closure. They draw from their own RNG (seed, 17 / 18), so item layouts and DART noise
stay identical to a run without them, seed for seed. Policy evaluation keeps the idle arm at rest (comparable results).
On the shop task both arms start at their (mirrored) ready poses and the idle one is whichever arm does not work.
The shop task turns the per-episode variation on by default (--idle-pose 0.05 --idle-grasp 0.1) but NOT the per-step
drift: on the cube task (v2_idle, 2026-11-22) drift made the idle arm's action labels unpredictable noise, the final loss
4x higher (0.118 vs 0.031) and sim success fell (about 10/32 vs 48/50). A per-episode offset is enough to remove the
constant dims (std across episodes ~0.03 rad) while the labels stay predictable (hold the episode's pose).

Physics comes from dual_orca_rig.py (PhysX self-collision off, real effort/velocity limits, ORCA servo model).
"""
import argparse
import json
import os
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--expert", action="store_true")
parser.add_argument("--record", default="", help="expert: save successful episodes (.npz) here")
parser.add_argument("--episodes", type=int, default=0, help="expert: successful episodes to record; eval: episodes")
parser.add_argument("--tries", type=int, default=0, help="expert: stop after this many tries")
parser.add_argument("--seed", type=int, default=0, help="episode i uses seed + i")
parser.add_argument("--loop", action="store_true", help="GUI: keep running expert episodes")
parser.add_argument("--control-hz", type=float, default=25.0)
parser.add_argument("--physics-hz", type=float, default=100.0)
parser.add_argument("--img-size", type=int, default=720)  # Astra Pro colour max is 1280x720; the square image keeps its 720 rows
parser.add_argument("--grasp-dz", type=float, default=None, help="grasp-centre height offset (m; default: planner)")
parser.add_argument("--grasp-dy", type=float, default=0.0, help="grasp-centre offset along the robot front (+Y) (m)")
parser.add_argument("--dart-noise", type=float, default=0.0, help="expert: DART noise on arm targets (rad)")
parser.add_argument("--dart-tau", type=float, default=5.0)
parser.add_argument("--idle-pose", type=float, default=0.05, help="expert: per-episode uniform offset (rad) on the idle arm")
parser.add_argument("--idle-drift", type=float, default=0.0, help="expert: per-step drift std (rad) on the idle arm")
parser.add_argument("--idle-tau", type=float, default=1.0, help="expert: idle drift correlation time (s)")
parser.add_argument("--idle-grasp", type=float, default=0.1, help="expert: idle hand closure, uniform in [0, X]")
parser.add_argument("--results-json", default="")
parser.add_argument("--save-frames", default="", help="debug: save camera frames of the first try here")
parser.add_argument("--live-dir", default="", help="write live.jpg + status.json here for dual_orca_monitor.py")
parser.add_argument("--live-every", type=int, default=3, help="--live-dir: write every N control steps")
parser.add_argument("--debug", action="store_true")
parser.add_argument("--trace-dir", default="", help="eval: per episode, a trace (hand-to-item distance, grasp commands, "
                    "arm motion; every 5 steps) and the cameras every 10 steps, in <dir>/<seed>/")
parser.add_argument("--cam-probe", action="store_true", help="render head-camera candidates at the grasp pose")
parser.add_argument("--port", type=int, default=0)
parser.add_argument("--agent-url", help="Jetson base URL up to /api/vla")
parser.add_argument("--agent-profile", default="act-dual-orca")
parser.add_argument("--agent-version")
parser.add_argument("--agent-route", default="",
                    help="Gate 2 with the coordinator: item=profile pairs, e.g. cola=act-shop-cola soda=act-shop-soda ...; "
                         "each episode's request is routed (shop_coordinator.route) to that item's Jetson profile")
parser.add_argument("--arm-kp", type=float, default=2000.0,
                    help="arm drive stiffness (N*m/rad); 0 keeps the rig's near-rigid drives, under which joint 1 (330 N*m cap) "
                         "loses to the joints below it on fast carries and swings back ~0.5 rad")
parser.add_argument("--arm-kd", type=float, default=100.0, help="arm drive damping (N*m*s/rad), with --arm-kp")
parser.add_argument("--randomize", action="store_true",
                    help="domain randomization per episode: lighting (intensity, colour temperature, sun direction), "
                         "counter and tray colours, head camera pose (own RNG: layouts unchanged seed for seed)")
parser.add_argument("--plain-items", action="store_true", help="plain cylinders instead of the scanned can meshes")
parser.add_argument("--debug-no-table", action="store_true", help="debug: the counter has no collision")
parser.add_argument("--robot-usd", help="use this URDF-imported USD for the simulation")
parser.add_argument("--exec-steps", type=int, default=8)
parser.add_argument("--episode-seconds", type=float, default=24.0)
parser.add_argument("--request", default="", help='demo: customer requests "a|b|c", one per episode in turn (the named item is the target)')
parser.add_argument("--held-out-language", action="store_true", help="eval: phrase requests with held-out templates")
parser.add_argument("--debug-no-others", action="store_true", help="debug: park the non-requested items far away")
parser.add_argument("--debug-no-tray", action="store_true", help="debug: build the scene without the tray")
parser.add_argument("--debug-no-grasp", action="store_true", help="debug: run the motion with the hand never closing")
parser.add_argument("--max-step-rad", type=float, default=0.3)
parser.add_argument("--space", choices=["synergy", "joint_full"], default="synergy",
                    help="eval: policy state/action space; joint_full = every joint in embodiment order (GR00T, "
                         "npz_to_lerobot.py --space joint_full)")
parser.add_argument("--chat", action="store_true",
                    help="live shop scene as a ROS peer of the Jetson agent: type requests in its /chat page (no episodes)")
parser.add_argument("--image-every", type=int, default=1, help="--chat: publish camera frames every N idle control steps")
parser.add_argument("--moving-image-every", type=int, default=3,
                    help="--chat: while commands are queued, publish camera frames every N control steps (a 720x720 frame "
                         "takes ~125 ms on a 100 Mbps link)")
parser.add_argument("--chat-sync", action="store_true",
                    help="--chat: old behaviour, the agent stops the robot while it infers the next chunk")
parser.add_argument("--chat-hold-targets", action="store_true",
                    help="--chat: old behaviour, hold each command for the whole control step instead of ramping to it")
parser.add_argument("--sim-timing", choices=["legacy", "uniform", "real"], default="legacy",
                    help="legacy: an app update is 1/60 s but the physics step 1/physics_hz, so it runs 1 or 2 steps "
                         "unevenly and a control step lasts 66.7 ms. uniform: even 1/120 s steps, still 66.7 ms. real: even "
                         "1/physics_hz steps, a control step lasts 1/control_hz (40 ms). Keep the default for data "
                         "generation: the policy and its data use legacy")
parser.add_argument("--chat-fast-physics", action="store_true",
                    help="--chat: step PhysX without rendering except on the last substep. Faster, but NOT how the training "
                         "data was generated and not validated: never use it to judge a policy")
args, _ = parser.parse_known_args()
if args.agent_url and (args.port or args.expert or args.episodes < 1 or not args.results_json or not args.agent_version):
    parser.error("--agent-url requires --agent-version, --episodes and --results-json and selects ROS evaluation")
if args.sim_timing != "legacy" and args.chat_fast_physics:
    parser.error("--chat-fast-physics steps PhysX itself and only supports --sim-timing legacy")
PHYSICS_DT = 1.0 / 120.0 if args.sim_timing == "uniform" else 1.0 / args.physics_hz
sys.stdout.reconfigure(line_buffering=True)

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": args.headless, "width": 1280, "height": 720})

import isaacsim.core.experimental.utils.stage as stage_utils  # noqa: E402
import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.experimental.materials import OmniPbrMaterial, RigidBodyMaterial  # noqa: E402
from isaacsim.core.experimental.objects import Cube, Cylinder, DistantLight, DomeLight, GroundPlane, Sphere  # noqa: E402
from isaacsim.core.experimental.prims import Articulation, GeomPrim, RigidPrim, XformPrim  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera  # noqa: E402
from pxr import Gf, UsdGeom, UsdPhysics  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pathlib import Path  # noqa: E402

import dual_orca_kin as K  # noqa: E402
import dual_orca_rig as rig  # noqa: E402
from embodiment import Embodiment  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))  # app.config: paths from .env
from app.config import SHOP_ASSETS, dual_import_usd  # noqa: E402

E = Embodiment()
KIN = K.Kin()
NAMES = E.action_space("joint_full")  # 48, embodiment order
SIDES = K.SIDES
# The U8 (built from its CAD) has ONE camera, the Orbbec Astra on the head: the policy sees only that. The wrist cameras
# camera2/3 came from the 7-joint template sim, which the CAD robot does not have (user 2026-11-28).
CAM_NAMES = ("camera1",) if K.N_ARM == 5 else ("camera1", "camera2", "camera3")
SYN_NAMES = [f"{s}_{j}" for s in SIDES for j in K.ARM + ["wrist", "grasp"]]  # 2 * BLK
NCH = K.N_CHAIN  # arm joints + wrist per side
BLK = NCH + 1  # per side in the synergy action: arm joints, wrist, grasp
HEAD_VFOV_DEG = 49.5  # Orbbec Astra Pro vertical field of view: the square policy image is the centre of its frame
# scene geometry + expert planning: dual_orca_pick_plan (robot, IK) and dual_orca_shop_plan (items, layouts, plans)
import dual_orca_pick_plan as P  # noqa: E402
import dual_orca_shop_plan as S  # noqa: E402

TABLE_TOP, TABLE_X, TABLE_Y = P.TABLE_TOP, P.TABLE_X, P.TABLE_Y
FRICTION = 1.0
ITEM_ROOT = "/World/items"
FINGERS = {sd: [f"{sd}_{j}" for j in K.HAND if j != "wrist"] for sd in SIDES}  # 16 per hand: the squeeze is measured on the working hand
HAND_TMAX = float(E.overrides.get("hand_max_torque_nm", rig.HAND_FMAX))


def item_center_offset(key):
    """Rigid-body origin of an item relative to its base point on the counter."""
    it = S.ITEMS[key]
    if it["shape"] == "can":
        return np.array([0.0, 0.0, it["height"] / 2])
    if it["shape"] == "tube":
        return np.array([0.0, 0.0, it["radius"]])
    return np.zeros(3)  # teddy: Xform at the base, spheres are children


def visual_mesh(it):
    """The item's scanned mesh (fetch_shop_assets.py) or None (plain shape; also with --plain-items)."""
    if args.plain_items or not it.get("visual"):
        return None
    p = SHOP_ASSETS / "ycb" / f"{it['visual']}.usd"
    if not p.is_file():
        print(f"[shop] no {p}: run scripts/fetch_shop_assets.py; drawing a plain cylinder", flush=True)
        return None
    return p


def add_visual_mesh(stage, path, usd, radius, height):
    """Reference a YCB can (axis +Y, centred) under `path`, turned upright and scaled onto the collision cylinder."""
    x = UsdGeom.Xform.Define(stage, path)
    x.GetPrim().GetReferences().AddReference(usd.as_posix())
    rng_ = UsdGeom.BBoxCache(0, ["default", "render"]).ComputeUntransformedBound(x.GetPrim()).ComputeAlignedRange()
    size = rng_.GetSize()
    x.AddRotateXOp().Set(90.0)  # mesh +Y -> world +Z
    x.AddScaleOp().Set(Gf.Vec3f(2 * radius / size[0], height / size[1], 2 * radius / size[2]))
HOME = dict(zip(NAMES, E.home(NAMES)))


def look_at_quat(eye, target, up=(0.0, 0.0, 1.0)):
    q = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(*up)).GetInverse().ExtractRotationQuat()
    return np.array([q.GetReal(), *q.GetImaginary()])


def look_at_R(eye, target, up):
    """USD camera rotation (columns: right, up, backward; the camera looks along -Z)."""
    f = np.asarray(target, float) - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    return np.stack([r, np.cross(r, f), -f], 1)


def mat_to_quat(R):
    q = Gf.Matrix3d(*R.T.flatten().tolist()).ExtractRotation().GetQuat()  # Gf is row-vector: pass R^T
    return np.array([q.GetReal(), *q.GetImaginary()])


def usd_file():
    p = Path(args.robot_usd).resolve() if args.robot_usd else dual_import_usd()
    if p is None or not p.is_file():
        sys.exit("no robot USD: run run_dual_probe.bat --import first")
    return p.as_posix()


def make_camera(path, pos, quat, fov_deg):
    cam = RtxCamera(path, translations=np.array(pos, float), orientations=np.array(quat, float))
    c = UsdGeom.Camera(omni.usd.get_context().get_stage().GetPrimAtPath(path))
    ap = c.GetHorizontalApertureAttr().Get()
    c.GetVerticalApertureAttr().Set(ap)
    c.GetFocalLengthAttr().Set(float(ap / (2 * np.tan(np.deg2rad(fov_deg) / 2))))
    c.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 100.0))
    return CameraSensor(cam, resolution=(args.img_size, args.img_size), annotators=["rgb"])


def robot_head_camera(stage):
    """(lens position, viewing direction) in world of the robot's head_camera_link (x forward), or None when the robot USD
    has none (the 7-joint robot: the scene places its own head camera)."""
    prim = next((p for p in stage.Traverse() if p.GetPath().pathString.startswith("/World/robot")
                 and p.GetName() == "head_camera_link"), None)
    if prim is None:
        return None
    M = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
    pos = np.array(M.ExtractTranslation(), float)
    fwd = np.array(M.TransformDir(Gf.Vec3d(1, 0, 0)), float)
    return pos, fwd / np.linalg.norm(fwd)


class Scene:
    def __init__(self):
        stage_utils.create_new_stage()
        SimulationManager.set_physics_dt(PHYSICS_DT)
        self.stage = stage = omni.usd.get_context().get_stage()
        self.dome, self.sun = DomeLight("/World/dome"), DistantLight("/World/sun")
        self.dome.set_intensities(1100.0)
        self.sun.set_intensities(1500.0)
        GroundPlane("/World/ground", sizes=20.0, positions=[0.0, 0.0, P.FLOOR_Z])
        stage_utils.add_reference_to_stage(usd_path=usd_file(), path="/World/robot")
        self.root, _ = rig.apply_rig(stage, "/World/robot", E)
        # table
        tw, td = TABLE_X[1] - TABLE_X[0], abs(TABLE_Y[1] - TABLE_Y[0])
        th = TABLE_TOP - P.FLOOR_Z
        c = Cube("/World/table", sizes=1.0, translations=np.array([0.0, (TABLE_Y[0] + TABLE_Y[1]) / 2, P.FLOOR_Z + th / 2]),
                 scales=np.array([tw, td, th]))
        GeomPrim("/World/table", apply_collision_apis=not args.debug_no_table)
        self.table_mat = m = OmniPbrMaterial("/World/Materials/table")
        m.set_input_values("diffuse_color_constant", list(TABLE_RGB))
        c.apply_visual_materials(m)
        if P.FLOOR_Z < 0:  # the 7-joint robot's stand sits on a block (floor .. z = 0); the U8 stand stands on the floor
            ped = Cube("/World/pedestal", sizes=1.0, translations=np.array([0.0, 0.0, P.FLOOR_Z / 2]),
                       scales=np.array([*P.PEDESTAL, -P.FLOOR_Z]))
            GeomPrim("/World/pedestal", apply_collision_apis=not args.debug_no_table)
            mp = OmniPbrMaterial("/World/Materials/pedestal")
            mp.set_input_values("diffuse_color_constant", [0.3, 0.3, 0.33])
            ped.apply_visual_materials(mp)
        # items (all four in every episode; parked in their slots by setup_episode) + the customer tray
        pm = RigidBodyMaterial("/World/PhysicsMaterials/items")
        pm.set_friction_coefficients(static_frictions=[FRICTION], dynamic_frictions=[FRICTION])
        pm.set_combine_modes(frictions="max")
        UsdGeom.Xform.Define(stage, ITEM_ROOT)
        for i, (key, it) in enumerate(S.ITEMS.items()):
            path = f"{ITEM_ROOT}/{key}"
            park = np.array([S.SLOT_X[i], S.SLOT_Y, TABLE_TOP]) + item_center_offset(key)
            mat = OmniPbrMaterial(f"/World/Materials/{key}")
            mat.set_input_values("diffuse_color_constant", list(it["color"]))
            if it["shape"] in ("can", "tube"):  # rigid-body Xform: collision cylinder + what the cameras see
                UsdGeom.Xform.Define(stage, path).AddTranslateOp().Set(Gf.Vec3d(*park.tolist()))
                r, length = it["radius"], it["height"] if it["shape"] == "can" else it["length"]
                body = Cylinder(f"{path}/body", radii=r, heights=length, axes="Z" if it["shape"] == "can" else "X",
                                translations=np.zeros(3))
                body.apply_visual_materials(mat)
                geoms = [GeomPrim(f"{path}/body", apply_collision_apis=True)]
                vis = visual_mesh(it)
                if vis is not None:  # scanned can drawn over the (now invisible, still colliding) cylinder
                    add_visual_mesh(stage, f"{path}/visual", vis, r, length)
                    UsdGeom.Imageable(stage.GetPrimAtPath(f"{path}/body")).MakeInvisible()
                if it["shape"] == "tube" or it.get("caps"):  # lid and base caps, visual only
                    cap = OmniPbrMaterial(f"/World/Materials/{key}_cap")
                    cap.set_input_values("diffuse_color_constant", [0.85, 0.85, 0.82])
                    ax = "X" if it["shape"] == "tube" else "Z"
                    for name, sgn in (("lid", 1.0), ("base", -1.0)):
                        off = np.zeros(3)
                        off["XYZ".index(ax)] = sgn * (length / 2 - 0.003)
                        c = Cylinder(f"{path}/{name}", radii=r * 1.06, heights=0.008, axes=ax, translations=off)
                        c.apply_visual_materials(cap)
            else:  # teddy: body, head, ears, snout and two legs as one rigid body
                UsdGeom.Xform.Define(stage, path).AddTranslateOp().Set(Gf.Vec3d(*park.tolist()))
                br, hr = it["body_r"], it["head_r"]
                parts = {"body": (br, (0.0, 0.0, br)), "head": (hr, (0.0, 0.0, 2 * br + 0.8 * hr)),
                         "ear_l": (0.4 * hr, (-0.75 * hr, 0.0, 2 * br + 1.6 * hr)),
                         "ear_r": (0.4 * hr, (0.75 * hr, 0.0, 2 * br + 1.6 * hr)),
                         "snout": (0.35 * hr, (0.0, -0.85 * hr, 2 * br + 0.6 * hr)),
                         # legs in front, bottoms level with the body's: a sitting teddy rests on three points (a lone
                         # sphere with the head on top rolled over and off the counter in the first test)
                         "leg_l": (0.45 * br, (-0.55 * br, -0.75 * br, 0.45 * br)),
                         "leg_r": (0.45 * br, (0.55 * br, -0.75 * br, 0.45 * br))}
                geoms = []
                for name, (r, off) in parts.items():
                    sp = Sphere(f"{path}/{name}", radii=r, translations=np.array(off))
                    sp.apply_visual_materials(mat)
                    if name in ("ears_l", "ear_l", "ear_r", "snout"):  # visual only: the snout sat where the thumb closes
                        continue
                    geoms.append(GeomPrim(f"{path}/{name}", apply_collision_apis=True))
            RigidPrim(path)
            UsdPhysics.MassAPI.Apply(stage.GetPrimAtPath(path)).CreateMassAttr(float(it["mass"]))
            if "friction" in it:  # plush grips better than painted aluminium
                ipm = RigidBodyMaterial(f"/World/PhysicsMaterials/{key}")
                ipm.set_friction_coefficients(static_frictions=[it["friction"]], dynamic_frictions=[it["friction"]])
                ipm.set_combine_modes(frictions="max")
            for g in geoms:
                g.apply_physics_materials(ipm if "friction" in it else pm)
        tx, ty, tr = S.TRAY_SIZE
        self.tray_mat = tray_mat = OmniPbrMaterial("/World/Materials/tray")
        tray_mat.set_input_values("diffuse_color_constant", [0.62, 0.62, 0.6])  # neutral: the soda can is blue
        wall = 0.006
        tray_parts = {"floor": ((tx, ty, 0.004), (0.0, 0.0, 0.002)),
                      "rim_n": ((tx, wall, tr), (0.0, ty / 2, tr / 2)), "rim_s": ((tx, wall, tr), (0.0, -ty / 2, tr / 2)),
                      "rim_e": ((wall, ty, tr), (tx / 2, 0.0, tr / 2)), "rim_w": ((wall, ty, tr), (-tx / 2, 0.0, tr / 2))}
        for name, (size, off) in ({} if args.debug_no_tray else tray_parts).items():
            c = Cube(f"/World/tray/{name}", sizes=1.0, translations=S.TRAY + np.array(off), scales=np.array(size))
            GeomPrim(f"/World/tray/{name}", apply_collision_apis=True)
            c.apply_visual_materials(tray_mat)
        # cameras: head (fixed), one on each ORCA tower looking along the fingers
        mount = robot_head_camera(stage)
        if mount is None:
            head = np.array([0.0, 0.20, 1.45])  # head above and slightly in front of the shoulders (chosen with --cam-probe;
            # during the grasp the hand itself hides the item from any overhead view: camera3 sees it)
            self.head_pose = (head, np.array([0.0, 0.42, TABLE_TOP]))
            fov = 66.0
        else:  # the robot's own camera (U8: Astra on the stand): its lens, looking along head_camera_link +x
            head, fwd = mount
            # the counter is raised by COUNTER_RISE for the side grasp: raise the camera with it so it keeps the view
            # it was mounted for (at the raised counter the outer slots fell outside the square image, 2026-11-28)
            head = head + np.array([0.0, float(os.environ.get("STUDIO_HEAD_CAM_DY", "0")),
                                    float(os.environ.get("STUDIO_HEAD_CAM_DZ", str(S.COUNTER_RISE)))])
            self.head_pose = (head, head + 0.5 * fwd)
            fov = HEAD_VFOV_DEG
        self.cams = {"camera1": make_camera("/World/head_cam", head, look_at_quat(head, self.head_pose[1]), fov)}
        if args.save_frames or args.live_dir or args.trace_dir:  # outside view for humans, from the customer's side (not recorded)
            eye = np.array([0.0, 1.25, TABLE_TOP + 0.42])
            self.cams["dbg"] = make_camera("/World/dbg_cam", eye, look_at_quat(eye, (0.0, 0.40, TABLE_TOP + 0.10)), 50.0)
        W0 = KIN.fk({})
        for s, cn in (("left", "camera2"), ("right", "camera3")):
            if cn not in CAM_NAMES:  # U8: no wrist cameras on the real robot
                continue
            tower = next(p for p in stage.Traverse()
                         if p.GetPath().pathString.startswith("/World/robot") and p.GetName() == f"{s}_tower")
            c0, R0 = KIN.palm(s, {}, W0)
            fdir, pn = R0[:, 0], R0[:, 1]
            pinky = R0[:, 2] * (-1.0 if s == "right" else 1.0)  # grasp-frame z points to the thumb side on the right
            eye = c0 - 0.12 * fdir + 0.10 * pinky - 0.03 * pn  # beside the pinky, behind the knuckles
            Mw = np.eye(4)
            Mw[:3, :3], Mw[:3, 3] = look_at_R(eye, c0 + 0.03 * fdir + 0.02 * pn, -pn), eye
            Ml = np.linalg.inv(W0[f"{s}_tower"]) @ Mw
            self.cams[cn] = make_camera(f"{tower.GetPath()}/cam_wrist", Ml[:3, 3], mat_to_quat(Ml[:3, :3]), 80.0)


class Robot:
    def __init__(self, scene):
        self.scene = scene
        self.art = Articulation(scene.root)
        self.items = {k: RigidPrim(f"{ITEM_ROOT}/{k}") for k in S.ITEMS}
        self.hand_idx = [NAMES.index(n) for n in FINGERS["right"]]  # set per episode by start_watch
        self.watch = None  # (item key, start z): track lift and squeeze of the requested item every control step
        self.peak_squeeze = 0.0
        self.lift_max = 0.0
        self.tl = omni.timeline.get_timeline_interface()
        if args.sim_timing == "real":  # before play(): changing it later invalidates the physics tensors
            from isaacsim.core.rendering_manager import RenderingManager

            RenderingManager.set_dt(PHYSICS_DT)
        self.tl.play()
        simulation_app.update()
        dof = list(self.art.dof_names)
        self.order = [dof.index(n) for n in NAMES]
        self.ndof = len(dof)
        self.decimation = max(1, round(args.physics_hz / args.control_hz))
        self.render_last_only = False  # chat() turns this on to keep the GUI scene near control_hz
        self.ramp = False  # chat(): move the drive targets to a new command over the substeps, not in one step
        self.split = [0.0, 0.0]  # render_last_only: seconds in physics-only substeps / in the rendering app update
        self.idx = {n: i for i, n in enumerate(NAMES)}
        self.target = np.array([HOME[n] for n in NAMES])
        if args.arm_kp > 0:  # servo-like arm PD (see --arm-kp), same torque caps
            import warp as wp

            kp, kd = self.art.get_dof_gains()
            kpn, kdn = kp.numpy(), kd.numpy()
            for i, n in enumerate(dof):
                if rig.is_arm(n):
                    kpn[0, i], kdn[0, i] = args.arm_kp, args.arm_kd
            self.art.set_dof_gains(wp.array(kpn, dtype=wp.float32, device=kp.device),
                                   wp.array(kdn, dtype=wp.float32, device=kd.device))

    def q_full(self):
        return self.art.get_dof_positions().numpy()[0][self.order].astype(np.float64)

    def _send(self, q48, teleport=False):
        full = np.zeros(self.ndof)
        full[self.order] = q48
        if teleport:
            self.art.set_dof_positions(full)
            self.art.set_dof_velocities(np.zeros_like(full))
        self.art.set_dof_position_targets(full)

    @staticmethod
    def synergy_to_full(a18, base48):
        q = base48.copy()
        for k, s in enumerate(SIDES):
            a = a18[BLK * k: BLK * k + BLK]
            for j, n in enumerate(KIN.chain(s)):
                q[NAMES.index(n)] = a[j]
            for n, v in K.grasp_pose(a[NCH], s).items():
                q[NAMES.index(n)] = v
        lo, hi = E.lower_upper(NAMES)
        return np.clip(q, lo, hi)

    def read_state(self):
        q = self.q_full()
        out = []
        for s in SIDES:
            arm = [q[self.idx[n]] for n in KIN.chain(s)]
            out += arm + [K.grasp_closure({n: q[i] for n, i in self.idx.items()}, s)]
        return np.array(out, np.float32), q.astype(np.float32)

    def apply(self, a18):
        self.apply_full(self.synergy_to_full(np.asarray(a18, float), self.target))

    def apply_full(self, targets):
        before, self.target = self.target, np.asarray(targets, float)
        if not self.ramp:
            self._send(self.target)
        # one app update per physics substep. Not SimulationManager.step for the substeps: it calls PhysX simulate()
        # without fetching the results or advancing the time, and items drifted and got flung (2026-11-22, seed 12)
        if self.render_last_only:  # --chat: physics-only substeps, render (GUI + cameras) on the last one only
            phys, dt = _physx_sim(), 1.0 / args.physics_hz
            t = time.perf_counter()
            for k in range(self.decimation - 1):
                self._ramp(before, k)
                phys.simulate(dt, SimulationManager.get_simulation_time())
                phys.fetch_results()
            t1 = time.perf_counter()
            self._ramp(before, self.decimation - 1)
            simulation_app.update()
            self.split[0] += t1 - t
            self.split[1] += time.perf_counter() - t1
        else:
            for k in range(self.decimation):
                self._ramp(before, k)
                simulation_app.update()
        if self.watch is not None:
            key, z0 = self.watch
            lift = float(self.item_pose(key)[0][2] - z0)
            self.lift_max = max(self.lift_max, lift)
            if lift > 0.02:  # only while the item is off the counter: the squeeze that actually holds it
                self.peak_squeeze = max(self.peak_squeeze, self.squeeze_nm())

    def _ramp(self, before, substep):
        if self.ramp:
            self._send(before + (self.target - before) * (substep + 1) / self.decimation)

    def squeeze_nm(self):
        """Summed squeeze torque of the right hand's 16 finger joints (N*m): each position drive pushes with
        kp * (target - position), capped at the servo torque. Near zero when the fingers move freely; large when they
        are blocked by an object they are told to close through."""
        err = np.abs(self.target[self.hand_idx] - self.q_full()[self.hand_idx])
        return float(np.minimum(rig.HAND_KP * err, HAND_TMAX).sum())

    def start_watch(self, key, side="right"):
        self.hand_idx = [NAMES.index(n) for n in FINGERS[side]]
        self.watch = (key, float(self.item_pose(key)[0][2]))
        self.peak_squeeze = 0.0
        self.lift_max = 0.0

    def teleport(self, a18):
        self.target = self.synergy_to_full(np.asarray(a18, float), np.array([HOME[n] for n in NAMES]))
        self._send(self.target, teleport=True)

    def item_pose(self, key):
        p, q = self.items[key].get_world_poses()
        return p.numpy()[0].astype(np.float64), q.numpy()[0].astype(np.float64)

    def place_items(self, items):
        for key, it in items.items():
            q = np.array([np.cos(it["yaw"] / 2), 0, 0, np.sin(it["yaw"] / 2)])
            self.items[key].set_world_poses(positions=np.array([it["pos"] + item_center_offset(key)]),
                                            orientations=np.array([q]))
            self.items[key].set_velocities(np.zeros((1, 3)), np.zeros((1, 3)))

    def grab(self):
        out = []
        for n in CAM_NAMES:
            d, _ = self.scene.cams[n].get_data("rgb")
            img = np.zeros((args.img_size, args.img_size, 3), np.uint8) if d is None else d.numpy()[..., :3]
            out.append(np.ascontiguousarray(img.astype(np.uint8)))
        return out


# ------------------------------------------------ planning ------------------------------------------------
def ready_pose(side="right"):
    return S.ready_pose(side)


# ------------------------------------------------ episodes ------------------------------------------------
_REQ = {"n": 0}  # --request: which of the "|"-separated requests the next episode uses


def new_episode(rng):
    if args.request:
        _REQ["n"] += 1
    for _ in range(50):
        items, target, text = S.sample_layout(rng)
        if args.request:  # demo: the typed request decides the item (the same coordinator the router server uses)
            from shop_coordinator import route

            reqs = args.request.split("|")
            text = reqs[(_REQ["n"] - 1) % len(reqs)].strip()  # the first episode takes the first request
            target = route(text)
            if target is None:
                sys.exit(f"--request {text!r} names no item (or several): see shop_coordinator.py")
        if args.held_out_language:  # same layout and item, phrasing never seen in training
            names = S.ITEMS[target]["names"]
            text = S.HELD_OUT_TEMPLATES[int(rng.integers(len(S.HELD_OUT_TEMPLATES)))].format(
                x=names[int(rng.integers(len(names)))])
        plan, why = S.plan_episode(items[target]["pos"], target, args.control_hz)
        if plan is not None:
            K.set_side_hand(plan.get("grasp_mode") == "side", top=plan.get("grasp_mode") == "top",
                            can=target in S.CAN_KEYS)  # per-episode human hand (dual_orca_kin)
            return {"items": items, "target": target, "plan": plan, "task": text}
        if args.debug:
            print("[plan] rejected", target, np.round(items[target]["pos"], 3), why)
    return None


IDLE = any(v > 0 for v in (args.idle_pose, args.idle_drift, args.idle_grasp))


def idle_arm(seed, side):
    """The arm that does not work in an expert episode: its ready pose + a per-episode offset, NCH joint targets + hand
    closure. Own RNG: layouts / DART unchanged."""
    rng = np.random.default_rng([seed, 17])
    names = KIN.chain(side)
    lo, hi = E.lower_upper(names)
    q = np.clip(ready_pose(side) + rng.uniform(-args.idle_pose, args.idle_pose, len(names)), lo + 0.01, hi - 0.01)
    return np.r_[q, rng.uniform(0.0, args.idle_grasp)]


def side_slice(side):
    return slice(0, BLK) if side == "left" else slice(BLK, 2 * BLK)


def start_action(idle=None, idle_side=None):
    """Both arms at their ready poses, hands open (the first frame does not tell which arm will work); `idle` replaces
    the idle arm's half."""
    a = np.r_[ready_pose("left"), 0.0, ready_pose("right"), 0.0]
    if idle is not None:
        a[side_slice(idle_side)] = idle
    return a


TABLE_RGB = (0.55, 0.45, 0.33)


def randomize_scene(scene, seed):
    """--randomize: one draw per episode from its own RNG (seed, 23), so the layout, request and DART noise match a
    run without it, seed for seed. Ranges stay within what a shop counter could look like."""
    rng = np.random.default_rng([int(seed), 23])
    r = {"dome": float(rng.uniform(600, 1700)), "sun": float(rng.uniform(700, 2400)),
         "kelvin": float(rng.uniform(3200, 7500)), "sun_yaw_deg": float(rng.uniform(0, 360)),
         "sun_tilt_deg": float(rng.uniform(15, 65)),
         "table_rgb": np.clip(np.array(TABLE_RGB) * rng.uniform(0.65, 1.25, 3), 0, 1).round(3).tolist(),
         "tray_grey": float(rng.uniform(0.4, 0.85)),
         "head_dpos": rng.uniform(-0.02, 0.02, 3).round(4).tolist(), "head_dlook": rng.uniform(-0.03, 0.03, 3).round(4).tolist()}
    scene.dome.set_intensities(r["dome"])
    scene.sun.set_intensities(r["sun"])
    for light in (scene.dome, scene.sun):
        light.set_enabled_color_temperatures(True)
        light.set_color_temperatures(r["kelvin"])
    yaw, tilt = np.deg2rad(r["sun_yaw_deg"]), np.deg2rad(r["sun_tilt_deg"])
    qz = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    qx = np.array([np.cos(tilt / 2), np.sin(tilt / 2), 0, 0])
    w1, v1, w2, v2 = qz[0], qz[1:], qx[0], qx[1:]
    q = np.r_[w1 * w2 - v1 @ v2, w1 * v2 + w2 * v1 + np.cross(v1, v2)]  # yaw, then tilt away from straight down
    XformPrim("/World/sun").set_world_poses(orientations=np.array([q]))
    scene.table_mat.set_input_values("diffuse_color_constant", r["table_rgb"])
    scene.tray_mat.set_input_values("diffuse_color_constant", [r["tray_grey"]] * 3)
    eye, look = scene.head_pose
    eye2 = eye + np.array(r["head_dpos"])
    XformPrim("/World/head_cam").set_world_poses(positions=np.array([eye2]),
                                                 orientations=np.array([look_at_quat(eye2, look + np.array(r["head_dlook"]))]))
    return r


def setup_episode(robot, ep):
    if args.randomize:
        ep["randomization"] = randomize_scene(robot.scene, ep.get("seed", 0))
    robot.watch = None
    side = ep["plan"]["side"]
    idle_side = "left" if side == "right" else "right"
    a = start_action(ep.get("idle"), idle_side)
    robot.teleport(a)
    robot.place_items(ep["items"])
    for _ in range(8):
        robot.apply(a)
    robot.place_items(ep["items"])  # again: the hand may have nudged one while settling
    if args.debug_no_others:  # isolate a failure: only the requested item stays in the row
        parked = {k: {"pos": np.array([-0.45 + 0.1 * i, 0.72, TABLE_TOP]), "yaw": 0.0}
                  for i, k in enumerate(k for k in S.ITEMS if k != ep["target"])}
        robot.place_items(parked)
    for _ in range(4):
        robot.apply(a)
    ep["start"] = {k: robot.item_pose(k)[0] for k in S.ITEMS}
    if args.debug:
        print("[dbg] start poses:", {k: np.round(v, 3).tolist() for k, v in ep["start"].items()},
              "sampled:", {k: np.round(it["pos"], 3).tolist() for k, it in ep["items"].items()}, flush=True)
    robot.start_watch(ep["target"], side)
    st, _ = robot.read_state()
    ii = side_slice(idle_side)
    err = float(np.abs(st[ii][:K.N_ARM] - a[ii][:K.N_ARM]).max())  # idle arm joints (not the soft wrist): contact = scene bug
    if err > 0.03:
        print(f"[sim] WARNING: idle {idle_side} arm {err:.3f} rad off its pose after reset")


def in_tray(pos):
    tx, ty, tr = S.TRAY_SIZE
    return (abs(pos[0] - S.TRAY[0]) < tx / 2 - 0.004 and abs(pos[1] - S.TRAY[1]) < ty / 2 - 0.004
            and pos[2] < S.TRAY[2] + 0.13)


def check_success(robot, ep, _z0=None):
    """Delivered the NAMED item into the tray, gently, without knocking the others over or delivering a wrong one."""
    target = ep["target"]
    poses = {k: robot.item_pose(k)[0] for k in S.ITEMS}
    delivered = bool(in_tray(poses[target]))  # plain bool: a numpy bool turned `wins` into int64 and broke the JSON status
    others = [k for k in S.ITEMS if k != target]
    moved = max(float(np.linalg.norm(poses[k][:2] - ep["start"][k][:2])) for k in others)
    wrong = [k for k in others if in_tray(poses[k])]
    limit = float(S.ITEMS[target]["max_squeeze_nm"])
    gentle = bool(robot.peak_squeeze <= limit)
    qt = robot.item_pose(target)[1]  # wxyz; items start yaw-only, so this is the tilt from the start pose
    tilt = float(np.degrees(np.arccos(np.clip(1.0 - 2.0 * (qt[1] ** 2 + qt[2] ** 2), -1.0, 1.0))))
    upright = bool(target not in S.CAN_KEYS or tilt < 20.0)  # a can on its side: fizzy drinks foam
    ok = bool(delivered and not wrong and moved < 0.04 and gentle and upright)
    # every failed condition, in words (empty on success): logs, results JSON and the web monitor show why
    reasons = [r for r, bad in (
        ("not delivered: item not in the tray", not delivered),
        (f"wrong item in the tray: {', '.join(wrong)}", bool(wrong)),
        (f"another item moved {moved * 100:.1f} cm (limit 4 cm)", moved >= 0.04),
        (f"squeezed too hard: {robot.peak_squeeze:.2f} Nm (limit {limit} Nm)", not gentle),
        (f"can tipped over: tilt {tilt:.0f} deg (limit 20 deg)", not upright)) if bad]
    return ok, {"item": target, "fail_reason": "; ".join(reasons), "delivered": bool(delivered), "wrong_in_tray": wrong, "others_moved_m": round(moved, 4),
                "squeeze_peak_nm": round(robot.peak_squeeze, 3), "squeeze_limit_nm": limit, "gentle": bool(gentle),
                "tilt_deg": round(tilt, 1), "upright": upright,
                "lift_max_m": round(robot.lift_max, 4),
                "item_to_tray_m": round(float(np.linalg.norm(poses[target][:2] - S.TRAY[:2])), 4)}


class Live:
    """--live-dir: the latest view (outside camera + the 3 policy cameras) and a status line for the web monitor.
    Files are written to a temp name and renamed, so the monitor never reads a half-written file."""

    def __init__(self, robot):
        self.dir = args.live_dir
        self.robot = robot
        self.status = {"mode": "expert" if args.expert else "eval", "pid": os.getpid(), "seed": None, "try": 0,
                       "wins": 0, "phase": "start", "step": 0, "recent": []}
        self.n = 0
        if self.dir:
            os.makedirs(self.dir, exist_ok=True)

    def _replace(self, tmp, dst):
        for _ in range(5):
            try:
                os.replace(tmp, dst)
                return
            except PermissionError:  # the monitor is reading it right now
                time.sleep(0.02)

    def frame(self, imgs=None, force=False, **st):
        if not self.dir:
            return
        self.status.update(st)
        self.n += 1
        if not force and self.n % max(1, args.live_every):
            return
        from PIL import Image

        imgs = imgs if imgs is not None else self.robot.grab()
        row = list(imgs)
        if "dbg" in self.robot.scene.cams:
            d, _ = self.robot.scene.cams["dbg"].get_data("rgb")
            if d is not None:
                row = [d.numpy()[..., :3].astype(np.uint8)] + row
        tmp = os.path.join(self.dir, "live.tmp.jpg")
        Image.fromarray(np.concatenate(row, 1)).save(tmp, quality=80)
        self._replace(tmp, os.path.join(self.dir, "live.jpg"))
        self.write_status()

    def write_status(self):
        if not self.dir:
            return
        self.status["time"] = time.time()
        tmp = os.path.join(self.dir, "status.tmp.json")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.status, f)
        self._replace(tmp, os.path.join(self.dir, "status.json"))

    def result(self, rec):
        self.status["recent"] = (self.status["recent"] + [rec])[-12:]
        self.write_status()


LIVE = None


def _rot_from_to(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3)
    V = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + V + V @ V * (1.0 / (1.0 + c))


def _rot_frac(R, t):
    """R^t (axis-angle scaled)."""
    ang = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if ang < 1e-9:
        return np.eye(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(ang))
    W = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    a = ang * t
    return np.eye(3) + np.sin(a) * W + (1 - np.cos(a)) * W @ W


def _ik_can(side, q0, c_goal, c_rel, a_rel, up=(0.0, 0.0, 1.0), iters=60, w_ax=0.5, damping=0.03):
    """IK for a held can: its centre (c_rel in the hand frame) at c_goal and its axis (a_rel) vertical; the turn about
    the vertical is left free (5 constraints on the 6-joint chain). Returns (q, pos_err_m, axis_err_rad)."""
    names = KIN.chain(side)
    lo = np.array([KIN.limits[n][0] for n in names]) + 0.02
    hi = np.array([KIN.limits[n][1] for n in names]) - 0.02
    z = np.asarray(up, float)

    def err(qv):
        p, R = KIN.palm(side, dict(zip(names, qv)))
        return np.r_[c_goal - (p + R @ c_rel), w_ax * (z - R @ a_rel)]

    q = np.clip(np.asarray(q0, float), lo, hi)
    e = err(q)
    for _ in range(iters):
        if np.linalg.norm(e[:3]) < 1e-3 and np.linalg.norm(e[3:]) / w_ax < 0.01:
            break
        J = np.zeros((6, len(q)))
        for k_ in range(len(q)):
            dq = q.copy()
            dq[k_] += 1e-5
            J[:, k_] = (e - err(dq)) / 1e-5
        st = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), e)
        n_ = np.linalg.norm(st)
        if n_ > 0.2:
            st *= 0.2 / n_
        q = np.clip(q + st, lo, hi)
        e = err(q)
    return q, float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]) / w_ax)


def upright_place(robot, side, key, q_cmd, n_rot=None, depth=0.03):
    """Set a held can down upright: the closing fingers leave the can tipped ~30-40 deg in the hand (sim 2026-11-28),
    so set down as planned only its rim touched and it fell over. Measure the can in the hand now (over the tray),
    turn it upright about its centre, then lower it straight down (the caller stops on contact). Full-pose IK could
    turn it but not lower it (5 arm joints + wrist): only the can axis is held vertical, its heading is free.
    Returns (turn joints, lower joints) or None."""
    n_rot = n_rot or max(15, int(50 / S.SPEED_SCALE))
    names = KIN.chain(side)
    qm = robot.q_full()[[NAMES.index(n) for n in names]].astype(float)
    pm, Rm = KIN.palm(side, dict(zip(names, qm)))
    c, qq = robot.item_pose(key)
    w_, x_, y_, z_ = qq
    a = np.array([2 * (x_ * z_ + w_ * y_), 2 * (y_ * z_ - w_ * x_), 1 - 2 * (x_ * x_ + y_ * y_)])
    c_rel, a_rel = Rm.T @ (c - pm), Rm.T @ a  # the held can in the hand frame
    q = np.asarray(q_cmd, float)
    _, R0 = KIN.palm(side, dict(zip(names, q)))
    tilt0 = float(np.arccos(np.clip(a[2], -1, 1)))
    turn = []
    for i in range(1, n_rot + 1):  # the axis goes vertical step by step, the centre stays
        t = i / n_rot
        a_t = _rot_frac(_rot_from_to(R0 @ a_rel, np.array([0.0, 0.0, 1.0])), t) @ (R0 @ a_rel)
        qi, pe, ae = _ik_can(side, q, c, c_rel, a_rel, up=a_t)
        if pe > 5e-3 or np.max(np.abs(qi - q)) > 0.25:
            print(f"[upright] turn IK stops at {i}/{n_rot} (pos {pe * 1000:.1f} mm)", flush=True)
            break
        turn.append(qi)
        q = qi
    _, Rq = KIN.palm(side, dict(zip(names, q)))
    left = float(np.degrees(np.arccos(np.clip((Rq @ a_rel)[2], -1, 1))))
    print(f"[upright] can tipped {np.degrees(tilt0):.0f} deg in the hand; after the turn {left:.0f} deg", flush=True)
    if left > 15:
        return None
    h = S.ITEMS[key]["height"]
    drop = (c[2] - h / 2) - (S.TRAY[2] + 0.004) + depth  # to `depth` below the floor; the caller stops on contact
    low = []
    n_low = max(10, int(drop / (0.003 * S.SPEED_SCALE)))  # 3 mm per control step at speed 1
    for i in range(1, n_low + 1):
        qi, pe, ae = _ik_can(side, q, c - np.array([0, 0, drop * i / n_low]), c_rel, a_rel)
        if pe > 5e-3 or ae > 0.15:
            print(f"[upright] lower IK stops at {i}/{n_low} ({pe * 1000:.1f} mm, axis {np.degrees(ae):.0f} deg)", flush=True)
            break
        low.append(qi)
        q = qi
    _, R1 = KIN.palm(side, dict(zip(names, q)))
    return turn, low, R1


def upright_retreat(side, q_from, R1):
    """Back out from where the hand stopped: straight back along the fingers (toward the wrist; user 2026-11-28),
    6 cm, then up 6 cm, keeping the orientation. Backing out along the palm normal dragged the can with the thumb
    and tipped it (sim 2026-11-28)."""
    names = KIN.chain(side)
    pb, _ = KIN.palm(side, dict(zip(names, np.asarray(q_from, float))))
    nr = R1[:, 0] * [1, 1, 0]  # user (GUI): after setting it down the hand backs off, back along the fingers
    nr /= np.linalg.norm(nr) + 1e-9
    nn = R1[:, 1] * [1, 1, 0]  # palm normal (toward the item): first take the palm off it. Backing straight off, the
    nn /= np.linalg.norm(nn) + 1e-9  # proximal finger links dragged the light 4.8 cm chip tube out (sim 2026-11-28)
    back, qb = [], np.asarray(q_from, float)
    n0, n1, n2 = max(5, int(12 / S.SPEED_SCALE)), max(10, int(30 / S.SPEED_SCALE)), max(8, int(20 / S.SPEED_SCALE))
    p0 = pb - 0.015 * nn
    for i in range(1, n0 + 1):
        qb, _, _ = KIN.ik(side, pb - 0.015 * nn * i / n0, R=R1, q0=qb)
        back.append(qb)
    for i in range(1, n1 + 1):
        qb, _, _ = KIN.ik(side, p0 - 0.06 * nr * i / n1, R=R1, q0=qb)
        back.append(qb)
    for i in range(1, n2 + 1):
        qb, _, _ = KIN.ik(side, p0 - 0.06 * nr + [0, 0, 0.06 * i / n2], R=R1, q0=qb)
        back.append(qb)
    return back


def pose_edit(robot, side):
    """Hold the arm at the grasp pose with the hand open (human V); a "Hand pose" window has one slider per hand joint
    (degrees) that drives its target, so the user can pose the hand by eye. The thumb joint prims are selected at the
    start. Every ~1 s the measured hand joints (rad) go to
    logs/hand_pose_edit.json. Runs until the window closes."""
    stage = omni.usd.get_context().get_stage()
    thumb = [str(p.GetPath()) for p in stage.Traverse()
             if p.IsA(UsdPhysics.RevoluteJoint) and p.GetName().startswith(f"{side}_thumb")]
    omni.usd.get_context().get_selection().set_selected_prim_paths(thumb, True)
    print("[pose] thumb joints (selected):", *thumb, sep=" | ", flush=True)
    out = Path(__file__).resolve().parent.parent / "logs" / "hand_pose_edit.json"
    hand = [n for n in NAMES if n.startswith(f"{side}_") and any(f in n for f in ("thumb", "index", "middle", "ring", "pinky"))]
    # slider window (one slider per hand joint, degrees), like a joint teleop panel: drives the targets every frame
    import omni.ui as ui
    lo, hi = E.lower_upper(hand)
    models = {}
    win = ui.Window("Hand pose (degrees)", width=420, height=640)
    with win.frame:
        with ui.ScrollingFrame():
            with ui.VStack(spacing=4):
                ui.Label("thumb_mcp: base of the thumb | thumb_abd: spread from the index | thumb_pip / thumb_dip: "
                         "middle / tip joints", word_wrap=True, height=40)
                for n, l, h in zip(hand, lo, hi):
                    with ui.HStack(height=22):
                        ui.Label(n[len(side) + 1:], width=90)
                        m = ui.SimpleFloatModel(float(np.degrees(robot.target[NAMES.index(n)])))
                        ui.FloatSlider(m, min=float(np.degrees(l)), max=float(np.degrees(h)), step=0.5)
                        models[n] = m
    i = 0
    while simulation_app.is_running():
        for n, m in models.items():
            robot.target[NAMES.index(n)] = np.radians(m.get_value_as_float())
        robot._send(robot.target)
        simulation_app.update()
        i += 1
        if i % 60 == 0:
            q = robot.q_full()
            out.write_text(json.dumps({n[len(side) + 1:]: round(float(q[NAMES.index(n)]), 4) for n in hand}, indent=1),
                           encoding="utf-8")


def run_expert(robot, ep, rng, record, frames_dir=""):
    plan = ep["plan"]
    rec = ({"state": [], "state_full": [], "action": [], "action_full": [], **{n: [] for n in CAM_NAMES}}
           if record or frames_dir else None)
    side = plan["side"]  # the working arm; the other one idles
    if os.environ.get("STUDIO_DBG_JOINTS"):
        print("[plan] steps", {k_: len(plan[k_]) for k_ in ("transit", "down", "up", "carry", "lower", "retreat")},
              "mode", plan.get("grasp_mode"), flush=True)
        _a = np.array(plan["transit"])
        _d = np.abs(np.diff(_a, axis=0)).max(1)
        print("[plan] transit max step", round(float(_d.max()), 4), "at", int(_d.argmax()), "first",
              np.round(_a[0, :6], 3).tolist(), "last", np.round(_a[-1, :6], 3).tolist(), "grasp", np.round(plan["grasp_point"], 3).tolist(),
              "ready", np.round(S.ready_pos(side), 3).tolist(), "Z_SAFE", round(S.Z_SAFE, 3), flush=True)
    idle_side = "left" if side == "right" else "right"
    idle0 = np.r_[ready_pose(idle_side), 0.0] if ep.get("idle") is None else np.asarray(ep["idle"], float)
    idle = idle0.copy()
    lo8, hi8 = E.lower_upper(KIN.chain(idle_side))
    drift = np.zeros(NCH)
    drift_rng = np.random.default_rng([ep.get("seed", 0), 18])
    db = np.exp(-1.0 / max(args.idle_tau * args.control_hz, 1e-6))
    dart = np.zeros(NCH)
    da = np.exp(-1.0 / max(args.dart_tau, 1e-6))
    last = {"q": ready_pose(side).copy()}
    k = {"t": 0}

    def full(q8, g):
        a = np.empty(2 * BLK)
        a[side_slice(side)] = np.r_[q8, g]
        a[side_slice(idle_side)] = idle
        return a

    def step(q8, g, noisy=False):
        nonlocal idle
        if args.idle_drift > 0:
            drift[:] = db * drift + np.sqrt(1 - db ** 2) * drift_rng.normal(0, args.idle_drift, NCH)
            idle = np.r_[np.clip(idle0[:NCH] + drift, lo8 + 0.01, hi8 - 0.01), idle0[NCH]]
        a = full(q8, g).astype(np.float32)
        imgs = None
        if rec is not None:
            st, sf = robot.read_state()
            imgs = robot.grab()
            rec["state"].append(st)
            rec["state_full"].append(sf)
            rec["action"].append(a)
            rec["action_full"].append(robot.synergy_to_full(a.astype(np.float64), robot.target).astype(np.float32))
            for n, img in zip(CAM_NAMES, imgs):
                rec[n].append(img)
            if frames_dir and k["t"] % int(os.environ.get("STUDIO_FRAME_EVERY", "10")) == 0:
                from PIL import Image

                os.makedirs(frames_dir, exist_ok=True)
                extra = []
                if "dbg" in robot.scene.cams:
                    d, _ = robot.scene.cams["dbg"].get_data("rgb")
                    if d is not None:
                        extra = [d.numpy()[..., :3].astype(np.uint8)]
                Image.fromarray(np.concatenate(imgs + extra, 1)).save(os.path.join(frames_dir, f"f{k['t']:04d}.png"))
        qa = q8
        if args.dart_noise > 0 and noisy:
            dart[:] = da * dart + np.sqrt(1 - da ** 2) * rng.normal(0, args.dart_noise, NCH)
            qa = q8 + dart
        elif args.dart_noise > 0:
            dart[:] = 0.0
        robot.apply(full(qa, g))
        last["q"] = q8
        k["t"] += 1
        if os.environ.get("STUDIO_DBG_JOINTS") and k["t"] % 5 == 0:  # debug: measured vs target arm joints
            _ai = [NAMES.index(n) for n in KIN.chain(side)]
            print(f"[joints] t {k['t']} {k.get('trace', '')} meas {np.round(robot.q_full()[_ai], 2).tolist()} "
                  f"tgt {np.round(np.asarray(q8, float)[:len(_ai)], 2).tolist()}", flush=True)
        if k.get("trace"):  # debug: item pose every step of the release
            pp, qq = robot.item_pose(ep["target"])
            tl = float(np.degrees(np.arccos(np.clip(1.0 - 2.0 * (qq[1] ** 2 + qq[2] ** 2), -1.0, 1.0))))
            hits = []
            if k["trace"] in ("transit", "approach", "close", "retreat"):  # which colliders touch the item (box 3 mm around the can)
                import carb
                from omni.physx import get_physx_scene_query_interface
                it = S.ITEMS[ep["target"]]
                _r = it.get("radius", it.get("body_r", 0.03))
                he = carb.Float3(_r + 0.003, _r + 0.003, it.get("height", 0.1) / 2 - 0.004)

                def _hit(h):
                    hits.append(str(h.collision).split("/")[-2] + "/" + str(h.collision).split("/")[-1])
                    return True
                get_physx_scene_query_interface().overlap_box(
                    he, carb.Float3(*map(float, pp)), carb.Float4(float(qq[1]), float(qq[2]), float(qq[3]), float(qq[0])),
                    _hit, False)
                hits = sorted(set(h for h in hits if ep["target"] not in h))
            print(f"[trace] t {k['t']} {k['trace']} g {g:.2f} item {np.round(pp, 4).tolist()} tilt {tl:.1f} "
                  f"squeeze {robot.squeeze_nm():.2f} {hits if hits else ''}", flush=True)
        if LIVE:
            LIVE.frame(imgs, step=k["t"], grasp=round(float(g), 2))

    # power_v1 pre-shapes the thumb on the way; egodex_v2 (human data) keeps the hand open and closes thumb and
    # fingers together at the item
    gp = K.G_PRESHAPE if K.SYNERGY == "power_v1" else 0.0
    n_tr = len(plan["transit"])
    if args.debug:
        k["trace"] = "transit"
    for i, q in enumerate(plan["transit"]):  # pre-shape the thumb while the hand is high above the table
        step(q, gp * min(1.0, (i + 1) / max(1, n_tr - 2)), noisy=True)
    for _ in range(4):
        step(last["q"], gp)
    if args.debug:
        k["trace"] = "approach"
    for q in plan["down"]:
        step(q, gp)
    if os.environ.get("STUDIO_POSE_EDIT"):  # GUI: the user poses the hand by hand at the grasp pose (see pose_edit)
        pose_edit(robot, side)
    if os.environ.get("STUDIO_DBG_HOLD"):  # debug: hold at the grasp pose (GUI look, does the arm settle?)
        for _i in range(int(os.environ["STUDIO_DBG_HOLD"])):
            step(last["q"], gp)
            if args.debug and _i % 10 == 9:
                _ai = [NAMES.index(n) for n in KIN.chain(side)]
                print(f"[dbg] hold {_i + 1}: arm err {np.round(robot.target[_ai] - robot.q_full()[_ai], 3).tolist()}", flush=True)
    if args.debug:  # which robot links touch the counter top or the target item at the grasp pose
        import carb
        from omni.physx import get_physx_scene_query_interface
        for _nm, _he, _c in (("counter top", (0.6, 0.4, 0.004), (0.0, 0.45, S.TABLE_TOP + 0.002)),
                             ("target", (0.06, 0.06, 0.07), tuple(robot.item_pose(ep["target"])[0]))):
            _hits = []
            get_physx_scene_query_interface().overlap_box(carb.Float3(*_he), carb.Float3(*map(float, _c)),
                                                          carb.Float4(0.0, 0.0, 0.0, 1.0),
                                                          lambda h: (_hits.append(str(h.collision)), True)[1], False)
            print(f"[dbg] touching {_nm}: {sorted(set('/'.join(h.split('/')[-4:]) for h in _hits if 'Robot' in h or 'left_' in h or 'right_' in h or 'cad' in h))}")
        _ai = [NAMES.index(n) for n in KIN.chain(side)]
        print(f"[dbg] at grasp: arm err {np.round(robot.target[_ai] - robot.q_full()[_ai], 3).tolist()} "
              f"target {np.round(robot.target[_ai], 3).tolist()}", flush=True)
    gc = float(S.ITEMS[ep["target"]]["close"])  # how far this item is squeezed: less on light / soft items
    if args.debug_no_grasp:
        gc = gp
    if args.debug:
        k["trace"] = "close"
    for i in range(1, 16):  # close the fingers over 0.6 s
        step(last["q"], gp + (gc - gp) * i / 15)
    for _ in range(8):
        step(last["q"], gc)
    if args.debug:
        _qm = dict(zip(NAMES, robot.q_full()))
        _W = KIN.fk(_qm)
        _pc = robot.item_pose(ep["target"])[0]
        for _ln in ("thumb_dp", "thumb_ip", "index_ip", "pinky_ip", "palm"):
            _M = _W.get(f"{side}_{_ln}")
            if _M is not None:
                _d = _M[:3, 3] - _pc
                print(f"[dbg]   {_ln}: from can axis r {np.hypot(_d[0], _d[1]) * 100:.1f} cm dx {_d[0] * 100:+.1f} "
                      f"dy {_d[1] * 100:+.1f} dz {_d[2] * 100:+.1f} (radius {S.ITEMS[ep['target']].get('radius', 0) * 100:.1f})")
        _tq = {n: round(float(v), 2) for n, v in _qm.items() if n.startswith(f"{side}_thumb")}
        print(f"[dbg]   thumb joints measured {_tq} target {K.grasp_pose(gc, side) and {n: round(v, 2) for n, v in K.grasp_pose(gc, side).items() if 'thumb' in n}}")
        print(f"[dbg] closed on {ep['target']}: squeeze {robot.squeeze_nm():.2f} Nm "
              f"item {np.round(robot.item_pose(ep['target'])[0], 3)} grasp state {robot.read_state()[0][side_slice(side)][NCH]:.2f}")
    if args.debug:
        k["trace"] = "lift"
    for q in plan["up"]:
        step(q, gc)
    for _ in range(5):
        step(last["q"], gc)
    if robot.lift_max < 0.03 and not args.debug_no_grasp:  # missed grasp: the rest is an empty-hand carry; end now (never saved: check fails)
        if args.debug:
            print(f"[dbg] missed {ep['target']}: lift {robot.lift_max:.3f} m after the lift phase, ending early", flush=True)
        return rec
    arm_idx = [NAMES.index(n) for n in KIN.chain(side)]

    def dbg(tag):
        if not args.debug:
            return
        err = robot.target[arm_idx] - robot.q_full()[arm_idx]
        j = int(np.argmax(np.abs(err)))
        print(f"[dbg] {tag}: {ep['target']} at {np.round(robot.item_pose(ep['target'])[0], 3)} squeeze "
              f"{robot.squeeze_nm():.2f} Nm; worst arm tracking {KIN.chain(side)[j]} {err[j]:+.3f} rad "
              f"(target {robot.target[arm_idx][j]:+.3f}; all {np.round(err, 3).tolist()})", flush=True)
    dbg("lifted")
    if args.debug:
        k["trace"] = "carry"
    for q in plan["carry"]:  # over the customer tray
        step(q, gc)
    dbg("over tray")
    if args.debug:  # which way is the held can tipped, in the grasp frame (x fingers, y palm normal, z index side)?
        _p, _qq = robot.item_pose(ep["target"])
        w_, x_, y_, z_ = _qq
        ax = np.array([2 * (x_ * z_ + w_ * y_), 2 * (y_ * z_ - w_ * x_), 1 - 2 * (x_ * x_ + y_ * y_)])  # item +z in world
        _, Rh = KIN.palm(side, {n: robot.q_full()[NAMES.index(n)] for n in KIN.chain(side)})
        print(f"[dbg] held can axis: world {np.round(ax, 2).tolist()} grasp frame {np.round(Rh.T @ ax, 2).tolist()}",
              flush=True)
    if args.debug:
        k["trace"] = "lower"
    # set the item down: keep lowering until its base is on the tray floor, then stop there (user 2026-11-28: the whole
    # bottom on the floor before the hand lets go). The plan goes deeper than the floor because the can rides up to
    # ~3 cm in the closing hand; stopping on contact also keeps the hand off the floor.
    it_ = S.ITEMS[ep["target"]]
    retreat_q = plan["retreat"]
    upright = upright_place(robot, side, ep["target"], last["q"]) if (
        plan.get("grasp_mode") == "side" and ep["target"] in S.CAN_KEYS) else None
    if upright is not None:  # turn the held can upright over the tray, then lower it until its base is down
        rot, lower_q, R_up = upright
        for q in rot:
            step(q, gc)
        for q in lower_q:
            step(q, gc)
            if robot.item_pose(ep["target"])[0][2] - it_["height"] / 2 - (S.TRAY[2] + 0.004) < 0.002:
                break
        retreat_q = upright_retreat(side, last["q"], R_up)
    else:
        if plan.get("grasp_mode") == "side" and ep["target"] in S.CAN_KEYS:
            dbg("upright place: no IK, planned lower")
        for q in plan["lower"]:
            step(q, gc)
            if "height" in it_ and plan.get("grasp_mode") == "side":
                if robot.item_pose(ep["target"])[0][2] - it_["height"] / 2 - (S.TRAY[2] + 0.004) < 0.002:
                    break
    dbg("lowered")
    if args.debug and "height" in S.ITEMS[ep["target"]]:  # is the base down on the tray floor before the hand opens?
        _z = robot.item_pose(ep["target"])[0][2] - S.ITEMS[ep["target"]]["height"] / 2
        print(f"[dbg] base above tray floor before opening: {100 * (_z - (S.TRAY[2] + 0.004)):.2f} cm", flush=True)
    # the item stands on the tray floor and the arm is held off its target (up to 0.055 rad at the wrist): move the
    # target to where the arm is, or that stored spring pushes the palm into a released can and tips it (2026-11-27)
    if args.debug:
        k["trace"] = "relax"
    q_low = np.asarray(last["q"], float)
    q_rel = robot.q_full()[arm_idx].astype(float)
    for i in range(1, 11):
        step(q_low + (q_rel - q_low) * i / 10, gc)
    dq = q_rel - q_low
    g_open = 0.2 if K.SYNERGY == "power_v1" else 0.0  # wider than the pre-shape: fingers clear the item's sides instead of flicking a tall can over
    # human side grasp: loosen until the item stands on its own, then open fully in place and back the palm off
    # (withdrawing with curled fingers dragged cans along and tipped them)
    g_let = g_open if K.SYNERGY == "power_v1" else 0.5 * gc
    if args.debug:
        k["trace"] = "loosen"
    n_ls = max(8, int(30 / S.SPEED_SCALE))  # loosen over 1.2 s at speed 1: the item is set down on the tray floor
    for i in range(1, n_ls + 1):
        step(last["q"], gc + (g_let - gc) * i / n_ls)
    if args.debug:
        k["trace"] = "open"
    n_op = max(8, int(25 / S.SPEED_SCALE))  # then open over 1.0 s at speed 1
    for i in range(1, n_op + 1):
        step(last["q"], g_let + (g_open - g_let) * i / n_op)
    dbg("opened")
    if args.debug:
        k["trace"] = "retreat"
    n_rt = len(retreat_q)
    for i, q in enumerate(retreat_q):  # the offset fades out as the open hand backs off
        step(np.asarray(q) + dq * (1.0 - (i + 1) / n_rt), g_open)
    k["trace"] = ""
    for _ in range(10):  # let the item settle before the success check
        step(last["q"], g_open)
    if args.debug:
        print(f"[dbg] end: {ep['target']} at {np.round(robot.item_pose(ep['target'])[0], 3)} "
              f"peak squeeze {robot.peak_squeeze:.2f} Nm (limit {S.ITEMS[ep['target']]['max_squeeze_nm']}) "
              f"lift max {robot.lift_max:.3f} m")
    return rec


def save_episode(rec, path, ep, info):
    tmp = os.path.join(os.path.dirname(path), "tmp_" + os.path.basename(path))  # write + rename: a killed worker
    # never leaves a truncated episode_*.npz (the tmp name does not match that pattern)
    np.savez_compressed(tmp, state=np.asarray(rec["state"], np.float32), state_full=np.asarray(rec["state_full"], np.float32),
                        action=np.asarray(rec["action"], np.float32), action_full=np.asarray(rec["action_full"], np.float32),
                        **{n: np.asarray(rec[n], np.uint8) for n in CAM_NAMES}, task=ep["task"], fps=args.control_hz,
                        names=np.array(SYN_NAMES), names_full=np.array(NAMES), embodiment=E.id, meta=json.dumps(info))
    os.replace(tmp, path)


def gui_camera():
    if args.headless:
        return
    try:
        from isaacsim.core.rendering_manager import ViewportManager

        ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=[0.0, 1.55, TABLE_TOP + 0.67],
                                        target=[0.0, 0.35, TABLE_TOP + 0.17])  # customer view
    except Exception as e:
        print(f"[sim] viewport camera not set: {e!r}")


def expert():
    global LIVE
    scene = Scene()
    robot = Robot(scene)
    LIVE = Live(robot)
    gui_camera()
    ready_pose()
    if args.record:
        os.makedirs(args.record, exist_ok=True)
    results = open(args.results_json, "a", encoding="utf-8") if args.results_json else None
    seeds_done = []
    for f in sorted(os.listdir(args.record)) if args.record else []:
        if not (f.startswith("episode_") and f.endswith(".npz")) or ".tmp" in f:
            continue
        try:
            with np.load(os.path.join(args.record, f)) as z:
                seeds_done.append(json.loads(str(z["meta"]))["seed"])
        except Exception as e:  # truncated file from a killed run: set it aside, never train on it
            os.replace(os.path.join(args.record, f), os.path.join(args.record, f + ".bad"))
            print(f"[expert] WARNING: unreadable {f} ({e!r}) renamed to .bad")
    n_have = len(seeds_done)
    tries = wins = 0
    if n_have:  # resume: continue after the last recorded seed (never re-record a seed)
        last_seed = max(seeds_done)
        tries = max(0, last_seed + 1 - args.seed)
        wins = n_have
        print(f"[expert] resume: {n_have} episodes in {args.record}, last seed {last_seed}")
    t_all = time.time()
    while simulation_app.is_running():
        if not args.loop and ((args.episodes and wins >= args.episodes) or (args.tries and tries >= args.tries)):
            break
        if not args.loop and not args.episodes and not args.tries and tries >= 1:
            break
        seed = args.seed + tries
        rng = np.random.default_rng(seed)
        t0 = time.time()
        ep = new_episode(rng)
        tries += 1
        if ep is None:
            print(f"[expert] seed {seed}: no feasible layout")
            continue
        ep["seed"] = seed
        if IDLE:
            ep["idle"] = idle_arm(seed, "left" if ep["plan"]["side"] == "right" else "right")
        setup_episode(robot, ep)
        z0 = None
        LIVE.frame(force=True, seed=seed, task=ep["task"], phase="expert", step=0, wins=wins, **{"try": tries},
                   recorded=n_have, target=args.episodes, dart_noise=args.dart_noise)
        rec = run_expert(robot, ep, rng, bool(args.record), args.save_frames if tries == 1 else "")
        ok, chk = check_success(robot, ep, z0)
        wins += ok
        info = {"seed": seed, "success": bool(ok), **chk, "task": ep["task"],
                "layout": {k: [round(float(v), 4) for v in (*it["pos"][:2], np.degrees(it["yaw"]))]
                           for k, it in ep["items"].items()},
                "steps": len(rec["action"]) if rec else None, "seconds": round(time.time() - t0, 1),
                "dart_noise": args.dart_noise, "grasp_dz": args.grasp_dz, "grasp_dy": args.grasp_dy,
                "idle_pose": args.idle_pose, "idle_drift": args.idle_drift, "idle_grasp": args.idle_grasp,
                "randomization": ep.get("randomization")}
        if ok and args.record:
            path = os.path.join(args.record, f"episode_{n_have:04d}.npz")
            save_episode(rec, path, ep, info)
            n_have += 1
        print(f"[expert] try {tries - 1} seed {seed}: {'SUCCESS' if ok else 'fail'} {json.dumps(chk)} "
              f"({time.time() - t0:.1f}s) [{wins}/{tries}]")
        LIVE.status.update(wins=wins, recorded=n_have, phase="reset")
        LIVE.result({"seed": seed, "success": bool(ok), **chk})
        if results:
            results.write(json.dumps(info) + "\n")
            results.flush()
    print(f"[expert] done: {wins}/{tries} successful, {time.time() - t_all:.0f}s")


def evaluate():
    import socket

    from wire import HOST, recv_msg, send_msg

    global LIVE
    scene = Scene()
    robot = Robot(scene)
    LIVE = Live(robot)
    gui_camera()
    ready_pose()
    sock = socket.create_connection((HOST, args.port), timeout=300)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    send_msg(sock, {"cmd": "info"})
    print(f"[eval] connected to policy server: {recv_msg(sock)}")
    results = open(args.results_json, "a", encoding="utf-8") if args.results_json else None
    steps = int(round(args.episode_seconds * args.control_hz))
    lo48, hi48 = E.lower_upper(NAMES)
    lo = np.array([lo48[NAMES.index(n)] if n in NAMES else 0.0 for n in SYN_NAMES])
    hi = np.array([hi48[NAMES.index(n)] if n in NAMES else 1.0 for n in SYN_NAMES])
    tries = wins = 0
    while simulation_app.is_running() and (not args.episodes or tries < args.episodes):
        seed = args.seed + tries
        rng = np.random.default_rng(seed)
        t0 = time.time()
        ep = new_episode(rng)
        tries += 1
        if ep is None:
            continue
        ep["seed"] = seed
        setup_episode(robot, ep)
        z0 = None
        send_msg(sock, {"cmd": "reset", "seed": seed})
        recv_msg(sock)
        tgt = start_action().astype(np.float64)
        step, infer_ms, max_lift = 0, [], 0.0
        tdir = os.path.join(args.trace_dir, str(seed)) if args.trace_dir else ""
        if tdir:
            os.makedirs(tdir, exist_ok=True)
            trace = open(os.path.join(tdir, "trace.jsonl"), "w", encoding="utf-8")
            want = S.side_of(ep["items"][ep["target"]]["pos"])
            q_prev = robot.read_state()[0].copy()
        LIVE.frame(force=True, seed=seed, task=ep["task"], phase="policy", step=0, wins=wins, **{"try": tries},
                   target=args.episodes, exec_steps=args.exec_steps)
        tgt_full = robot.target.astype(np.float64).copy()
        arm_mask = np.array([rig.is_arm(n) for n in NAMES])
        while step < steps and simulation_app.is_running():
            st, sf = robot.read_state()
            if args.space == "joint_full":
                st = sf
            imgs = robot.grab()
            t_inf = time.perf_counter()
            send_msg(sock, {"cmd": "infer", "state": st, "images": imgs, "cam_names": list(CAM_NAMES),
                            "task": ep["task"], "exec_steps": args.exec_steps})
            reply = recv_msg(sock)
            infer_ms.append(1000.0 * (time.perf_counter() - t_inf))
            if args.space == "joint_full":  # full joint targets: rate-limit the arm joints, the hand goes straight
                raw_ = np.asarray(reply["actions"], np.float64)
                if args.debug and step % 40 == 0:
                    _ai = [NAMES.index(n) for n in KIN.chain("right")] + [NAMES.index(n) for n in KIN.chain("left")]
                    print(f"[evaldbg] step {step} state R/L arm {np.round(np.asarray(st)[_ai], 2).tolist()} | "
                          f"chunk[0] {np.round(raw_[0][_ai], 2).tolist()} | chunk[-1] {np.round(raw_[-1][_ai], 2).tolist()} "
                          f"shape {raw_.shape}", flush=True)
                chunk = np.clip(raw_, lo48, hi48)
                for a in chunk[: args.exec_steps]:
                    d = a - tgt_full
                    d[arm_mask] = np.clip(d[arm_mask], -args.max_step_rad, args.max_step_rad)
                    tgt_full = tgt_full + d
                    robot.apply_full(tgt_full)
                    step += 1
                    max_lift = robot.lift_max
                    LIVE.frame(step=step, lift=round(max_lift, 3), infer_ms=round(infer_ms[-1], 1))
                    if step >= steps:
                        break
                continue
            chunk = np.clip(np.asarray(reply["actions"], np.float64), lo, hi)
            for a in chunk[: args.exec_steps]:
                tgt = tgt + np.clip(a - tgt, -args.max_step_rad, args.max_step_rad)
                for gi in (NCH, 2 * BLK - 1):
                    tgt[gi] = float(np.clip(a[gi], 0.0, 1.0))
                robot.apply(tgt)
                step += 1
                max_lift = robot.lift_max
                if tdir and step % 5 == 0:
                    st5, qf = robot.read_state()
                    qm = {n: float(qf[i]) for n, i in robot.idx.items()}
                    W = KIN.fk(qm)
                    item = robot.item_pose(ep["target"])[0]
                    rec5 = {"step": step, "item": np.round(item, 3).tolist()}
                    for sd in SIDES:
                        pk, Rk = KIN.palm(sd, qm, W)
                        hp = pk + Rk @ np.array(K.GRASP_OBJ_OFFSET)
                        sl = side_slice(sd)
                        rec5[sd] = {"hand": np.round(hp, 3).tolist(), "to_item": round(float(np.linalg.norm(hp - item)), 3),
                                    "grasp_cmd": round(float(tgt[sl][-1]), 2), "grasp": round(float(st5[sl][-1]), 2),
                                    "moved": round(float(np.abs(st5[sl][:-1] - q_prev[sl][:-1]).max()), 3)}
                    rec5["want"] = want
                    q_prev = st5.copy()
                    trace.write(json.dumps(rec5) + chr(10))
                if tdir and step % 10 == 0:
                    from PIL import Image
                    extra = []
                    if "dbg" in robot.scene.cams:
                        d, _ = robot.scene.cams["dbg"].get_data("rgb")
                        if d is not None:
                            extra = [d.numpy()[..., :3].astype(np.uint8)]
                    Image.fromarray(np.concatenate(list(robot.grab()) + extra, 1)).save(os.path.join(tdir, f"f{step:04d}.png"))
                LIVE.frame(step=step, grasp=round(float(tgt[2 * BLK - 1]), 2), lift=round(max_lift, 3),
                           infer_ms=round(infer_ms[-1], 1))
                if step >= steps:
                    break
        for _ in range(10):
            robot.apply_full(tgt_full) if args.space == "joint_full" else robot.apply(tgt)
        if tdir:
            trace.close()
        ok, chk = check_success(robot, ep, z0)
        wins += ok
        print(f"[eval] episode {tries - 1} seed {seed}: {'SUCCESS' if ok else 'fail'} {json.dumps(chk)} "
              f"max lift {max_lift:.3f} ({time.time() - t0:.1f}s) [{wins}/{tries}]")
        LIVE.status.update(wins=wins, phase="reset")
        LIVE.result({"seed": seed, "success": bool(ok), **chk})
        if results:
            results.write(json.dumps({"episode": tries - 1, "seed": seed, "success": bool(ok), "steps": step,
                                      "seconds": round(time.time() - t0, 1), "exec_steps": args.exec_steps,
                                      "episode_seconds": args.episode_seconds, "max_lift_m": round(max_lift, 4),
                                      "n_infer": len(infer_ms),
                                      "infer_ms_mean": round(float(np.mean(infer_ms)), 2) if infer_ms else None,
                                      "infer_ms_max": round(float(np.max(infer_ms)), 2) if infer_ms else None,
                                      "task": ep["task"], **chk}) + "\n")
            results.flush()
    print(f"[eval] done: {wins}/{tries} successful")
    sock.close()


def evaluate_jetson():
    from jetson_eval_transport import JetsonAgent

    if args.control_hz != E.control_hz or args.exec_steps < 1 or args.episode_seconds <= 0:
        raise ValueError("Gate 2 requires the embodiment's control rate and positive episode length and exec_steps")
    robot = Robot(Scene())
    gui_camera()
    routes = dict(pair.split("=", 1) for pair in args.agent_route.split()) if args.agent_route else {}
    first = next(iter(routes.values()), args.agent_profile)
    agent = JetsonAgent(args.agent_url, first, args.agent_version, NAMES, CAM_NAMES)
    if routes:  # every routed profile must be on the Jetson in this version before the first episode
        from shop_coordinator import route
        served = {(m["id"], m["version"]) for m in agent.request("/models")}
        missing = [p for p in routes.values() if (p, args.agent_version) not in served]
        if missing:
            agent.close()
            raise RuntimeError(f"Jetson does not advertise {missing} in version {args.agent_version}")
    steps = int(round(args.episode_seconds * args.control_hz))
    wins = 0
    try:
        with open(args.results_json, "x", encoding="utf-8") as results:
            for episode in range(args.episodes):
                seed = args.seed + episode
                print(f"[jetson-eval] preparing seed {seed} ({episode + 1}/{args.episodes})", flush=True)
                ep = new_episode(np.random.default_rng(seed))
                if ep is None:
                    raise RuntimeError(f"Evaluation seed {seed} has no feasible layout")
                ep["seed"] = seed
                setup_episode(robot, ep)
                z0 = None

                item = None
                if routes:  # the coordinator picks the item's model from the request text (PC side, deterministic)
                    item = route(ep["task"])
                    if item not in routes:
                        raise RuntimeError(f"request {ep['task']!r} routes to {item!r}, which has no --agent-route")
                    agent.profile = routes[item]
                # diagnostics only (not scored): how far each arm really moved from its start pose
                q0, travel = robot.q_full(), dict.fromkeys(SIDES, 0.0)
                arm_idx = {s: [NAMES.index(n) for n in KIN.chain(s)] for s in SIDES}

                def apply(q):
                    robot.apply_full(q)
                    d = np.abs(robot.q_full() - q0)
                    for s in SIDES:
                        travel[s] = max(travel[s], float(d[arm_idx[s]].max()))

                sim_t0 = SimulationManager.get_simulation_time()
                published = agent.episode(ep["task"], steps, args.exec_steps,
                                          lambda: (robot.q_full(), robot.grab()), apply)
                step_ms = 1000.0 * (SimulationManager.get_simulation_time() - sim_t0) / steps
                for _ in range(10):
                    robot.apply_full(robot.target)
                success, checks = check_success(robot, ep, z0)
                wins += success
                row = {"seed": seed, "task": ep["task"], "profile": agent.profile, "routed_item": item,
                       "version": args.agent_version,
                       "success": bool(success), "steps": steps,
                       "published_steps": published, "exec_steps": args.exec_steps,
                       "control_hz": args.control_hz, "sim_timing": args.sim_timing, "sim_step_ms": round(step_ms, 2), "episode_seconds": args.episode_seconds,
                       "expected_side": ep["plan"]["side"],
                       "arm_travel_rad": {s: round(v, 3) for s, v in travel.items()},
                       "items_moved_m": {k: round(float(np.linalg.norm(robot.item_pose(k)[0] - ep["start"][k])), 3)
                                         for k in S.ITEMS}, **checks}
                print(f"[jetson-eval] {episode + 1}/{args.episodes} seed {seed}: {row} [{wins} successful]", flush=True)
                print(json.dumps(row), file=results, flush=True)
    finally:
        agent.close()


def _physx_sim():
    """PhysX simulation interface: simulate() + fetch_results() step physics without an app update (no rendering)."""
    import omni.physx

    return omni.physx.get_physx_simulation_interface()


def chat():
    """One shop scene kept live as a ROS peer of the Jetson agent (same as dual_orca_pick_sim.py --chat).

    Every joint_states message names the last executed command (its frame_id), so the agent infers the next chunk while
    the robot moves and keeps only a few commands ahead of a sim slower than 25 Hz. With --chat-sync (no such echo) the sim
    publishes only while no command is queued, else the agent would infer from a half-way observation. The user types a request in the Jetson frontend /chat, the agent
    publishes joint_command and this loop applies one per control step at wall-clock control_hz.
    Type `reset` (next seed's item layout) or `quit` in this console."""
    import queue
    import threading

    from jetson_eval_transport import JetsonLiveLink

    if args.control_hz != E.control_hz or min(args.image_every, args.moving_image_every) < 1:
        raise ValueError("Chat mode needs the embodiment's control rate, --image-every and --moving-image-every >= 1")
    robot = Robot(Scene())
    gui_camera()
    robot.render_last_only = args.chat_fast_physics
    robot.ramp = not args.chat_hold_targets
    link = JetsonLiveLink(NAMES, CAM_NAMES)
    seed = args.seed
    typed = queue.Queue()
    threading.Thread(target=lambda: [typed.put(line.strip().lower()) for line in sys.stdin], daemon=True).start()

    def reset():
        nonlocal seed
        ep = new_episode(np.random.default_rng(seed))
        if ep is None:
            raise RuntimeError(f"Seed {seed} has no feasible item layout")
        setup_episode(robot, ep)
        link.clear_commands()
        print(f"[chat] scene ready (seed {seed}, items {list(ep['items'])}; e.g. {ep['task']!r}); "
              "open /chat on the Jetson frontend", flush=True)
        seed += 1

    reset()
    period, step, deadline = 1.0 / args.control_hz, 0, time.monotonic()
    prof = {"physics": 0.0, "grab": 0.0, "publish": 0.0, "n": 0, "cmds": 0, "t0": time.monotonic()}
    try:
        while simulation_app.is_running():
            while not typed.empty():
                word = typed.get()
                if word == "reset":
                    reset()
                elif word in ("quit", "exit", "q"):
                    return
            for _ in range(64):  # spin_once handles one message: drain everything that arrived during the last step
                link.spin()
            command = link.pop_command()
            t0 = time.perf_counter()
            if command is None:
                robot.apply_full(robot.target)  # idle: hold the last targets
            else:
                prof["cmds"] += 1
                unknown = set(command) - set(NAMES)
                if unknown:
                    raise ValueError(f"Jetson command has joints the robot lacks: {sorted(unknown)[:3]}")
                robot.apply_full([command.get(n, robot.target[i]) for i, n in enumerate(NAMES)])
            t1 = time.perf_counter()
            for _ in range(64):
                link.spin()
            settled = not link.commands  # --chat-sync: publish only a state that all received commands have reached
            if command is None:
                due = settled and step % args.image_every == 0
            elif args.chat_sync:
                due = settled
            else:
                due = step % args.moving_image_every == 0
            images = robot.grab() if due else None
            if args.save_frames and images and step == 0:
                os.makedirs(args.save_frames, exist_ok=True)
                np.savez(os.path.join(args.save_frames, f"chat_seed{args.seed}.npz"), state=robot.q_full(), camera1=images[0])
            t2 = time.perf_counter()
            if settled or not args.chat_sync:
                link.publish(robot.q_full(), images, echo=not args.chat_sync)
            t3 = time.perf_counter()
            prof["physics"] += t1 - t0
            prof["grab"] += t2 - t1
            prof["publish"] += t3 - t2
            prof["n"] += 1
            if time.monotonic() - prof["t0"] >= 5.0:  # how fast the loop really runs (target: control_hz)
                n, dt = prof["n"], time.monotonic() - prof["t0"]
                print(f"[chat] {n / dt:.1f} Hz (target {args.control_hz:g}); per step ms: physics+render "
                      f"{1e3 * prof['physics'] / n:.0f} (physx-only substeps {1e3 * robot.split[0] / n:.0f}, "
                      f"app update {1e3 * robot.split[1] / n:.0f}), grab {1e3 * prof['grab'] / n:.0f}, publish "
                      f"{1e3 * prof['publish'] / n:.0f}; Jetson commands {prof['cmds']}, queued {len(link.commands)}",
                      flush=True)
                prof.update(physics=0.0, grab=0.0, publish=0.0, n=0, cmds=0, t0=time.monotonic())
                robot.split = [0.0, 0.0]
            step += 1
            deadline += period
            time.sleep(max(0.0, deadline - time.monotonic()))
            if deadline < time.monotonic() - 1.0:  # sim slower than real time: do not try to catch up
                deadline = time.monotonic()
    finally:
        link.close()


def main():
    if args.cam_probe:
        sys.exit("--cam-probe: use dual_orca_pick_sim.py (same robot and cameras)")
    elif args.chat:
        chat()
    elif args.port:
        evaluate()
    elif args.expert:
        expert()
    elif args.agent_url:
        evaluate_jetson()
    else:
        sys.exit("choose --expert, --port or --agent-url")
    if not args.headless and args.loop:
        while simulation_app.is_running():
            simulation_app.update()
    simulation_app.close()


if __name__ == "__main__":
    main()
