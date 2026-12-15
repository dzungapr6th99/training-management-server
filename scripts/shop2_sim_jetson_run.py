"""Shop v3 expert: grocery counter (C bar, 8 item types in clusters), pan/tilt U8, arms hanging at home.

Per episode: the 8 item clusters are shuffled over the 8 wing slots, the robot stands somewhere behind the target cluster
(so the side grasp is in reach), a request names one item type, and a zone prompt tells which types are on which wing.
The head camera first sweeps the wings (the robot does not know where the item is), THEN the arm picks it, sets it on a
tray beside the cluster (the thumb opens), and the arms go back to hang.

  set STUDIO_DUAL_EMBODIMENT=...\\embodiment_pan_tilt.yaml  (set by default below)
  D:\\Isaac\\isaacsim\\python.bat shop2_sim.py [--headless] --episodes 3 [--record DIR]
  SHOP2_ARM_COLLISION=convexDecomposition or sdf overrides the arm meshes for this run (default: asset hulls).
  --still-check --target yakult reports item motion and PhysX collider pairs during the early arm motion.
  Augmentation switches (--reach, off by default): SHOP2_PLAN_MEASURED=1 plans the grasp from the settled item pose;
  SHOP2_GRASP_BY_WIDTH=1 moves the side-grasp object point with the item's collider radius (SHOP2_GRASP_R_REF).
  SHOP2_CHAIN=1 records a second item from the scene right after the first one was set down and the hand backed off.

Recorded (--record): camera1 = the Astra on the pan/tilt head (the ONLY camera, like the robot); state_full / action_full =
all 44 arm+hand joints in embodiment order + head pan, tilt (46 columns; names_full lists them); `task` = zone prompt +
request. Episodes are saved only when the success check passes.
"""
import argparse
import json
import os
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--episodes", type=int, default=1)
parser.add_argument("--tries", type=int, default=0)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--record", default="")
parser.add_argument("--results-json", default="")
parser.add_argument("--resume", action="store_true",
                    help="number new episodes after the episode_*.npz already in --record (give a new --seed)")
parser.add_argument("--control-hz", type=float, default=25.0)
parser.add_argument("--physics-hz", type=float, default=100.0)
parser.add_argument("--img-size", type=int, default=720)
parser.add_argument("--no-img", action="store_true", help="debug: skip the camera render")
parser.add_argument("--frames", default="", help="debug: save an outside + head frame every 10 steps here")
parser.add_argument("--target", default="", help="debug: force the requested item type")
parser.add_argument("--debug", action="store_true")
parser.add_argument("--jstand", type=float, nargs=2, default=None)
parser.add_argument("--jprobe", action="store_true", help="debug: move joint2 of each arm alone and print where the palm goes")
parser.add_argument("--no-self-collision", action="store_true", help="debug: PhysX self-collision off (old behaviour)")
parser.add_argument("--author", action="store_true",
                    help="GUI: robot at the stand, Tools > Robotics > Robot Poser open; named poses are exported to --poses")
parser.add_argument("--at-grasp", action="store_true",
                    help="with --author: a can on the left wing and the left arm at the planned grasp, stored as pose_3")
parser.add_argument("--replay", action="store_true", help="GUI: play the named poses in --poses in name order, smoothly")
parser.add_argument("--poses", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "shop2_arm_poses.json"))
parser.add_argument("--slow", type=float, default=0.0, help="GUI: extra seconds per control step, to watch the motion")
parser.add_argument("--probe", type=float, nargs="*", default=None, help="debug: x y pairs; settle the robot there and list items off the counter")
parser.add_argument("--reach", action="store_true",
                    help="GUI: the user's key poses pose_1 -> pose_2, then the V of the hand to the item (shop2_reach)")
parser.add_argument("--grasp", default="auto", choices=("auto", "side", "top", "both"),
                    help="--reach: auto = round items from the side, boxes from above (the other grasp if that has no plan); both = each item alternates the "
                         "two grasps by seed (the other one if the first has no plan); side / top = that grasp only")
parser.add_argument("--layout", default="grid", choices=("half", "row", "grid"),
                    help="half: 3 items per type, the column next to the bay (user 2026-12-04: half the items; the "
                         "outer column is parked under the floor); row: the picked slot's 6 items in one row along the "
                         "wing (items in front of the target: the forearm hits them); grid: 2 columns x 3 rows as built")
parser.add_argument("--counter-top", type=float, default=1.25,
                    help="counter top height, m (the counter mesh and its collision boxes move down/up with it)")
parser.add_argument("--arm-kp", type=float, default=2000.0)
parser.add_argument("--arm-kd", type=float, default=100.0)
# Gate 2: the policy on the Jetson drives all 46 joints (arms, hands, head) from the head camera; this PC runs physics
parser.add_argument("--port", type=int, default=0, help="FR2: evaluate a policy on this localhost socket port")
parser.add_argument("--agent-url", default="", help="Gate 2: Jetson base URL up to /api/vla (needs --agent-profile, "
                                                    "--agent-version, --results-json; use with --reach scene options)")
parser.add_argument("--agent-profile", default="")
parser.add_argument("--agent-version", default="")
parser.add_argument("--exec-steps", type=int, default=16)
parser.add_argument("--episode-seconds", type=float, default=36.0)
parser.add_argument("--agent-namespace", default="yellowarm_sim")
parser.add_argument("--chat", action="store_true", help="live scene over ROS 2: the Jetson /chat page drives the robot; "
                                                       "type reset / quit in this console")
parser.add_argument("--still-check", action="store_true", help="debug: do items move with the robot still / arm raised?")
parser.add_argument("--yakult-contacts", action="store_true",
                    help="with --agent-url: log the first Yakult contact with each collider per eval phase")
parser.add_argument("--image-every", type=int, default=4, help="chat: publish the head camera every N control steps")
# FR2 case set (2026-12-09, see fr2_build / fr2_run): off unless one of these is given
parser.add_argument("--fr2-build", default="", help="write an FR2 case file here: test seeds from --seed, each case "
                                                    "checked by the reach expert (use with --reach scene options)")
parser.add_argument("--fr2-items", default="coca_cola,pepsi,lime_soda,milk_carton,snack_box,yakult,brown_coffee",
                    help="fr2-build: item types in the training data")
parser.add_argument("--fr2-single", type=int, default=2, help="fr2-build: single-item cases per item")
parser.add_argument("--fr2-chain", type=int, default=1, help="fr2-build: chain cases per SECOND item")
parser.add_argument("--fr2-bundle", default="", help="GR00T bundle folder (manifest.json): fr2-build copies its I/O "
                                                     "contract into the case file, fr2-cases checks the sim against it")
parser.add_argument("--fr2-cases", default="", help="with --port or --agent-url: run the policy on this case file")
parser.add_argument("--fr2-kinds", default="single,chain_expert,chain_policy",
                    help="fr2-cases: which runs (single, chain_expert, chain_policy)")
args, _ = parser.parse_known_args()

ARM_COLLISION = os.environ.get("SHOP2_ARM_COLLISION", "convexHull").strip()
if ARM_COLLISION not in ("convexHull", "convexDecomposition", "sdf"):
    parser.error("SHOP2_ARM_COLLISION must be convexHull, convexDecomposition, or sdf")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
os.environ.setdefault("STUDIO_DUAL_EMBODIMENT",
                      os.path.join(ROOT, "robot-resource", "yellowarm_orca_dual_u8_pantilt", "embodiment_pan_tilt.yaml"))
os.environ.setdefault("STUDIO_HAND_SYNERGY", "egodex_v2")  # human-derived hand
# counter top = 0.96 + rise: 1.25 m by default; user 2026-12-03: try 1.10 m (shoulder at 1.40 m) with --counter-top
os.environ["STUDIO_COUNTER_RISE"] = f"{args.counter_top - 0.96:.4f}"
sys.stdout.reconfigure(line_buffering=True)

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": args.headless, "width": 1600, "height": 900})

import isaacsim.core.experimental.utils.stage as stage_utils  # noqa: E402
import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.experimental.materials import RigidBodyMaterial  # noqa: E402
from isaacsim.core.experimental.objects import Cube, DomeLight  # noqa: E402
from isaacsim.core.experimental.prims import Articulation, GeomPrim, RigidPrim, XformPrim  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera  # noqa: E402
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdLux, UsdPhysics  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dual_orca_kin as K  # noqa: E402
import dual_orca_pick_plan as P  # noqa: E402
import dual_orca_rig as rig  # noqa: E402
import dual_orca_shop_plan as S  # noqa: E402
from embodiment import Embodiment  # noqa: E402

E = Embodiment()
KIN = K.Kin()
NAMES = E.action_space("joint_full")
PAN, TILT = "head_camera_pan_joint", "head_camera_tilt_joint"
ALL = NAMES + [PAN, TILT]
SIDES = K.SIDES
NCH = K.N_CHAIN
BLK = NCH + 1
TOP = P.TABLE_TOP  # --counter-top (1.25 by default)
assert abs(TOP - args.counter_top) < 1e-6, TOP
HZ = args.control_hz
DEC = max(1, round(args.physics_hz / HZ))
GROCERY = os.path.join(ROOT, "robot-resource", "grocery_props", "grocery_shop.usda")
LAYOUT = json.load(open(os.path.join(ROOT, "robot-resource", "grocery_props", "grocery_shop_layout.json")))
ROBOT_USD = str(E.path.parent / E.spec["usd"])
HEAD_VMAX = 0.55  # rad/s the pan / tilt servo may be commanded (it does 0.6)
PAN_LIM, TILT_LIM = (-1.745, 1.745), (-0.2618, 1.134)

# ---- the 8 item types (footprint x, y, height from the build script's meshes) ----
TYPES = {  # key: (zone-name words, footprint, height, mass kg)
    "coca_cola": (["coca", "coke", "coca cola"], (0.066, 0.066), 0.12, 0.38),
    "pepsi": (["pepsi"], (0.066, 0.066), 0.12, 0.38),
    "snack_box": (["snack", "snack box"], (0.104, 0.046), 0.15, 0.12),
    "milk_carton": (["milk", "milk carton"], (0.052, 0.040), 0.124, 0.25),
    "water_bottle": (["water", "bottle of water"], (0.064, 0.064), 0.194, 0.5),
    "brown_coffee": (["coffee", "brown coffee"], (0.052, 0.052), 0.094, 0.2),
    "yakult": (["yakult"], (0.046, 0.046), 0.075, 0.08),
    "lime_soda": (["lime soda", "soda"], (0.066, 0.066), 0.12, 0.38),
}
for key, (words, fp, h, m) in TYPES.items():  # plug into the planner as upright "cans"
    S.ITEMS[key] = {"shape": "can", "radius": float(np.mean(fp) / 2), "height": h, "mass": m, "close": 1.0,
                    "max_squeeze_nm": 7.0, "names": words}
    S.SIDE_Z[key] = max(0.05, h - 0.08) if h > 0.115 else (0.055 if h > 0.1 else 0.045)
# SHOP2_SIDE_Z=water_bottle=0.07 (2026-12-09): side grasp height (m above the counter) per item. The water bottle (19.4 cm,
# 0.5 kg) was held at 11.4 cm and tipped over before the hand closed (GUI, user), 0/9 headless. Default: unchanged.
for kv_ in [x for x in os.environ.get("SHOP2_SIDE_Z", "").split(",") if x]:
    k_, v_ = kv_.split("=")
    if k_ not in TYPES:
        raise SystemExit(f"SHOP2_SIDE_Z: unknown item {k_}")
    S.SIDE_Z[k_] = float(v_)
# SHOP2_PLACE_Y=0.34,0.31,0.28 (2026-12-09): set-down spots further onto the front counter (world y; the slab runs
# 0.19-0.57), tried first at x 0 before the usual ones (y 0.235-0.26, near the edge: user saw the snack set down at the
# edge, not the middle). Default: unchanged.
PLACE_Y = [float(x) for x in os.environ.get("SHOP2_PLACE_Y", "").split(",") if x]
# SHOP2_BOTTLE_HAND=water_bottle (user 2026-12-09, water tipped over as the hand closed): the side V with the thumb spread
# wider, the palm tilted a little down, and the fingers closing in order index -> little finger (the thumb with the index).
BOTTLE_HAND_KEYS = {k for k in os.environ.get("SHOP2_BOTTLE_HAND", "").split(",") if k}
# SHOP2_AVOID_ITEMS=1 (user 2026-12-09: "give the IK the other items so it does not knock them over"): the planner gets
# every other item within AVOID_RANGE of the target (footprint, yaw, height; shop2_reach.Reach.obstacles) and refuses a
# grasp / place whose arm or hand meshes come into one; the side grasp then tries a turned palm heading. Default off.
AVOID_ITEMS = os.environ.get("SHOP2_AVOID_ITEMS", "") == "1"
AVOID_RANGE = 0.40  # m from the target's centre
BOTTLE_THUMB_MCP_OPEN = float(os.environ.get("SHOP2_BOTTLE_THUMB_MCP", "-0.75"))  # open V: -0.574 (limit -0.79)
BOTTLE_PALM_DOWN = np.radians(float(os.environ.get("SHOP2_BOTTLE_PALM_DOWN_DEG", "15")))
BOTTLE_STAGGER = {"index": 0.0, "thumb": 0.0, "middle": 0.2, "ring": 0.4, "pinky": 0.6}
# user 2026-12-09 (water fell from a loose grasp): "the thumb tip and the index tip must touch, then it holds the bottle".
# Closed thumb + index fitted by FK (scratchpad pinch_fit.py: thumb dp tip 2.5 cm along the link, right hand) so the tips
# meet: 0.0 cm, against 3.8 cm with the side-can closed hand. The neck sits inside that ring.
BOTTLE_PINCH = {"thumb_mcp": -0.139, "thumb_abd": 0.286, "thumb_pip": 0.793, "thumb_dip": 0.485,
                "index_mcp": 0.606, "index_pip": 1.443, "index_abd": -0.102}
if not BOTTLE_HAND_KEYS <= set(TYPES):
    raise SystemExit("SHOP2_BOTTLE_HAND must name item types")
S.CAN_KEYS = tuple(S.CAN_KEYS) + tuple(TYPES)
# Shoulder (joint1): its range comes from embodiment_pan_tilt.yaml sim_overrides (2026-12-03: -45 deg back .. 225 deg
# forward and over the head, q = 0 = CAD Home, arm hanging). The old planner seeds were solved for the URDF range copied
# from the -Y robot (-352..-8 deg), so they are replaced by random starts inside the current limits.
SHOULDER = tuple(KIN.limits[KIN.chain("right")[0]])
_rng = np.random.default_rng(0)
_lo = np.array([KIN.limits[n][0] for n in KIN.chain("right")])
_hi = np.array([KIN.limits[n][1] for n in KIN.chain("right")])
P.SEEDS = [_lo + (_hi - _lo) * _rng.random(len(_lo)) for _ in range(60)]
# user 2026-12-02: grasp from above (human top grasp), not from the side. The planner's reach scan for it is much wider
# (dy 0.5-0.7, dx 0-0.5 ahead of the base) and the hand comes down between the items instead of sliding in beside them.
S.TOP_GRASP = set(TYPES)
for _k, (_w, _fp, _h, _m) in TYPES.items():
    S.TOP_Z[_k] = _h - 0.035  # grip 3.5 cm below the lid
K.set_side_hand(False, top=True)
# user 2026-12-02: like a person, the shoulder goes up / back and the elbow bends, so the forearm slopes DOWN to the item
# instead of lying flat over the counter (flat, it knocked the cartons and bottles in front of the target over). The
# top grasp tilts the fingers down by 45 deg: elbow 1.53-1.60 m, above every item top (planner scan, all reach cells).
K.DOWN_PITCH = np.radians(20.0)
# ready pose (start of the planner's reach): hand 0.35 m to the side, 0.35 m ahead, 1.40 m up. With the shoulder
# override and this point the IK picks a human-like arm (shoulder ~54 deg forward, elbow bent ~130 deg and out to the
# side at 1.42 m); the default point (0.40, 0.48, 1.47) put the arm nearly over the head (planner scan 2026-12-03).
P.READY_POS = np.array([0.35, 0.35, 1.40])
BUILD_CENTERS = {  # same slot centres as build_cluster_scene.py (cluster_centre = mean of its 6 items)
    k: np.mean(np.array(v)[:, :2], axis=0) for k, v in LAYOUT["clusters"].items()}
SLOT_NAMES = list(BUILD_CENTERS)  # the type that stood there by default names the slot
SLOT_C = [BUILD_CENTERS[k] for k in SLOT_NAMES]
SLOT_WING = ["left" if c[0] < 0 else "right" for c in SLOT_C]
# --layout row (user 2026-12-04): in the slot the robot picks from (one per wing, in reach from the stand) the 6 items
# stand in ONE row along the wing, on the column next to the bay. In the 2 x 3 grid the open hand sliding in swept the
# item beside the target in the outer column 2-2.5 cm (FK) and pushed it. A whole wing in single rows does not fit
# (4 types x 6 items, 1.62 m wing), so the other slots (never picked, distractors) keep the grid. World y of the row,
# 9 cm apart, between the neighbouring slots; the 4th one (0.06) is the reach target (0.42-0.55 m ahead of the stand).
ROW_SLOTS = ("milk_carton", "lime_soda")
ROW_Y = (-0.21, -0.12, -0.03, 0.06, 0.15, 0.24)

# ---------------------------------------------------------------- scene ----
os.makedirs(args.frames or ".", exist_ok=True) if args.frames else None
stage_utils.create_new_stage()
SimulationManager.set_physics_dt(1.0 / args.physics_hz)
stage = omni.usd.get_context().get_stage()
stage_utils.add_reference_to_stage(usd_path=GROCERY, path="/World/shop")
stage_utils.add_reference_to_stage(usd_path=ROBOT_USD, path="/World/robot")
rx = UsdGeom.Xformable(stage.GetPrimAtPath("/World/robot"))
rx.ClearXformOpOrder()
rx.AddTranslateOp().Set(Gf.Vec3d(0.0, -1.5, 0.0))
rig.apply_rig(stage, "/World/robot", E, self_collision=not args.no_self_collision)


def configure_arm_colliders():
    robot = stage.GetPrimAtPath("/World/robot")
    count = 0
    for link in list(Usd.PrimRange(robot)):
        side, _, number = link.GetName().partition("_yellowarm_link")
        if side not in SIDES or not number.isdecimal() or not link.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        # The importer instances each arm CAD subtree. Override its mesh in this stage only.
        collision = link.GetChild("cad_collision")
        if not collision:
            continue
        if collision.IsInstance():
            collision.SetInstanceable(False)
        for mesh in Usd.PrimRange(collision):
            if not mesh.IsA(UsdGeom.Mesh) or not mesh.HasAPI(UsdPhysics.CollisionAPI):
                continue
            approximation = UsdPhysics.MeshCollisionAPI(mesh).GetApproximationAttr()
            if approximation.Get() != UsdPhysics.Tokens.convexHull:
                continue
            if ARM_COLLISION == "sdf":
                PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(mesh).CreateSdfResolutionAttr(256)
            else:
                PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(mesh)
            approximation.Set(ARM_COLLISION)
            count += 1
    if not count:
        raise RuntimeError(f"SHOP2_ARM_COLLISION={ARM_COLLISION}: no arm hull meshes found")
    print(f"[rig] arm collision: {ARM_COLLISION} on {count} meshes", flush=True)


if ARM_COLLISION != "convexHull":
    configure_arm_colliders()


def filter_self_collision():
    """User 2026-12-02: the arms must not pass through the robot's body. PhysX self-collision is on (apply_rig), but
    inside one arm + hand the links overlap by design (tower / palm / forearm pushed each other, dual_orca_rig.py), so
    every pair within one side is filtered, and the shoulder links (link0, link1) are filtered against the body links
    they are mounted in. What stays: arm / hand vs body, head and the other arm."""
    links = [p for p in stage.Traverse() if p.GetPath().pathString.startswith("/World/robot") and p.HasAPI(UsdPhysics.RigidBodyAPI)]
    side_links = {sd: [p for p in links if p.GetName().startswith(sd + "_")] for sd in SIDES}
    body = [p for p in links if not any(p.GetName().startswith(sd + "_") for sd in SIDES)]
    for sd in SIDES:
        for p in side_links[sd]:
            others = [q.GetPath() for q in side_links[sd] if q != p]
            if any(t in p.GetName() for t in ("yellowarm_link0", "yellowarm_link1", "yellowarm_link2")):
                others += [q.GetPath() for q in body]
            UsdPhysics.FilteredPairsAPI.Apply(p).CreateFilteredPairsRel().SetTargets(others)
    print(f"[rig] self-collision on: {len(body)} body links vs {[len(v) for v in side_links.values()]} arm links "
          f"(pairs within an arm filtered)", flush=True)


if not args.no_self_collision:
    filter_self_collision()
DomeLight("/World/dome").set_intensities(700.0)
# user 2026-12-06: vary the light per episode (off by default: the dome at 700 as before)
LIGHT_RAND = os.environ.get("SHOP2_LIGHT_RAND", "0") == "1"
# user 2026-12-06: yellow light too: this share of the episodes gets a warm (yellow) dome and key light
LIGHT_WARM = float(os.environ.get("SHOP2_LIGHT_WARM", "0.35"))


def set_lighting(seed):
    """Dome brightness and colour, plus a key light from a random direction. Its own random stream, so the layout and
    the motion of a seed stay the same as without it."""
    r = np.random.default_rng(seed + 1_000_003)
    stage = omni.usd.get_context().get_stage()
    dome = UsdLux.LightAPI(stage.GetPrimAtPath("/World/dome"))
    d_int = float(np.exp(r.uniform(np.log(250.0), np.log(1400.0))))
    warm = bool(r.random() < LIGHT_WARM)
    d_k = float(r.uniform(2200.0, 3200.0) if warm else r.uniform(3200.0, 7500.0))
    dome.CreateIntensityAttr().Set(d_int)
    dome.CreateEnableColorTemperatureAttr().Set(True)
    dome.CreateColorTemperatureAttr().Set(d_k)
    key = UsdLux.DistantLight.Define(stage, "/World/key_light")
    k_int = 0.0 if r.random() < 0.25 else float(r.uniform(500.0, 3000.0))
    k_k, k_ang = float(r.uniform(2000.0, 3000.0) if warm else r.uniform(2700.0, 6500.0)), float(r.uniform(0.5, 8.0))
    el, az = float(r.uniform(25.0, 80.0)), float(r.uniform(0.0, 360.0))
    key.CreateIntensityAttr().Set(k_int)
    key.CreateAngleAttr().Set(k_ang)
    key.CreateEnableColorTemperatureAttr().Set(True)
    key.CreateColorTemperatureAttr().Set(k_k)
    # the light shines along its -Z: turn +Z up to the elevation, then round to the azimuth
    UsdGeom.XformCommonAPI(key.GetPrim()).SetRotate(Gf.Vec3f(0.0, 90.0 - el, az), UsdGeom.XformCommonAPI.RotationOrderXYZ)
    return {"warm": warm, "dome_intensity": round(d_int), "dome_kelvin": round(d_k), "key_intensity": round(k_int),
            "key_kelvin": round(k_k), "key_angle_deg": round(k_ang, 1), "key_elev_deg": round(el), "key_azim_deg": round(az)}



def box(path, centre, size, vis=False, rgb=(0.6, 0.6, 0.58)):
    Cube(path, sizes=1.0, translations=np.array(centre, float), scales=np.array(size, float))
    GeomPrim(path, apply_collision_apis=True)
    if not vis:
        UsdGeom.Imageable(stage.GetPrimAtPath(path)).MakeInvisible()
    else:
        UsdGeom.Gprim(stage.GetPrimAtPath(path)).CreateDisplayColorAttr([Gf.Vec3f(*rgb)])


if abs(TOP - 1.25) > 1e-6:  # the counter mesh is built with its top at 1.25 m (build_cluster_scene.py)
    _bc = UsdGeom.Xformable(stage.GetPrimAtPath("/World/shop/BarCounter"))
    _bc.AddTranslateOp(opSuffix="top").Set(Gf.Vec3d(0.0, 0.0, TOP - 1.25))
# the counter mesh has no collision: wings and the back slab as invisible boxes (top at 1.25 m)
BAY_HALF = LAYOUT["bay_m"] / 2
box("/World/col/wing_r", (BAY_HALF + 0.195, -0.24, TOP - 0.06), (0.39, 1.62, 0.12))
box("/World/col/wing_l", (-BAY_HALF - 0.195, -0.24, TOP - 0.06), (0.39, 1.62, 0.12))
box("/World/col/back", (0.0, 0.38, TOP - 0.06), (2 * BAY_HALF + 0.78, 0.38, 0.12))
# --layout half: the items not in the scene stand on a hidden shelf under the floor (no camera sees them)
PARK_X, PARK_Z = 3.0, -2.0
HALF_GAP = float(os.environ.get("SHOP2_HALF_GAP", "0.03"))  # extra gap between the kept items of a cluster, m
box("/World/col/parking", (PARK_X + 0.7, 0.2, PARK_Z - 0.05), (1.6, 0.6, 0.1))
# customer tray: a thin plate (top at TOP + 4 mm like the old tray) moved beside the picked cluster each episode
TRAY_SZ = (0.12, 0.12)
box("/World/tray/floor", (0, 0, TOP + 0.002), (TRAY_SZ[0], TRAY_SZ[1], 0.004), vis=True, rgb=(0.85, 0.85, 0.8))
tray_prim = XformPrim("/World/tray/floor")

ITEM_PATHS = [f"/World/shop/items/{k}_{i:02d}" for k in TYPES for i in range(6)]
ITEM_KEY = [k for k in TYPES for _ in range(6)]
for pth in ITEM_PATHS:  # pretend nothing: the items are rigid bodies already (references of the item USDs)
    assert stage.GetPrimAtPath(pth).IsValid(), pth
items = RigidPrim(ITEM_PATHS)
# SHOP2_ITEM_FRICTION=1.0: the item friction of dual_orca_shop_sim (shop v2, whose side grasp holds cans), combine
# "max" so the hand-item contact gets it. The item files carry 0.46 / 0.34 for cans (0.345 kg): the closed hand let them
# slide out while carrying (2026-12-05). Off by default: the approved runs used the files' values.
ITEM_FRICTION = os.environ.get("SHOP2_ITEM_FRICTION", "")
# SHOP2_SIDE_UPRIGHT=1 (user 2026-12-05): side grasp set-down in the middle of the counter, the item turned upright
# and lowered to contact before the hand opens (as the shop data). Off: the approved planned set-down.
SIDE_UPRIGHT = os.environ.get("SHOP2_SIDE_UPRIGHT", "0") == "1"
SIDE_LOW_FIRST = SIDE_UPRIGHT and os.environ.get("SHOP2_SIDE_LOW_FIRST", "1") == "1"
SIDE_LOW_Z = 0.04  # m: base of the held item over the counter where the turn upright starts
SIDE_SLIDE = SIDE_UPRIGHT and os.environ.get("SHOP2_SIDE_SLIDE", "0") == "1"  # slide sideways while lowering (did not help)
SIDE_LEAN_MAX = np.radians(float(os.environ.get("SHOP2_SIDE_LEAN_MAX_DEG", "15")))  # set-down: lean allowed near the counter
# SHOP2_SIDE_V=1 (user 2026-12-05): side grasp with the V open and its last joints straight (thumb dip, finger pip),
# pushed in until the item touches the V's corner, then closed. Off: the approved V (the can tipped 36 deg in the hand)
SIDE_V = os.environ.get("SHOP2_SIDE_V", "0") == "1"
SIDE_V_STRAIGHT = ("thumb_dip", "index_pip", "middle_pip", "ring_pip", "pinky_pip")
SIDE_V_EXTRA = float(os.environ.get("SHOP2_SIDE_V_EXTRA", "0.01"))  # m past the computed touch
SIDE_V_TOUCH = 0.004  # m the item moves: it is in the corner
# SHOP2_CLOSE_ON_TOUCH=1 (user 2026-12-09: "close the hand as soon as it touches the item, it keeps pushing it away and
# the water bottle falls"): the V stops sliding in as soon as any hand joint body (FK) comes within CLOSE_TOUCH_GAP of
# the item's side or the item moves 2 mm, with no push past the touch, and the hand closes at once (CLOSE_FAST_STEPS
# control steps instead of 20). Default off.
CLOSE_ON_TOUCH = os.environ.get("SHOP2_CLOSE_ON_TOUCH", "") == "1"
CLOSE_TOUCH_GAP = 0.004  # m
CLOSE_FAST_STEPS = 5
SIDE_V_CLOSED_STRAIGHT = os.environ.get("SHOP2_SIDE_V_CLOSED_STRAIGHT", "0") == "1"
if ITEM_FRICTION:
    _ipm = RigidBodyMaterial("/World/PhysicsMaterials/items_grip")
    _ipm.set_friction_coefficients(static_frictions=[float(ITEM_FRICTION)], dynamic_frictions=[float(ITEM_FRICTION)])
    _ipm.set_combine_modes(frictions="max")
    GeomPrim([f"{pth}/Collider" for pth in ITEM_PATHS]).apply_physics_materials(_ipm)

# SHOP2_PLAN_MEASURED=1 (user 2026-12-08, augmentation step 1): the reach expert plans the grasp from the item's pose
# MEASURED after the reset settled, not from the layout it was put at (with position noise the two differ). Off: the
# approved run (planned from the layout).
PLAN_MEASURED = os.environ.get("SHOP2_PLAN_MEASURED", "0") == "1"
PLAN_MEASURED_TILT_MAX = 10.0  # deg: an item leaning more than this after the reset is not grasped (episode dropped)
# SHOP2_GRASP_BY_WIDTH=1 (user 2026-12-08, augmentation step 3): side grasp object point moved along the palm normal
# by (item radius - SHOP2_GRASP_R_REF), so the palm stays as far from the item SURFACE as for the reference can, thin or
# thick. Radius from the item's collision shape (the physics was fitted to the render), else TYPES. Off: one fixed point.
GRASP_BY_WIDTH = os.environ.get("SHOP2_GRASP_BY_WIDTH", "0") == "1"
GRASP_R_REF = float(os.environ.get("SHOP2_GRASP_R_REF", "0.033"))  # m: the 6.6 cm cans the approved grasp was set on
GRASP_R_SHIFT_MAX = 0.015  # m: largest shift of the object point either way
OFF_BASE = tuple(K.GRASP_OBJ_OFFSET)  # the synergy's object point in the grasp frame (y: palm normal, toward the item)


def collider_radii():
    """Item type -> footprint radius (m) of its collision shape, in the item's frame (yaw does not matter): half the
    mean of its x / y extent, times the item's world scale. Falls back to the TYPES footprint."""
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render,
                                                       UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide],
                              useExtentsHint=False)
    out = {}
    for key in TYPES:
        pth = ITEM_PATHS[ITEM_KEY.index(key)]
        r_types = float(np.mean(TYPES[key][1]) / 2)
        try:
            item_prim, col = stage.GetPrimAtPath(pth), stage.GetPrimAtPath(pth + "/Collider")
            if not col.IsValid():
                raise ValueError("no Collider prim")
            sz = cache.ComputeRelativeBound(col, item_prim).ComputeAlignedRange().GetSize()
            sc = Gf.Transform(UsdGeom.Xformable(item_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).GetScale()
            r = 0.25 * (sz[0] * sc[0] + sz[1] * sc[1])
            if not 0.01 < r < 0.1:
                raise ValueError(f"radius {r:.4f} m")
        except Exception as e:  # noqa: BLE001
            print(f"[width] {key}: collider size not read ({e}); TYPES footprint {100 * r_types:.2f} cm", flush=True)
            r = r_types
        out[key] = float(r)
    return out


ITEM_R = collider_radii() if GRASP_BY_WIDTH else {k: float(np.mean(v[1]) / 2) for k, v in TYPES.items()}
if GRASP_BY_WIDTH:
    print("[width] item radius cm (collider / TYPES), side-grasp shift: " + ", ".join(
        f"{k} {100 * r:.2f}/{50 * np.mean(TYPES[k][1]):.2f} {100 * np.clip(r - GRASP_R_REF, -GRASP_R_SHIFT_MAX, GRASP_R_SHIFT_MAX):+.1f}"
        for k, r in ITEM_R.items()), flush=True)


def side_offset(key):
    """Side grasp object point for this item (GRASP_BY_WIDTH), else the synergy's own."""
    if not GRASP_BY_WIDTH:
        return OFF_BASE
    d = float(np.clip(ITEM_R[key] - GRASP_R_REF, -GRASP_R_SHIFT_MAX, GRASP_R_SHIFT_MAX))
    return (OFF_BASE[0], OFF_BASE[1] + d, OFF_BASE[2])

def watch_item_contacts(target):
    from omni.physx import get_physx_simulation_interface
    from omni.physx.bindings._physx import ContactEventType
    from pxr import PhysicsSchemaTools

    watched = {pth for pth, key in zip(ITEM_PATHS, ITEM_KEY) if not target or key == target}
    for pth in watched:
        PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(pth)).CreateThresholdAttr(0.0)

    def on_contact(headers, data):
        path = PhysicsSchemaTools.intToSdfPath
        for header in headers:
            if header.type == ContactEventType.CONTACT_LOST or not header.num_contact_data:
                continue
            actors = (str(path(header.actor0)), str(path(header.actor1)))
            if watched.isdisjoint(actors):
                continue
            colliders = (str(path(header.collider0)), str(path(header.collider1)))
            start = header.contact_data_offset
            points = data[start:start + header.num_contact_data]
            impulse = max(float(np.linalg.norm(point.impulse)) for point in points)
            pair = tuple(sorted(colliders))
            previous = CONTACT_PAIRS.get(pair)
            if previous is None or impulse > previous[0]:
                CONTACT_PAIRS[pair] = (impulse, min(point.separation for point in points), actors, colliders)

    return get_physx_simulation_interface().subscribe_contact_report_events(on_contact)


CONTACT_PAIRS = {}


def report_item_contacts(phase, seen=None):
    for pair, (impulse, separation, actors, colliders) in sorted(
            CONTACT_PAIRS.items(), key=lambda entry: entry[1][0], reverse=True):
        if seen is not None:
            if pair in seen:
                continue
            seen.add(pair)
        print(f"[contact] {phase}: {actors[0]} <-> {actors[1]}; "
              f"{colliders[0]} <-> {colliders[1]}; impulse={impulse:.4g} N*s, "
              f"separation={1000 * separation:.2f} mm", flush=True)
    CONTACT_PAIRS.clear()


contact_subscription = (
    watch_item_contacts(args.target) if args.still_check else
    watch_item_contacts("yakult") if args.agent_url and args.yakult_contacts else None
)
art_prim = rig.find_articulation_root(stage, "/World/robot")
omni.timeline.get_timeline_interface().play()
simulation_app.update()
art = Articulation(art_prim.GetPath().pathString)
dof = list(art.dof_names)
order = [dof.index(nm) for nm in ALL]
ndof = len(dof)
HOME = dict(zip(NAMES, E.home(NAMES)))
tgt = np.array([HOME.get(n, 0.0) for n in ALL])
lo_all, hi_all = E.lower_upper(NAMES)
if args.arm_kp > 0:
    import warp as wp

    kp, kd = art.get_dof_gains()
    kpn, kdn = kp.numpy(), kd.numpy()
    for i, n in enumerate(dof):
        if rig.is_arm(n):
            kpn[0, i], kdn[0, i] = args.arm_kp, args.arm_kd
    art.set_dof_gains(wp.array(kpn, dtype=wp.float32, device=kp.device), wp.array(kdn, dtype=wp.float32, device=kd.device))
FINGERS = {sd: [f"{sd}_{j}" for j in K.HAND if j != "wrist"] for sd in SIDES}
HAND_TMAX = float(E.overrides.get("hand_max_torque_nm", rig.HAND_FMAX))
idx = {n: i for i, n in enumerate(ALL)}


def look_at_quat(eye, tgt_):
    m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*tgt_), Gf.Vec3d(0, 0, 1)).GetInverse().ExtractRotationQuat()
    return np.array([m.GetReal(), *m.GetImaginary()])


def make_cam(path, pos, tgt_, fov, res):
    cam = RtxCamera(path, translations=np.array(pos, float), orientations=look_at_quat(pos, tgt_))
    c = UsdGeom.Camera(stage.GetPrimAtPath(path))
    ap = c.GetHorizontalApertureAttr().Get()
    c.GetVerticalApertureAttr().Set(ap)
    c.GetFocalLengthAttr().Set(float(ap / (2 * np.tan(np.deg2rad(fov) / 2))))
    c.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 100.0))
    return CameraSensor(cam, resolution=(res, res), annotators=["rgb"])


def head_pose():
    prim = next(p for p in stage.Traverse() if p.GetName() == "head_camera_link" and p.GetPath().pathString.startswith("/World/robot"))
    M = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
    fwd = np.array(M.TransformDir(Gf.Vec3d(1, 0, 0)), float)
    return np.array(M.ExtractTranslation(), float), fwd / np.linalg.norm(fwd)


eye0, fwd0 = head_pose()
HEAD_REL = eye0 - np.array([0.0, -1.5, 0.0])  # lens at pan 0 / tilt 0 relative to the robot base (the pan axis is near it)
head_cam = None if args.no_img else make_cam("/World/head_cam", eye0, eye0 + fwd0, 49.5, args.img_size)
dbg_cam = make_cam("/World/dbg_cam", (0.0, 2.2, 2.3), (0.0, -0.3, 1.1), 50.0, 640) if args.frames else None
if not args.headless:
    try:
        from isaacsim.core.rendering_manager import ViewportManager

        ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=[2.4, 2.6, 2.5], target=[0.0, -0.5, 1.1])
    except Exception as e:  # noqa: BLE001
        print("viewport camera not set:", repr(e))

BASE = np.zeros(3)  # robot base in the world (episode)
ROOT_OFF = art.get_world_poses()[0].numpy()[0] - np.array([0.0, -1.5, 0.0])  # articulation root vs the /World/robot origin


def q_full():
    return art.get_dof_positions().numpy()[0][order].astype(np.float64)


def send(q, teleport=False):
    full = np.zeros(ndof)
    full[order] = q
    if teleport:
        art.set_dof_positions(full)
        art.set_dof_velocities(np.zeros_like(full))
    art.set_dof_position_targets(full)


def place_robot(xy):
    global BASE
    BASE = np.array([xy[0], xy[1], 0.0])
    p, q = art.get_world_poses()
    art.set_world_poses(positions=np.array([BASE + ROOT_OFF]), orientations=q.numpy())


def syn_to_full(a14, base):
    q = base.copy()
    for k, s in enumerate(SIDES):
        a = a14[BLK * k: BLK * k + BLK]
        for j, n in enumerate(KIN.chain(s)):
            q[idx[n]] = a[j]
        for n, v in K.grasp_pose(a[NCH], s).items():
            q[idx[n]] = v
    q[:len(NAMES)] = np.clip(q[:len(NAMES)], lo_all, hi_all)
    return q


def read_state():
    q = q_full()
    out = []
    for s in SIDES:
        out += [q[idx[n]] for n in KIN.chain(s)] + [K.grasp_closure({n: q[i] for n, i in idx.items() if i < len(NAMES)}, s)]
    return np.array(out, np.float32), q.astype(np.float32)


# ---------------------------------------------------------------- head ----
def aim_angles(point):
    """pan (positive left) and tilt (positive down) that put the head camera axis on a world point."""
    d = np.asarray(point, float) - (BASE + HEAD_REL)
    pan = float(np.arctan2(-d[0], d[1]))
    tilt = float(np.arctan2(-d[2], np.hypot(d[0], d[1])))
    return float(np.clip(pan, *PAN_LIM)), float(np.clip(tilt, *TILT_LIM))


# ---------------------------------------------------------------- recording / stepping ----
REC = {"on": False}
LOG = {"t": 0, "frames": 0}


def grab_head():
    if head_cam is None:
        return np.zeros((args.img_size, args.img_size, 3), np.uint8)
    d, _ = head_cam.get_data("rgb")
    return np.zeros((args.img_size, args.img_size, 3), np.uint8) if d is None else np.ascontiguousarray(d.numpy()[..., :3].astype(np.uint8))


def control_step(arm14=None, pan=None, tilt=None, *, grip=None):
    """One 25 Hz control step. arm14: synergy action (both arms), pan / tilt: head targets (rate limited)."""
    global tgt
    if arm14 is not None:
        tgt = syn_to_full(np.asarray(arm14, float), tgt)
    for nm, want, lim in ((PAN, pan, PAN_LIM), (TILT, tilt, TILT_LIM)):
        if want is not None:
            w = float(np.clip(want, *lim))
            cur = tgt[idx[nm]]
            tgt[idx[nm]] = cur + float(np.clip(w - cur, -HEAD_VMAX / HZ, HEAD_VMAX / HZ))
    send(tgt)
    eye, fwd = head_pose()
    if head_cam is not None:
        XformPrim("/World/head_cam").set_world_poses(positions=np.array([eye]), orientations=np.array([look_at_quat(eye, eye + fwd)]))
    if REC["on"]:
        st, sf = read_state()
        img = grab_head()
        REC["state"].append(st)
        REC["state_full"].append(sf)
        REC["action_full"].append(tgt.astype(np.float32))
        REC["camera1"].append(img)
        REC["action"].append(np.asarray(arm14 if arm14 is not None else REC["last_a"], np.float32))
    if arm14 is not None:
        REC["last_a"] = arm14
    for _ in range(DEC):
        simulation_app.update()
    if args.slow > 0:
        time.sleep(args.slow)
    LOG["t"] += 1
    if args.frames and LOG["t"] % 4 == 0:
        from PIL import Image

        d, _ = dbg_cam.get_data("rgb")
        row = [d.numpy()[..., :3].astype(np.uint8)] if d is not None else []
        if head_cam is not None:
            row.append(grab_head()[::2 + 0, ::2 + 0][:640, :640] if False else np.array(Image.fromarray(grab_head()).resize((640, 640))))
        if row:
            Image.fromarray(np.concatenate(row, 1)).save(os.path.join(args.frames, f"f{LOG['frames']:04d}.png"))
            LOG["frames"] += 1


def jt14(a0, a1, hz, min_s=1.0):
    """min-jerk move of the 14-D arm action (both arms, joints + grasp); duration from the real joint speed limits."""
    d = np.abs(np.asarray(a1, float) - np.asarray(a0, float))
    v = np.r_[P.V_ARM, 1.0, P.V_ARM, 1.0]
    T = max(min_s, 1.4 * float(np.max(d / v)))
    n = max(2, int(round(T * hz)))
    s_ = np.linspace(0, 1, n + 1)[1:]
    s_ = 10 * s_ ** 3 - 15 * s_ ** 4 + 6 * s_ ** 5
    return [a0 + (a1 - a0) * si for si in s_]


def hold(arm14, n=1, pan=None, tilt=None):
    for _ in range(n):
        control_step(arm14, pan, tilt)


# ---------------------------------------------------------------- layout / planning ----
def shuffle_layout(rng):
    """slot -> item type (a permutation of the 8 types over the 8 wing slots) and the item poses."""
    perm = rng.permutation(len(TYPES))
    types = list(TYPES)
    slot_type = {s: types[perm[s]] for s in range(len(SLOT_C))}  # slot index -> type
    pos = np.zeros((len(ITEM_PATHS), 3))
    yaw = np.zeros(len(ITEM_PATHS))
    for s, key in slot_type.items():
        dxy = SLOT_C[s] - BUILD_CENTERS[key]  # shift the cluster from where the build script put that type
        base_pts = np.array(LAYOUT["clusters"][key])
        row = args.layout == "row" and SLOT_NAMES[s] in ROW_SLOTS
        x_in = float(np.mean(sorted(base_pts[:, 0] + dxy[0], key=abs)[:3]))  # the cluster's column next to the bay
        for i in range(6):
            n = ITEM_KEY.index(key) + i
            if row:
                pos[n] = [x_in, ROW_Y[i], TOP + 0.001]
            else:
                pos[n] = [base_pts[i][0] + dxy[0], base_pts[i][1] + dxy[1], TOP + 0.001]
            if args.layout == "half" and abs(pos[n][0]) > abs(x_in) + 0.03:  # the outer column: parked
                pos[n] = [PARK_X + 0.12 * (n % 12), 0.12 * (n // 12), PARK_Z + 0.001]
            yaw[n] = np.deg2rad(base_pts[i][2])
        kept = sorted((n for n in range(ITEM_KEY.index(key), ITEM_KEY.index(key) + 6) if pos[n][2] > 0),
                      key=lambda n: pos[n][1])
        if args.layout == "half" and 0.42 <= pos[kept[0]][1] - STAND[1] <= 0.55:
            # the cluster the robot picks from: the item right behind the front one moves back (the fingers of a
            # side grasp reach past the front item and swept it). Not the last item: moved too, it pressed into the
            # next cluster (3.4 cm from a can, items overlapping, the shelf jumped). Not the cluster in front: its
            # back item went into the wrist's way.
            pos[kept[1]][1] += HALF_GAP
    return slot_type, pos, yaw


def set_items(pos, yaw):
    q = np.stack([np.cos(yaw / 2), np.zeros_like(yaw), np.zeros_like(yaw), np.sin(yaw / 2)], 1)
    items.set_world_poses(positions=pos, orientations=q)
    items.set_velocities(np.zeros((len(pos), 3)), np.zeros((len(pos), 3)))


def item_state(n):
    """(z above the counter top cm, tilt deg) of item n, for the expert logs."""
    p_, q_ = item_positions()
    tl = float(np.degrees(np.arccos(np.clip(1.0 - 2.0 * (q_[n, 1] ** 2 + q_[n, 2] ** 2), -1.0, 1.0))))
    return round(100 * (float(p_[n, 2]) - TOP), 1), round(tl)


def item_positions():
    p, q = items.get_world_poses()
    return p.numpy(), q.numpy()


# user 2026-12-02: the robot does not move; it stands at the centre of the C (where the diagonals of its outline cross):
# counter outline x -1.04..1.04, y -1.05..0.57. From here the hanging arms clear both wings and the back slab, and the
# straight hang -> ready joint move does not touch the counter (FK check, both arms).
STAND = np.array([0.0, (-1.05 + 0.57) / 2 - 0.20])  # user: 20 cm further back (the arm hit the robot's own body)


def sample_stand(item_xy, side, rng, all_pos=None):
    return STAND.copy()


def tray_candidates(item_rel, side, rng, stand=None, all_pos=None):
    """Customer tray on the wing just in front of the picked cluster (planner scan 2026-12-02 with the back shoulder
    window: trays 0.85 m to the side, 0.30-0.40 m ahead close the plan; the back slab is out of reach). The plate must
    lie on the wing and clear every item."""
    sgn = 1.0 if side == "right" else -1.0
    st = stand if stand is not None else np.zeros(2)
    out = []
    for tx in (0.85, 0.88, 0.82):
        for ty in (0.30, 0.33, 0.27):
            w = np.array([st[0] + sgn * tx, st[1] + ty])
            if not (BAY_HALF + 0.07 <= abs(w[0]) <= BAY_HALF + 0.39 - 0.07):
                continue
            if all_pos is not None and np.any(np.linalg.norm(all_pos[:, :2] - w, axis=1) < 0.06 + 0.035 + 0.015):
                continue
            out.append(np.array([sgn * tx, ty, TOP]))
    return out


def plan_for(item_world, side, rng, all_pos=None):
    """pick a stand + tray spot for which the planner finds a complete expert plan. Returns (plan, stand, tray_world)."""
    for _ in range(1):
        stand = sample_stand(item_world[:2], side, rng, all_pos)
        if stand is None:
            continue
        rel = np.array([item_world[0] - stand[0], item_world[1] - stand[1], TOP])
        for tray in tray_candidates(rel, side, rng, stand, all_pos):
            S.TRAY = tray
            plan, why = S.plan_episode(rel, ITEM_NOW[0], HZ)
            if args.debug:
                print("[plan]", np.round(stand, 2), "tray", np.round(tray[:2], 2), plan is not None, why, flush=True)
            if plan is not None:
                return plan, stand, tray + np.array([stand[0], stand[1], 0.0])
    return None, None, None


ITEM_NOW = [None]


def a14(side, q8, g, idle):
    a = np.empty(2 * BLK)
    for sd in SIDES:
        sl = slice(0, BLK) if sd == "left" else slice(BLK, 2 * BLK)
        a[sl] = np.r_[q8, g] if sd == side else idle[sd]
    return a


def aim_item(pos):
    return aim_angles(pos + np.array([0.0, 0.0, 0.06]))


# ---------------------------------------------------------------- one episode ----
def counter_hit(side, q, stand, margin=0.04):
    """True when the palm, fingertips, wrist or elbow of `side` at arm joints q is inside the counter (robot frame ->
    world with the stand). Counter: two wings |x| in [BAY_HALF, BAY_HALF + 0.39] and the back slab y >= 0.19, top 1.25."""
    d = dict(HOME)
    d.update(dict(zip(KIN.chain(side), q)))
    W = KIN.fk(d)
    for k, M in W.items():
        if not k.startswith(side + "_") or not any(t in k for t in ("palm", "link4", "link5", "tower", "_ip", "_dp")):
            continue
        x, y, z = M[:3, 3] + np.array([stand[0], stand[1], 0.0])
        if z > TOP + margin:
            continue
        on_wing = BAY_HALF - margin < abs(x) < BAY_HALF + 0.39 + margin and -1.05 - margin < y < 0.57 + margin
        on_back = abs(x) < BAY_HALF + 0.39 + margin and 0.19 - margin < y < 0.57 + margin
        if on_wing or on_back:
            return True
    return False


def _leg(side, q_from, q_to, stand, hz):
    """one joint-space leg: straight, else elbow / forearm first, then the shoulder. None when every order hits."""
    q_from, q_to = np.asarray(q_from, float), np.asarray(q_to, float)
    for groups in ([list(range(NCH))], [[2, 3, 4, 5], [0, 1]], [[0, 2, 3, 4, 5], [1]], [[3], [0, 2, 4, 5], [1]]):
        path, q = [], q_from.copy()
        for g in groups:
            q1 = q.copy()
            q1[g] = q_to[g]
            path += P.joint_traj(q, q1, hz, min_s=0.8)
            q = q1
        if not any(counter_hit(side, qq, stand) for qq in path[::2]):
            return path
    return None


# user 2026-12-02/03: like a person reaching, the shoulder first goes BACK while the elbow bends (hand up beside the
# chest, fingers forward), then the hand goes forward to the item. Joint values from an FK search: shoulder 17 deg back,
# upper arm turned so the elbow bends forward, elbow ~120 deg: palm ~0.37 m ahead of the shoulder at ~1.15 m.
COCKED = np.array([-0.3, 0.3, 1.57, -2.1, -1.57, 0.0])


def arm_path(side, q_from, q_to, stand, hz):
    """hang -> cocked -> q_to (or the reverse when q_from is the cocked side of the move). Each leg is a joint move;
    when one would put the hand through the counter the elbow / forearm joints go first (_leg)."""
    q_from, q_to = np.asarray(q_from, float), np.asarray(q_to, float)
    via = COCKED.copy()
    a = _leg(side, q_from, via, stand, hz)
    b = _leg(side, via, q_to, stand, hz) if a is not None else None
    if a is not None and b is not None:
        return a + b
    leg = _leg(side, q_from, q_to, stand, hz)
    if leg is not None:
        print(f"[arm] {side}: no path through the cocked pose; direct move", flush=True)
        return leg
    print(f"[arm] no collision-free path for the {side} arm; straight joint move", flush=True)
    return P.joint_traj(q_from, q_to, hz, min_s=1.0)


# user 2026-12-04: the data carries both grasps of an item, so the task text names the one in the episode (the policy
# copies the demonstrations; without the words the two grasps of one item are an unlabelled choice)
GRASP_WORDS = {"side": ", grasp it from the side", "top": ", grasp it from the top"}
PLACE_OK_M = 0.05  # reach --record: kept if the item stands within this of the place spot ...
OTHERS_OK_M = 0.02  # ... and no other item moved more than this


def run_episode(seed):
    rng = np.random.default_rng(seed)
    slot_type, pos, yaw = shuffle_layout(rng)
    # the arm can only start (hanging, beside the cabinet) and reach from OUTSIDE the bay: targets stand in the two
    # front slots (y = -0.85); the rear clusters stay as distractors (reach / clearance analysis 2026-12-02)
    # from the middle of the C only the rear cluster of each wing is in reach (y 0.35): the shuffle puts every type there
    def reachable(s_):  # the slot holds an inner-row item 0.42-0.62 m ahead of the fixed stand
        ids_ = [ITEM_KEY.index(slot_type[s_]) + i for i in range(6)]
        inn = sorted(ids_, key=lambda n: abs(pos[n, 0]))[:3]
        return any(0.42 <= pos[n, 1] - STAND[1] <= 0.55 for n in inn)
    allslots = [s_ for s_ in slot_type if reachable(s_)]
    if args.target in TYPES:
        key = args.target
        slot = next(s for s, k in slot_type.items() if k == key)
        if slot not in allslots:
            return None, "forced target out of reach from the stand"
    else:
        slot = int(rng.choice(allslots))
        key = slot_type[slot]
    ITEM_NOW[0] = key
    side = SLOT_WING[slot]  # right wing items: the right arm
    ids = [ITEM_KEY.index(key) + i for i in range(6)]
    inner = sorted(ids, key=lambda n: abs(pos[n, 0]))[:3]  # the row next to the bay
    ahead = [n for n in inner if 0.42 <= pos[n, 1] - STAND[1] <= 0.55]  # reach from the fixed stand (planner scan)
    # the cluster's item nearest the robot: the hand goes forward to it without passing over the others
    inner = sorted(ahead, key=lambda n: pos[n, 1])[:1] or sorted(inner, key=lambda n: abs(pos[n, 1] - STAND[1] - 0.48))[:1]
    n_t = int(rng.choice(inner))
    item_world = pos[n_t].copy()
    ITEM_NOW[0] = key
    plan, stand, tray_w = plan_for(item_world, side, rng, pos)
    if plan is None:
        return None, "no plan"
    # zone prompt: which types stand on which wing in THIS episode
    zones = {w: [slot_type[s] for s in slot_type if SLOT_WING[s] == w] for w in ("left", "right")}
    nice = lambda ks: ", ".join(TYPES[k][0][0] for k in ks)  # noqa: E731
    request = "hand me the " + TYPES[key][0][int(rng.integers(len(TYPES[key][0])))] +         GRASP_WORDS[plan.get("grasp_mode", "top")]
    task = f"zones: left wing has {nice(zones['left'])}; right wing has {nice(zones['right'])}. {request}"
    print(f"[ep {seed}] {task} | stand {np.round(stand, 2)} side {side} item {key}#{n_t}", flush=True)
    # reset
    set_items(pos, yaw)
    place_robot(stand)
    if dbg_cam is not None:  # outside camera close to the target, from the bay side
        sg = 1.0 if side == "right" else -1.0
        eye_ = item_world + np.array([-0.35 * sg, -0.25, 0.75])
        XformPrim("/World/dbg_cam").set_world_poses(positions=np.array([eye_]),
                                                    orientations=np.array([look_at_quat(eye_, item_world + [0.0, 0.0, 0.0])]))
    tray_prim.set_world_poses(positions=np.array([[tray_w[0], tray_w[1], TOP + 0.002]]))
    tgt[:] = [HOME.get(n, 0.0) for n in ALL]
    send(tgt, teleport=True)
    for _ in range(30):
        simulation_app.update()
    set_items(pos, yaw)
    for _ in range(40):  # items settle on the counter
        simulation_app.update()
    start_p, _ = item_positions()
    if args.debug:
        bad = [(ITEM_PATHS[n].split("/")[-1], np.round(start_p[n], 2).tolist(), np.round(pos[n], 3).tolist())
               for n in range(len(ITEM_PATHS)) if abs(start_p[n][2] - TOP) > 0.05]
        print("[dbg] items off the counter after settling:", bad, flush=True)
        _ai = [idx[n] for sd in SIDES for n in KIN.chain(sd)]
        print("[dbg] hanging: max arm joint error", round(float(np.abs(tgt[_ai] - q_full()[_ai]).max()), 3),
              "(self-collision pushing the arm if large)", flush=True)
    REC.update({"on": bool(args.record), "state": [], "state_full": [], "action": [], "action_full": [], "camera1": [],
                "last_a": np.zeros(2 * BLK)})
    hang = {sd: np.array([HOME[n] for n in KIN.chain(sd)]) for sd in SIDES}
    idle = {sd: np.r_[hang[sd], 0.0] for sd in SIDES}  # the arm that does not work keeps hanging
    # ---- 1. look first: sweep the wings with the head, arms hanging ----
    wings = {"left": np.array([-BAY_HALF - 0.15, -0.15, 1.35]), "right": np.array([BAY_HALF + 0.15, -0.15, 1.35])}
    first = "left" if rng.random() < 0.5 else "right"
    order_ = ["customer", first, "left" if first == "right" else "right"]
    cust = BASE + np.array([0.0, 1.8, 0.0]) + np.array([0, 0, 1.55])
    waypoints = [aim_angles(cust)] + [aim_angles(wings[w]) for w in order_[1:]]
    # the robot "finds" the item at the wing that holds it: the sweep ends there, then locks onto the item
    if order_[-1] != side:
        waypoints.append(aim_angles(wings[side]))
    waypoints.append(aim_item(item_world))
    for aim in waypoints:
        for _ in range(600):
            control_step(None, aim[0], aim[1])
            if abs(tgt[idx[PAN]] - aim[0]) < 0.01 and abs(tgt[idx[TILT]] - aim[1]) < 0.01:
                break
        for _ in range(int(0.4 * HZ)):  # a short look at each place
            control_step(None, aim[0], aim[1])
    pan_t, tilt_t = waypoints[-1]
    # ---- 2. arms home -> ready ----
    ready = {sd: S.ready_pose(sd) for sd in SIDES}
    up_path = arm_path(side, hang[side], ready[side], stand, HZ)
    for q in up_path:
        control_step(a14(side, q, 0.0, idle), pan_t, tilt_t)
    if args.debug:
        _p = art.get_world_poses()[0].numpy()[0]
        pr = next((x for x in stage.Traverse() if x.GetName() == "right_palm" and x.GetPath().pathString.startswith("/World/robot")), None)
        _w = np.array(UsdGeom.Xformable(pr).ComputeLocalToWorldTransform(0).ExtractTranslation()) if pr else None
        _pp = KIN.palm("right", dict(zip(KIN.chain("right"), q_full()[[idx[n] for n in KIN.chain("right")]])))[0]
        print("[dbg] stand", np.round(stand, 3), "root", np.round(_p, 3), "palm world", None if _w is None else np.round(_w, 3),
              "palm kin+stand", np.round(_pp + [stand[0], stand[1], 0], 3), "item", np.round(item_world, 3),
              "grasp pt world", np.round(plan["grasp_point"] + [stand[0], stand[1], 0], 3), flush=True)
    robot_watch = {"z0": float(item_positions()[0][n_t][2]), "lift": 0.0, "peak": 0.0}
    hand_idx = [idx[n] for n in FINGERS[side]]

    def sq():
        err = np.abs(tgt[hand_idx] - q_full()[hand_idx])
        return float(np.minimum(rig.HAND_KP * err, HAND_TMAX).sum())

    def step(q8, g):
        control_step(a14(side, q8, g, idle), pan_t, tilt_t)
        z = float(item_positions()[0][n_t][2])
        robot_watch["lift"] = max(robot_watch["lift"], z - robot_watch["z0"])
        if z - robot_watch["z0"] > 0.02:
            robot_watch["peak"] = max(robot_watch["peak"], sq())

    def mark(tag):
        if args.debug:
            pp = item_positions()[0]
            print(f"[mark] {tag}: item {np.round(pp[n_t], 3).tolist()} tray {np.round(tray_w[:2], 3).tolist()} squeeze {sq():.2f} "
                  f"max other z-dev {float(np.abs(pp[:, 2] - TOP).max()):.2f}", flush=True)

    last = {"q": np.asarray(ready[side])}
    gp = 0.0
    for q in plan["transit"]:
        step(q, gp)
        last["q"] = q
    for _ in range(4):
        step(last["q"], gp)
    for q in plan["down"]:
        step(q, gp)
        last["q"] = q
    gc = 1.0
    for i in range(1, 16):
        step(last["q"], gp + (gc - gp) * i / 15)
    for _ in range(8):
        step(last["q"], gc)
    mark("closed")
    if args.debug:
        pr = next((x for x in stage.Traverse() if x.GetName() == f"{side}_palm" and x.GetPath().pathString.startswith("/World/robot")), None)
        names_ = KIN.chain(side)
        pk, _Rk = KIN.palm(side, dict(zip(names_, q_full()[[idx[n] for n in names_]])))
        tipn = [x.GetName() for x in stage.Traverse() if x.GetPath().pathString.startswith("/World/robot") and f"{side}_" in x.GetName()
                and any(t in x.GetName() for t in ("thumb_dp", "index_dp", "middle_dp"))][:6]
        wp = {}
        for x in stage.Traverse():
            if x.GetName() in tipn and x.GetPath().pathString.startswith("/World/robot") and x.GetName() not in wp:
                wp[x.GetName()] = np.round(np.array(UsdGeom.Xformable(x).ComputeLocalToWorldTransform(0).ExtractTranslation()), 3).tolist()
        print("[dbg] at close: item", np.round(item_world, 3).tolist(), "grasp pt (planned)", np.round(plan["grasp_point"] + [stand[0], stand[1], 0], 3).tolist(),
              "palm kin (measured q)", np.round(pk + [stand[0], stand[1], 0], 3).tolist(), "fingertips", wp, flush=True)
        _qa = q_full()[[idx[n] for n in names_]]
        print("[dbg] arm joint err (target - measured):", np.round(tgt[[idx[n] for n in names_]] - _qa, 3).tolist(), flush=True)
    for q in plan["up"]:
        step(q, gc)
        last["q"] = q
    for _ in range(5):
        step(last["q"], gc)
    if robot_watch["lift"] < 0.03:
        return None, f"missed grasp (lift {robot_watch['lift']:.3f})"
    mark("lifted")
    for q in plan["carry"]:
        step(q, gc)
        last["q"] = q
    mark("carried")
    # ---- 3. set it down upright on the tray, the thumb / hand open, back out ----
    it_h = TYPES[key][2]

    def center_pose():
        p, q = item_positions()
        return p[n_t] + np.array([0.0, 0.0, it_h / 2]) - np.array([stand[0], stand[1], 0.0]), q[n_t]  # robot frame

    arm_idx = [idx[n] for n in KIN.chain(side)]
    rel_tray_z = float(S.TRAY[2])
    up = upright_place(side, key, last["q"], center_pose, it_h, rel_tray_z) if plan.get("grasp_mode") == "side" else None
    retreat_q = plan["retreat"]
    if up is not None:
        rot, lower_q, R_up = up
        if args.debug:
            print(f"[dbg] upright: turn {len(rot)} steps, lower {len(lower_q)} steps; item base z {center_pose()[0][2] - it_h / 2:.3f} "
                  f"tray floor {rel_tray_z + 0.004:.3f}", flush=True)
        for q in rot:
            step(q, gc)
            last["q"] = q
        for q in lower_q:
            step(q, gc)
            last["q"] = q
            if center_pose()[0][2] - it_h / 2 - (rel_tray_z + 0.004) < 0.002:
                break
        retreat_q = upright_retreat(side, last["q"], R_up)
    else:
        if args.debug:
            print("[dbg] upright_place failed: using the planned lower", flush=True)
        for q in plan["lower"]:
            step(q, gc)
            last["q"] = q
            if center_pose()[0][2] - it_h / 2 - (rel_tray_z + 0.004) < 0.002:
                break
    mark("lowered")
    q_low = np.asarray(last["q"], float)
    q_rel = q_full()[arm_idx].astype(float)
    for i in range(1, 11):  # take the stored arm push out before opening
        step(q_low + (q_rel - q_low) * i / 10, gc)
    dq = q_rel - q_low
    g_let = 0.5 * gc
    for i in range(1, 16):  # loosen: the item stands on its own
        step(last["q"], gc + (g_let - gc) * i / 15)
    for i in range(1, 13):  # open fully: the thumb joints swing away from the item
        step(last["q"], g_let * (1 - i / 12))
    mark("opened")
    n_rt = len(retreat_q)
    for i, q in enumerate(retreat_q):
        step(np.asarray(q) + dq * (1.0 - (i + 1) / n_rt), 0.0)
        last["q"] = q
    for _ in range(10):
        step(last["q"], 0.0)
    ok, info = check(key, n_t, ids, start_p, stand, tray_w, robot_watch, it_h)
    # ---- 4. arms back to hang (home), head back to the middle ----
    q_now = q_full()[[idx[n] for n in KIN.chain(side)]]
    for q in P.joint_traj(q_now, ready[side], HZ, min_s=1.0):
        control_step(a14(side, q, 0.0, idle), pan_t, tilt_t)
    for q in arm_path(side, ready[side], hang[side], stand, HZ):
        control_step(a14(side, q, 0.0, idle), 0.0, 0.3)
    for _ in range(int(1.0 * HZ)):
        control_step(a14(side, hang[side], 0.0, idle), 0.0, 0.3)
    info.update({"seed": int(seed), "task": task, "target": key, "side": side, "stand": [round(float(v), 3) for v in stand],
                 "zones": zones, "slot_type": {str(s): k for s, k in slot_type.items()}})
    return (dict(REC) if ok else None), info


def _rot_from_to(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3)
    V = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + V + V @ V * (1.0 / (1.0 + c))


def _rot_frac(R, t):
    ang = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if ang < 1e-9:
        return np.eye(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(ang))
    W = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    a = ang * t
    return np.eye(3) + np.sin(a) * W + (1 - np.cos(a)) * W @ W


def _ik_can(side, q0, c_goal, c_rel, a_rel, up=(0.0, 0.0, 1.0), iters=60, w_ax=0.5, damping=0.03, margin=0.02):
    names = KIN.chain(side)
    lo = np.array([KIN.limits[n][0] for n in names]) + margin
    hi = np.array([KIN.limits[n][1] for n in names]) - margin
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


def upright_place(side, key, q_cmd, center_pose, h, tray_z, n_rot=None, depth=0.03):
    """Turn the held item upright about its centre over the tray, then lower it straight down (the caller stops on
    contact). Copy of dual_orca_shop_sim.upright_place with the item pose given by `center_pose` (robot frame)."""
    n_rot = n_rot or max(15, int(50 / S.SPEED_SCALE))
    names = KIN.chain(side)
    qm = q_full()[[idx[n] for n in names]].astype(float)
    pm, Rm = KIN.palm(side, dict(zip(names, qm)))
    c, qq = center_pose()
    w_, x_, y_, z_ = qq
    a = np.array([2 * (x_ * z_ + w_ * y_), 2 * (y_ * z_ - w_ * x_), 1 - 2 * (x_ * x_ + y_ * y_)])
    c_rel, a_rel = Rm.T @ (c - pm), Rm.T @ a
    q = np.asarray(q_cmd, float)
    _, R0 = KIN.palm(side, dict(zip(names, q)))
    turn = []
    for i in range(1, n_rot + 1):
        t = i / n_rot
        a_t = _rot_frac(_rot_from_to(R0 @ a_rel, np.array([0.0, 0.0, 1.0])), t) @ (R0 @ a_rel)
        qi, pe, ae = _ik_can(side, q, c, c_rel, a_rel, up=a_t)
        if pe > 5e-3 or np.max(np.abs(qi - q)) > 0.25:
            break
        turn.append(qi)
        q = qi
    _, Rq = KIN.palm(side, dict(zip(names, q)))
    left = float(np.degrees(np.arccos(np.clip((Rq @ a_rel)[2], -1, 1))))
    if left > 15:
        return None
    drop = (c[2] - h / 2) - (tray_z + 0.004) + depth
    low = []
    n_low = max(10, int(drop / (0.003 * S.SPEED_SCALE)))
    shift = np.zeros(3)  # SIDE_UPRIGHT: slide toward the arm's side while lowering where the arm cannot go lower
    leaned = 0.0
    sg = -1.0 if side == "left" else 1.0
    for i in range(1, n_low + 1):
        qi, pe, ae = _ik_can(side, q, c + shift - np.array([0, 0, drop * i / n_low]), c_rel, a_rel)
        # SIDE_UPRIGHT (user 2026-12-05: stand it up and let go): where the wrist is at its limit, going down comes first;
        # the item may lean up to ~15 deg (its flat base stands it up on contact)
        for w_, it_ in (((0.2, 60), (0.08, 60), (0.2, 300), (0.08, 300)) if SIDE_UPRIGHT else ()):
            if pe <= 5e-3 and ae <= 0.15:
                break
            q2_, pe2, ae2 = _ik_can(side, q, c + shift - np.array([0, 0, drop * i / n_low]), c_rel, a_rel, w_ax=w_,
                                    iters=it_)
            if pe2 <= 5e-3 and ae2 <= SIDE_LEAN_MAX:
                qi, pe, ae = q2_, pe2, 0.0
                leaned = max(leaned, ae2)
        while SIDE_SLIDE and (pe > 5e-3 or ae > 0.15) and abs(shift[0]) < 0.25:
            shift[0] += sg * 0.01
            qi, pe, ae = _ik_can(side, q, c + shift - np.array([0, 0, drop * i / n_low]), c_rel, a_rel)
        if pe > 5e-3 or ae > 0.15:
            print(f"[upright] lower stops at {i}/{n_low} ({100 * drop * (i - 1) / n_low:.1f} of {100 * drop:.1f} cm): "
                  f"IK pos {1000 * pe:.1f} mm, axis {np.degrees(ae):.0f} deg; q {np.round(np.degrees(qi)).astype(int).tolist()}",
                  flush=True)
            break
        low.append(qi)
        q = qi
    _, R1 = KIN.palm(side, dict(zip(names, q)))
    if abs(shift[0]) > 0 or leaned > 0:
        print(f"[upright] slid {100 * shift[0]:+.0f} cm sideways, leaned up to {np.degrees(leaned):.0f} deg while lowering",
              flush=True)
    return turn, low, R1


def lean_place(side, q_from, center_pose, h, floor_z, w_ax=0.3, push=0.005, step=0.003, spot=None):
    """SIDE_LOW_FIRST (user 2026-12-05: stand it up and let go): from low over the counter, down to contact with the
    item turned as upright as the joints allow on the way (position first, the axis soft): a can stands back up from
    ~25 deg. Returns (path, R_last, tilt_deg_planned)."""
    names = KIN.chain(side)
    qm = q_full()[[idx[n] for n in names]].astype(float)
    pm, Rm = KIN.palm(side, dict(zip(names, qm)))
    c, qq = center_pose()
    w_, x_, y_, z_ = qq
    a = np.array([2 * (x_ * z_ + w_ * y_), 2 * (y_ * z_ - w_ * x_), 1 - 2 * (x_ * x_ + y_ * y_)])
    c_rel, a_rel = Rm.T @ (c - pm), Rm.T @ a
    drop = (c[2] - h / 2) - floor_z + push
    dxy = np.zeros(3)
    if spot is not None:  # the item sits where the grasp left it in the hand: bring its centre over the spot on the way
        dxy[:2] = np.asarray(spot, float)[:2] - c[:2]
        if np.linalg.norm(dxy) > 0.08:
            dxy *= 0.08 / np.linalg.norm(dxy)
    # seeded at the measured arm (the commanded one sags under the item), joint limits to within 0.003 rad: the wrist
    # holds the item at -64 deg, past the default 0.02 margin of the -65 deg limit, so the IK could not stay where it is
    q, path, tl = qm.copy(), [], 0.0
    n = max(3, int(np.ceil(drop / step)))
    for i in range(1, n + 1):
        for w_ in (w_ax, 0.1, 0.03, 0.01):  # as upright as the position allows
            qi, pe, ae = _ik_can(side, q, c + dxy * i / n - np.array([0, 0, drop * i / n]), c_rel, a_rel, w_ax=w_, iters=100,
                                 margin=0.003)
            if pe <= 4e-3:
                break
        if pe > 5e-3:
            print(f"[lean] down stops at {i}/{n} ({100 * drop * (i - 1) / n:.1f} of {100 * drop:.1f} cm): IK pos "
                  f"{1000 * pe:.1f} mm", flush=True)
            break
        path.append(qi)
        q, tl = qi, ae
    _, R1 = KIN.palm(side, dict(zip(names, q)))
    return path, R1, float(np.degrees(tl))


def upright_retreat(side, q_from, R1):
    names = KIN.chain(side)
    pb, _ = KIN.palm(side, dict(zip(names, np.asarray(q_from, float))))
    nr = R1[:, 0] * [1, 1, 0]
    nr /= np.linalg.norm(nr) + 1e-9
    nn = R1[:, 1] * [1, 1, 0]
    nn /= np.linalg.norm(nn) + 1e-9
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


def check(key, n_t, ids, start_p, stand, tray_w, watch, h):
    p, q = item_positions()
    t = p[n_t]
    inside = bool(abs(t[0] - tray_w[0]) < TRAY_SZ[0] / 2 - 0.01 and abs(t[1] - tray_w[1]) < TRAY_SZ[1] / 2 - 0.01
                  and t[2] < TOP + 0.03)
    qt = q[n_t]
    tilt = float(np.degrees(np.arccos(np.clip(1.0 - 2.0 * (qt[1] ** 2 + qt[2] ** 2), -1.0, 1.0))))
    others = [n for n in range(len(ITEM_PATHS)) if n != n_t]
    moved = float(np.max(np.linalg.norm(p[others][:, :2] - start_p[others][:, :2], axis=1)))
    fell = [ITEM_KEY[n] for n in others if p[n][2] < TOP - 0.02]
    limit = float(S.ITEMS[key]["max_squeeze_nm"])
    upright = tilt < 20.0
    gentle = watch["peak"] <= limit
    reasons = [r for r, bad in (("item not on the tray", not inside), (f"tilt {tilt:.0f} deg", not upright),
                                (f"other item moved {moved * 100:.1f} cm", moved >= 0.04), ("item fell off", bool(fell)),
                                (f"squeeze {watch['peak']:.1f} Nm", not gentle)) if bad]
    ok = bool(inside and upright and moved < 0.04 and not fell and gentle)
    return ok, {"ok": ok, "fail_reason": "; ".join(reasons), "tilt_deg": round(tilt, 1), "others_moved_m": round(moved, 4),
                "squeeze_peak_nm": round(watch["peak"], 3), "lift_max_m": round(watch["lift"], 4)}


def save_episode(rec, path, info):
    tmp = os.path.join(os.path.dirname(path), "tmp_" + os.path.basename(path))
    np.savez_compressed(tmp, state=np.asarray(rec["state"], np.float32), state_full=np.asarray(rec["state_full"], np.float32),
                        action=np.asarray(rec["action"], np.float32), action_full=np.asarray(rec["action_full"], np.float32),
                        camera1=np.asarray(rec["camera1"], np.uint8), task=info["task"], fps=HZ,
                        names_full=np.array(ALL), embodiment=E.id, meta=json.dumps(info))
    os.replace(tmp, path)


def probe():
    rng = np.random.default_rng(0)
    slot_type, pos, yaw = shuffle_layout(rng)
    pts = list(zip(args.probe[::2], args.probe[1::2]))
    for x, y in pts:
        set_items(pos, yaw)
        place_robot((x, y))
        tgt[:] = [HOME.get(n, 0.0) for n in ALL]
        send(tgt, teleport=True)
        set_items(pos, yaw)
        for _ in range(60):
            simulation_app.update()
        p, _ = item_positions()
        bad = [ITEM_PATHS[n].split("/")[-1] for n in range(len(ITEM_PATHS)) if abs(p[n][2] - TOP) > 0.05]
        print(f"[probe] stand ({x}, {y}): off the counter: {bad}", flush=True)
    simulation_app.close()


def jprobe():
    place_robot(np.array(args.jstand) if args.jstand else STAND)
    tgt[:] = [HOME.get(n, 0.0) for n in ALL]
    send(tgt, teleport=True)
    for _ in range(60):
        simulation_app.update()

    def palm_w(sd):
        pr = next(x for x in stage.Traverse() if x.GetName() == f"{sd}_palm" and x.GetPath().pathString.startswith("/World/robot"))
        return np.round(np.array(UsdGeom.Xformable(pr).ComputeLocalToWorldTransform(0).ExtractTranslation()), 3).tolist()
    for sd in ("right",):
        for j, v in ((1, 0.5), (1, -0.4), (1, 0.0)):
            n = KIN.chain(sd)[j]
            tgt[idx[n]] = v
            send(tgt)
            for _ in range(120):
                simulation_app.update()
            qm = q_full()
            kin = KIN.palm(sd, dict(zip(KIN.chain(sd), qm[[idx[m] for m in KIN.chain(sd)]])))[0] + [STAND[0], STAND[1], 0]
            print(f"[jprobe] {sd} {n} -> {v:+.2f}: measured {qm[idx[n]]:+.3f}; palm world {palm_w(sd)} kin {np.round(kin, 3).tolist()}", flush=True)
    simulation_app.close()


def robot_schema_prim():
    return next(p for p in stage.Traverse() if p.GetPath().pathString.startswith("/World/robot")
                and "IsaacRobotAPI" in [str(a) for a in p.GetAppliedSchemas()])


def at_grasp(rp):
    """--author --at-grasp (user 2026-12-03: 'set the robot at the moment it is about to grasp, I will tune the elbow'):
    a can on the left wing, the left arm at the planned grasp (shop2_reach: the V of the open hand on the can), the hand
    open in the user's V. The arm joints are written to --poses as pose_3 (Robot Poser: select it, edit the sliders)."""
    import shop2_reach as SRCH

    K.set_side_hand(True, can=True)
    rch = SRCH.Reach(KIN)
    SRCH.IK_TOL[:] = [0.012, np.radians(6.0)]  # a starting pose for the user to tune, not a final grasp
    for sd in range(args.seed, args.seed + 500):
        pos, yaw, key, n_t, side, fp, h, centre = reach_target(sd)
        if side != "left" or key not in ("coca_cola", "pepsi", "lime_soda"):
            continue
        plan, why = rch.plan(side, centre, float(np.mean(fp) / 2), floor_z=TOP, top_z=TOP + h)
        if plan is not None:
            break
    else:
        raise SystemExit("[author] no left-wing can reachable in 500 seeds")
    q = plan["approach"][-1]
    p_, R_ = KIN.palm(side, dict(zip(KIN.chain(side), q)))
    _, R2 = KIN.palm(side, dict(zip(KIN.chain(side), plan["pose_2"])))
    print(f"[author] hand turned {np.degrees(np.arccos(np.clip((np.trace(R2.T @ R_) - 1) / 2, -1, 1))):.1f} deg from pose_2",
          flush=True)
    print(f"[author] seed {sd}: {key}#{n_t} at {np.round(pos[n_t, :2], 3).tolist()}, grasp {100 * (plan['centre'][2] - TOP):.1f} cm"
          f" up; left arm (deg) {np.round(np.degrees(q)).astype(int).tolist()} (the last one is the wrist, not in the Poser chain)",
          flush=True)
    set_items(pos, yaw)
    for n_, v in zip(KIN.chain(side), q):
        tgt[idx[n_]] = v
    for j, v in SRCH.V_OPEN.items():
        if f"{side}_{j}" in idx:
            tgt[idx[f"{side}_{j}"]] = v
    send(tgt, teleport=True)
    set_items(pos, yaw)
    data = json.load(open(args.poses, encoding="utf-8"))
    ref = data["poses"]["pose_2"]
    chain = KIN.chain(side)
    data["poses"]["pose_3"] = dict(ref, joints={k: float(q[chain.index(k.rsplit("/", 1)[-1])]) for k in ref["joints"]})
    json.dump(data, open(args.poses, "w", encoding="utf-8"), indent=2)
    print("[author] wrote pose_3 (the grasp) to", args.poses, flush=True)


def author():
    """Pose authoring with Isaac Sim's own Robot Poser (user 2026-12-02): the robot stands at STAND with the arms
    hanging and physics running, so a pose set in the Poser is driven by the joint targets and collides with the counter
    and the body. Store each key pose with a name (Store Pose); they are exported to --poses every 2 s and on exit,
    and --replay plays them in name order (name them 01_..., 02_...)."""
    import omni.kit.app

    em = omni.kit.app.get_app().get_extension_manager()
    for ext in ("isaacsim.robot.poser", "isaacsim.robot.poser.ui"):  # not loaded by SimulationApp by default
        em.set_extension_enabled_immediate(ext, True)
    from isaacsim.robot.poser import export_poses, get_named_pose, import_poses, list_named_poses

    place_robot(STAND)
    tgt[:] = [HOME.get(n, 0.0) for n in ALL]
    send(tgt, teleport=True)
    rp = robot_schema_prim()
    if args.at_grasp:
        at_grasp(rp)
    if os.path.isfile(args.poses):
        print(f"[author] loaded {import_poses(stage, rp, args.poses)} poses from {args.poses}", flush=True)
    try:
        import omni.kit.actions.core as actions

        actions.get_action_registry().execute_action("isaacsim.robot.poser.ui", "CreateUIExtension:Robot Poser")
    except Exception as e:  # noqa: BLE001
        print("[author] open it from Tools > Robotics > Robot Poser:", repr(e), flush=True)
    print(f"[author] robot prim {rp.GetPath()}; poses are written to {args.poses}", flush=True)
    os.makedirs(os.path.dirname(args.poses), exist_ok=True)
    # "Set Robot to Pose" in the Poser drives Articulation("/World/robot"), but this robot's articulation root is a
    # link below it, so nothing moves: follow the SELECTED named pose here instead (slider edits included).
    ctx = omni.usd.get_context()
    i, last, live, saved_live = 0, None, None, None
    while simulation_app.is_running():
        simulation_app.update()
        i += 1
        if i % 10 == 0:
            sel = [p for p in ctx.get_selection().get_selected_prim_paths() if "/NamedPoses/" in p]
            if sel:
                try:
                    pr_ = get_named_pose(stage, rp, sel[0].rsplit("/", 1)[-1])  # reads the pose prim (radians)
                    joints = {jp.rsplit("/", 1)[-1]: float(v) for jp, v in (pr_.joints if pr_ else {}).items()}
                    if joints and joints != live:
                        for n_, v in joints.items():
                            if n_ in idx:
                                tgt[idx[n_]] = v
                        send(tgt)
                        live = joints
                except Exception as e:  # noqa: BLE001
                    print("[author] follow pose:", repr(e), flush=True)
        if i % 120 == 0:
            names = list_named_poses(stage, rp)
            if (names != last or live != saved_live) and names:  # also when a pose's sliders were edited
                export_poses(stage, rp, args.poses)
                saved_live = live
                print(f"[author] saved {len(names)} poses: {names}", flush=True)
                last = names
    simulation_app.close()


def replay():
    """Play the named poses of --poses in name order: min-jerk between them, all joints at once, at the arm speed
    limits; the first pose starts from hanging. Repeats until the window closes."""
    poses = json.load(open(args.poses, encoding="utf-8"))
    print("[replay] file keys:", list(poses)[:5], flush=True)
    seq = poses.get("poses", poses)
    items = sorted(seq.items()) if isinstance(seq, dict) else [(p.get("name", str(i)), p) for i, p in enumerate(seq)]
    place_robot(STAND)
    home = np.array([HOME.get(n, 0.0) for n in ALL])
    while simulation_app.is_running():
        q = home.copy()
        tgt[:] = q
        send(tgt, teleport=True)
        for _ in range(30):
            simulation_app.update()
        for name, pz in [("hang", None)] + items + [("hang", None)]:
            q1 = home.copy()
            joints = (pz or {}).get("joints", pz or {})
            if isinstance(joints, dict):
                for n, v in joints.items():
                    if n in idx:
                        q1[idx[n]] = float(v)
            T = max(0.8, 1.4 * float(np.max(np.abs(q1[:len(NAMES)] - q[:len(NAMES)]))) / 1.0)
            steps = max(2, int(T * HZ))
            for k in range(1, steps + 1):
                u = k / steps
                tgt[:] = q + (q1 - q) * (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5)
                send(tgt)
                for _ in range(DEC):
                    simulation_app.update()
                if args.slow > 0:
                    time.sleep(args.slow)
            print(f"[replay] at {name}", flush=True)
            q = q1
            for _ in range(int(0.3 * HZ) * DEC):
                simulation_app.update()
    simulation_app.close()


def reach_target(seed, target="", exclude="", only=(), sides=()):
    """Shuffled layout and the reach target of the episode: the inner-row item of a slot nearest the robot. exclude:
    an item type not to pick (SHOP2_CHAIN: the one already set down); only: pick among these types (SHOP2_TARGETS);
    sides: pick only slots on these wings (SHOP2_SIDES)."""
    rng = np.random.default_rng(seed)
    slot_type, pos, yaw = shuffle_layout(rng)

    def front(s_):  # inner-row item of the slot nearest the robot, 0.42-0.55 m ahead of the stand
        ids_ = [ITEM_KEY.index(slot_type[s_]) + i for i in range(6)]
        x_in = min(abs(pos[n, 0]) for n in ids_)  # the column next to the bay (all 6 in --layout row)
        inn = [n for n in ids_ if abs(pos[n, 0]) <= x_in + 0.03 and 0.42 <= pos[n, 1] - STAND[1] <= 0.55]
        return min(inn, key=lambda n: pos[n, 1]) if inn else None

    slots = [s_ for s_ in slot_type if (not target or slot_type[s_] == target) and slot_type[s_] != exclude
             and (not only or slot_type[s_] in only) and (not sides or SLOT_WING[s_] in sides)
             and front(s_) is not None]
    if (target or exclude or only or sides) and not slots:
        return None
    slot = int(rng.choice(slots))
    key, n_t, side = slot_type[slot], front(slot), SLOT_WING[slot]
    fp, h = TYPES[key][1], TYPES[key][2]
    centre = np.r_[pos[n_t, :2] - STAND, TOP + S.SIDE_Z[key]]
    return pos, yaw, key, n_t, side, fp, h, centre


RETURN_PATH = os.environ.get("SHOP2_RETURN", "direct")
LOWER_TUCK_J2 = np.radians(-33.0)  # joint2 (abduction) with the elbow tucked in at the body, limit -35 deg


def lower_legs(q1, q_hang):
    """After the item: from pose_2 (where the arm pauses) down to hanging (user 2026-12-04: pose_2 -> pose_1 ->
    hanging hit the counter / the robot's body; "tuck the elbow in to the body, lower the elbow first, then turn
    joint3"): joint2 tucks the elbow in, joint4 straightens the elbow, joint3 (upper-arm rotation) turns, then the
    rest. FK: without the tuck the straightening elbow swings the hand 25-40 cm through the counter wing; tucked to
    -33 deg the arm stays >= 2 cm over it. pose_1 is only on the way in."""
    a = np.array(q1, float)
    b = a.copy()
    b[1] = LOWER_TUCK_J2
    c = b.copy()
    c[3] = q_hang[3]
    d = c.copy()
    d[2] = q_hang[2]
    legs = [[a, b], [b, c], [c, d], [d, np.array(q_hang, float)]]
    return [lg for lg in legs if np.max(np.abs(lg[1] - lg[0])) > 1e-3]  # no 1 s pause on a joint already there


# ---- steps of the reach (user 2026-12-04: "code by step"; a step the user approved is not changed again) ----
# STEP hang <-> pose_1 (fixed 2026-12-04): all joints at once swept the palm 3 cm through the stand column (FK, every
# episode, both arms). In three moves: joint3 + joint5 turn the hanging arm about its own axis, then joint1 + joint4
# (shoulder forward, elbow bends: the user's "only J1 and the elbow"), then joint2. FK: clear of the stand (1.5 cm
# margin) for both arms. The way down is the same polyline reversed.
def step_hang_pose1(q_hang, q1):
    a = np.array(q_hang, float)
    b = a.copy()
    b[[2, 4]] = np.asarray(q1)[[2, 4]]
    c = b.copy()
    c[[0, 3]] = np.asarray(q1)[[0, 3]]
    pts = [a, b, c, np.array(q1, float)]
    return [p for i, p in enumerate(pts) if i == 0 or np.max(np.abs(p - pts[i - 1])) > 1e-3]


def reach_episode(seed):
    try:
        return chain_episode(seed) if CHAIN else _reach_episode(seed)
    finally:
        reset_episode_switches()


def expert_episode(seed, **kw):
    """_reach_episode with the per-episode planner state reset afterwards (as reach_episode), for the FR2 cases."""
    try:
        return _reach_episode(seed, **kw)
    finally:
        reset_episode_switches()


def reset_episode_switches():
    K.GRASP_OBJ_OFFSET = OFF_BASE  # GRASP_BY_WIDTH sets it per item for the whole episode (grasp, V, place)
    K.DOWN_HEADING = None  # SHOP2_SNACK_GRASP sets it for the snack episode
    K.CLOSE_STAGGER, K.SIDE_PALM_TILT = None, 0.0  # SHOP2_BOTTLE_HAND sets them for the episode
    if "reach" in REACH:  # SHOP2_AVOID_ITEMS sets the other items (and a turned side heading) for the episode
        REACH["reach"].obstacles, REACH["reach"].hd_rot = None, 0.0
    if "base" in TOP_OFF_STATE:  # YAKULT_TRIPOD moves the top-grasp object point for the yakult episode
        import shop2_reach as SRCH_
        SRCH_.TOP_OBJ_OFFSET = TOP_OFF_STATE["base"]


# SHOP2_CHAIN=1 (user 2026-12-08: "set one down, then the next"): every kept episode is a SECOND item. The first item
# is picked and set down unrecorded; the scene is captured right after the hand backed off the set-down item (arm up,
# hand open, head on the item: the pose the policy stalled in at Gate 2) and saved to <record>/chain_snapshots; then
# the recorded episode asks for another item from exactly that live state. Off: every episode starts hanging.
CHAIN = os.environ.get("SHOP2_CHAIN", "0") == "1"
CHAIN_SPOT_CLEAR = 0.10  # m: a set-down spot this close to an item already on the counter is skipped
# SHOP2_TARGETS=brown_coffee,snack_box (user 2026-12-08: data only for the items the dataset lacks): the recorded item
# is drawn among these types. Empty: any item, as before.
# SHOP2_YAKULT_FLAT_THUMB=1 (user 2026-12-08): top grasp of the yakult with the thumb's last joint (dip) kept straight
# while closing, so the thumb's flat pad, not its curled tip, presses on the bottle. Off: the approved top hand (dip 0.8).
YAKULT_FLAT_THUMB = os.environ.get("SHOP2_YAKULT_FLAT_THUMB", "0") == "1"
# SHOP2_YAKULT_TRIPOD=1 (user 2026-12-08: "thumb, index, middle open into a triangle to balance the forces, the thumb
# presses in"): yakult top grasp with three fingers. Index and middle around one side, the thumb (flat, dip straight)
# closes opposite them, ring and pinky straight and out of the grasp. Off: the approved top hand. Values from a grid search on the FK of the closed hand at a yakult grasp (both arms): the
# three tips 109 / 128 / 123 deg apart around the bottle; with the old object point the bottle sat under the middle and
# ring fingers (user saw it), so the object point moves TRIPOD_SHIFT along the grasp frame z (toward the index side,
# mirrored per arm). Closed tips then 0.9 (thumb, presses in) / 2.3 / 2.1 cm from the bottle axis (radius 2.25 cm).
YAKULT_TRIPOD = os.environ.get("SHOP2_YAKULT_TRIPOD", "0") == "1"
TRIPOD_SPREAD = {"index_abd": float(os.environ.get("SHOP2_TRIPOD_INDEX_ABD", "-0.44")),
                 "middle_abd": float(os.environ.get("SHOP2_TRIPOD_MIDDLE_ABD", "-0.47"))}
TRIPOD_THUMB_ABD = float(os.environ.get("SHOP2_TRIPOD_THUMB_ABD", "0.47"))
TRIPOD_SHIFT = float(os.environ.get("SHOP2_TRIPOD_SHIFT", "0.020"))  # m, grasp frame z: left arm -, right arm +
# SHOP2_TRIPOD_KEYS (user 2026-12-08: "the others too: top grasp with 3 fingers"): the items that get the approved
# yakult three-finger top grasp. Default with SHOP2_YAKULT_TRIPOD=1: the yakult only.
TRIPOD_KEYS = tuple(k for k in os.environ.get("SHOP2_TRIPOD_KEYS", "yakult" if YAKULT_TRIPOD else "").split(",") if k)
TOP_OFF_STATE = {}  # shop2_reach.TOP_OBJ_OFFSET as imported (restored after every episode)
# SHOP2_SNACK_GRASP=4 or 3 (user 2026-12-08: "the snack with all 4 fingers, the thumb's force balanced against the
# others; else 3 fingers: index, middle, ring"): top grasp of the snack box with the row of fingertips along the box's
# long side (ik_down heading term, dual_orca_kin.DOWN_HEADING, from the box yaw) and the thumb on the opposite long face,
# opposite the fingers' centroid. FK search (closed hand at a snack grasp, both arms): 4 fingers - thumb 1.4 cm off the
# centroid along the box, 3.4 cm thumb-finger gap (box 4.6 cm); 3 fingers (pinky straight, out) - 0.4 cm off, 3.6 cm.
# Thumb dip straight (flat pad). Empty: the approved top hand, heading free.
# "4m" (user 2026-12-08: "don't bend the fingertip joint, only the mcp, for all 4 fingers; the thumb as before"): the
# four fingers keep pip straight and only swing at the mcp. FK: mcp 1.2 puts the tips on the face, 1.4 1.4 cm in; open
# at 0 the straight fingers reach 9.4 cm past the box centre, onto the box behind, so they come down at mcp 0.8 (tips
# 5-6 cm out, in the gap) and close to 1.3. The short pinky at 0.8 came down 1.8-2.9 cm out, on the box top: it opens to
# 0.3 and closes to 1.0.
SNACK_GRASP = os.environ.get("SHOP2_SNACK_GRASP", "")
if SNACK_GRASP not in ("", "3", "4", "4m"):
    raise SystemExit("SHOP2_SNACK_GRASP must be 3, 4 or 4m")
SNACK_THUMB = {"4": {"thumb_abd": -0.19, "thumb_mcp": 0.58, "thumb_pip": 1.00, "thumb_dip": 0.0},
               "3": {"thumb_abd": -0.19, "thumb_mcp": 0.58, "thumb_pip": 0.80, "thumb_dip": 0.0}}
SNACK_THUMB["4m"] = SNACK_THUMB["4"]
SNACK_MCP = {"index": (0.8, 1.3), "middle": (0.8, 1.3), "ring": (0.8, 1.3), "pinky": (0.3, 1.0)}  # 4m: (open, closed)
SNACK_W_HEADING = float(os.environ.get("SHOP2_SNACK_W_HEADING", "0.05"))
# SHOP2_SNACK_HEADING_RETRY=1 (2026-12-08): the right arm's snack slot (#12) failed the top descent IK by 4.1 mm in every
# episode with the heading term at 0.05, then fell back to the side V grasp, which tipped the box off the counter
# (12/12). Retry the top plan with a weaker heading pull (0.02, then none) before any other grasp mode. The left arm
# plans at 0.05 on the first try, so its motion is unchanged.
SNACK_HEADING_RETRY = os.environ.get("SHOP2_SNACK_HEADING_RETRY", "") == "1"
# SHOP2_NO_SIDE_KEYS=snack_box: never fall back to the side grasp for these items (no plan -> the episode is skipped)
NO_SIDE_KEYS = {k for k in os.environ.get("SHOP2_NO_SIDE_KEYS", "").split(",") if k}
# SHOP2_SIDES=right: record only items on these wings (to generate more episodes for one arm)
REACH_SIDES = tuple(k for k in os.environ.get("SHOP2_SIDES", "").split(",") if k)
if not set(REACH_SIDES) <= {"left", "right"} or not NO_SIDE_KEYS <= set(TYPES):
    raise SystemExit("SHOP2_SIDES must be left/right; SHOP2_NO_SIDE_KEYS must name item types")


def quat_yaw(q):
    """yaw (rad) of a (w, x, y, z) quaternion."""
    w, x, y, z = (float(v) for v in q)
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
REACH_TARGETS = tuple(k for k in os.environ.get("SHOP2_TARGETS", "").split(",") if k)
if any(k not in TYPES for k in REACH_TARGETS):
    raise SystemExit(f"SHOP2_TARGETS: unknown item in {REACH_TARGETS}; known: {', '.join(TYPES)}")


def chain_episode(seed):
    snap, info1 = _reach_episode(seed, record=False, stop_at_backoff=True)
    first = {"target": info1.get("target"), "side": info1.get("side"), "grasp": info1.get("grasp"),
             "ok": bool(snap is not None and info1.get("ok"))}
    if not first["ok"]:
        return None, {"ok": False, "seed": int(seed), "target": None, "chain_first": first,
                      "fail_reason": "chain, first item: " + str(info1.get("fail_reason") or "not set down")}
    if args.record:
        d_ = os.path.join(args.record, "chain_snapshots")
        os.makedirs(d_, exist_ok=True)
        f_ = os.path.join(d_, f"snap_s{seed}.npz")
        np.savez(f_, **{k: np.asarray(v) for k, v in snap.items() if k != "info"},
                 info=json.dumps(info1), joint_names=np.array(ALL), item_paths=np.array(ITEM_PATHS))
        first["snapshot"] = os.path.relpath(f_, args.record)
    print(f"[chain {seed}] first item {first['target']} set down; second item from the backed-off pose", flush=True)
    rec, info = _reach_episode(seed, start=snap)
    info["chain_first"] = first
    return rec, info


def _reach_episode(seed, record=True, stop_at_backoff=False, start=None):
    """GUI check of the reach (user 2026-12-03): head sweep, then hang -> pose_1 -> pose_2 -> pre-grasp -> the V of the
    open hand slides along its axis onto the item; the hand closes, holds, opens, and the arm goes back the same way.
    SHOP2_CHAIN: record=False / stop_at_backoff=True run the first item and return the captured scene instead of going
    back to hang; start=<that scene> runs the second item from the live state (no reset)."""
    import shop2_reach as SRCH

    if "reach" not in REACH:
        REACH["reach"] = SRCH.Reach(KIN)
    rch = REACH["reach"]
    # SHOP2_TARGETS limits the RECORDED item (the chain's unrecorded first item may be any)
    sel = reach_target(seed, exclude=start["key"] if start is not None else "", only=REACH_TARGETS if record else (),
                       sides=REACH_SIDES if record else ())
    if sel is None:
        return None, {"ok": False, "fail_reason": "no wanted item in reach in this layout", "seed": int(seed),
                      "target": None}
    pos, yaw, key, n_t, side, fp, h, centre = sel
    yaw_now = [float(yaw[n_t])]  # the target's yaw for SHOP2_SNACK_GRASP (layout, then measured when known)
    if start is not None:  # the live scene: plan from where everything stands now
        pos = np.array(item_positions()[0], float)
        centre = np.r_[pos[n_t, :2] - STAND, centre[2]]
        yaw_now[0] = quat_yaw(item_positions()[1][n_t])
    # user 2026-12-04: round items from the side, boxes from above (human top-grasp data, palm down); --grasp both
    # records both grasps of every item (alternating by seed)
    pref = "top" if key in SRCH.TOP_GRASP_KEYS else "side"
    other = "side" if pref == "top" else "top"
    order = {"auto": [pref, other], "side": ["side"], "top": ["top"],
             "both": [pref, other] if seed % 2 == 0 else [other, pref]}[args.grasp]

    def make_plan(centre_, modes):
        """the first grasp mode in `modes` that plans at centre_ (robot frame): (plan, whys, mode)."""
        rch.obstacles = None
        if AVOID_ITEMS:  # the other items, where they stand now (layout, settled or the chain's live scene)
            p_o, q_o = item_positions() if start is not None else (pos, None)
            obs_ = []
            for n_ in range(len(ITEM_PATHS)):
                if n_ == n_t or np.linalg.norm(p_o[n_, :2] - p_o[n_t, :2]) > AVOID_RANGE:
                    continue
                k_ = ITEM_KEY[n_]
                fp_, h_ = TYPES[k_][1], TYPES[k_][2]
                yw_ = quat_yaw(q_o[n_]) if q_o is not None else float(yaw[n_])
                ext_ = ITEM_R[k_] if fp_[0] == fp_[1] else (fp_[0] / 2, fp_[1] / 2)
                obs_.append((f"{k_}#{n_}", p_o[n_, :2] - STAND, yw_, ext_, TOP, TOP + h_))
            rch.obstacles = obs_
        whys_ = []
        tries_ = []
        for mode in modes:
            if mode == "side" and key in NO_SIDE_KEYS:
                whys_.append("side: off for this item (SHOP2_NO_SIDE_KEYS)")
                continue
            heads_ = [SNACK_W_HEADING]
            if mode == "top" and SNACK_GRASP and key == "snack_box" and SNACK_HEADING_RETRY:
                heads_ = [SNACK_W_HEADING, 0.02, 0.0]
            tries_ += [(mode, w_) for w_ in heads_]
        for mode, w_head_ in tries_:
            K.GRASP_OBJ_OFFSET = OFF_BASE
            SRCH.TOP_OBJ_OFFSET = TOP_OFF_STATE.setdefault("base", SRCH.TOP_OBJ_OFFSET)
            K.DOWN_HEADING = None
            K.CLOSE_STAGGER, K.SIDE_PALM_TILT = None, 0.0
            if mode == "top":
                K.set_side_hand(False, top=True)
                K.free_fingers(SRCH.FREE_FINGERS.get(key, {}).get("top", ()))
                if SNACK_GRASP and key == "snack_box":  # fingers along the long side, thumb opposite their centroid
                    K.EGODEX_OPEN_OVERRIDE["thumb_dip"] = 0.0
                    for j_, v_ in SNACK_THUMB[SNACK_GRASP].items():
                        K.EGODEX_CLOSED_OVERRIDE[j_] = v_
                    if SNACK_GRASP == "3":  # index, middle, ring; the pinky straight and out
                        K.free_fingers(("pinky",))
                    if SNACK_GRASP == "4m":  # straight fingers, swung at the mcp only
                        for f_, (mo_, mc_) in SNACK_MCP.items():
                            K.EGODEX_OPEN_OVERRIDE[f"{f_}_pip"] = K.EGODEX_CLOSED_OVERRIDE[f"{f_}_pip"] = 0.0
                            K.EGODEX_OPEN_OVERRIDE[f"{f_}_mcp"], K.EGODEX_CLOSED_OVERRIDE[f"{f_}_mcp"] = mo_, mc_
                    K.W_HEADING = w_head_
                    if w_head_ > 0:  # stays set for the descent and place
                        K.DOWN_HEADING = (np.cos(yaw_now[0]), np.sin(yaw_now[0]))
                if (YAKULT_FLAT_THUMB and key == "yakult") or key in TRIPOD_KEYS:  # thumb's last joint straight
                    K.EGODEX_OPEN_OVERRIDE["thumb_dip"] = 0.0
                    K.EGODEX_CLOSED_OVERRIDE["thumb_dip"] = 0.0
                if key in TRIPOD_KEYS:
                    K.free_fingers(("ring", "pinky"))
                    for j_, v_ in TRIPOD_SPREAD.items():  # spread from the start: the fingers come down already apart
                        K.EGODEX_OPEN_OVERRIDE[j_] = v_
                        K.EGODEX_CLOSED_OVERRIDE[j_] = v_
                    K.EGODEX_CLOSED_OVERRIDE["thumb_abd"] = TRIPOD_THUMB_ABD
                    b_ = TOP_OFF_STATE["base"]  # bottle centred in the triangle; plan_top and plan_place read it
                    SRCH.TOP_OBJ_OFFSET = (b_[0], b_[1], b_[2] + (-TRIPOD_SHIFT if side == "left" else TRIPOD_SHIFT))
                plan_, why = rch.plan_top(side, centre_[:2], TOP, TOP + h)
            else:
                K.set_side_hand(True, can=True)  # the user's own V grasp (open V while reaching)
                K.free_fingers(SRCH.FREE_FINGERS.get(key, {}).get("side", ()))
                if SIDE_V:  # user 2026-12-05: the open V with the last joints straight (bent only once the item is in)
                    for j in SIDE_V_STRAIGHT:
                        K.EGODEX_OPEN_OVERRIDE[j] = 0.0
                        if SIDE_V_CLOSED_STRAIGHT:  # user 2026-12-05: the dip stays straight while closing too (mcp as before)
                            K.EGODEX_CLOSED_OVERRIDE[j] = 0.0
                K.GRASP_OBJ_OFFSET = side_offset(key)  # stays set while the item is held (plan_place reads it)
                if key in BOTTLE_HAND_KEYS:  # stays set for the episode (V, close, carry, place)
                    K.EGODEX_OPEN_OVERRIDE["thumb_mcp"] = BOTTLE_THUMB_MCP_OPEN
                    K.SIDE_PALM_TILT = BOTTLE_PALM_DOWN
                    K.CLOSE_STAGGER = dict(BOTTLE_STAGGER)
                    K.EGODEX_CLOSED_OVERRIDE.update(BOTTLE_PINCH)
                plan_, why = rch.plan(side, centre_, ITEM_R[key] if GRASP_BY_WIDTH else float(np.mean(fp) / 2),
                                      floor_z=TOP, top_z=TOP + h)
            whys_.append(f"{mode}{'' if len(tries_) == len(modes) else f' (heading {w_head_:g})'}: {why}")
            if plan_ is not None:
                return plan_, whys_, mode
        return None, whys_, None

    plan, whys, mode_used = make_plan(centre, order)
    print(f"[reach {seed}] {key}#{n_t} {side} arm: {'; '.join(whys)}", flush=True)
    if plan is None:
        return None, {"ok": False, "fail_reason": "no plan: " + "; ".join(whys), "seed": int(seed), "target": key}
    is_top = bool(plan.get("top"))
    # zone prompt as in run_episode (reach_target's layout: the first draw of the same seed)
    slot_type = shuffle_layout(np.random.default_rng(seed))[0]
    zones = {w: [slot_type[s_] for s_ in slot_type if SLOT_WING[s_] == w] for w in ("left", "right")}
    nice = lambda ks: ", ".join(TYPES[k][0][0] for k in ks)  # noqa: E731
    task = (f"zones: left wing has {nice(zones['left'])}; right wing has {nice(zones['right'])}. "
            f"put the {TYPES[key][0][0]} on the front counter{GRASP_WORDS['top' if is_top else 'side']}")
    print(f"[reach {seed}] task: {task}", flush=True)
    if start is None:  # SHOP2_CHAIN second item: no reset, the scene goes on from the first item's back-off
        set_items(pos, yaw)
        place_robot(STAND)
        tray_prim.set_world_poses(positions=np.array([[0.0, 0.0, -5.0]]))  # no tray in the reach check
        tgt[:] = [HOME.get(n, 0.0) for n in ALL]
        send(tgt, teleport=True)
        for _ in range(30):
            simulation_app.update()
        set_items(pos, yaw)
        for _ in range(40):
            simulation_app.update()
    shift_mm = None
    if PLAN_MEASURED and start is None:
        # augmentation step 1: plan from where the items stand now (settled), same grasp mode (the task text names it);
        # the "moved" checks below also compare with the settled poses
        p_set, q_set = item_positions()
        tl0 = float(np.degrees(np.arccos(np.clip(1.0 - 2.0 * (q_set[n_t, 1] ** 2 + q_set[n_t, 2] ** 2), -1.0, 1.0))))
        shift_mm = 1000 * float(np.linalg.norm(p_set[n_t, :2] - pos[n_t, :2]))
        if tl0 > PLAN_MEASURED_TILT_MAX:
            print(f"[reach {seed}] {key}#{n_t} leans {tl0:.0f} deg after the reset: dropped", flush=True)
            return None, {"ok": False, "fail_reason": f"item leans {tl0:.0f} deg after the reset", "seed": int(seed),
                          "target": key}
        pos = np.array(p_set, float)
        centre = np.r_[pos[n_t, :2] - STAND, centre[2]]
        yaw_now[0] = quat_yaw(q_set[n_t])
        plan, whys2, _ = make_plan(centre, [mode_used])
        print(f"[reach {seed}] measured plan: item {shift_mm:.1f} mm from the layout, tilt {tl0:.1f} deg; "
              f"{'; '.join(whys2)}", flush=True)
        if plan is None:
            return None, {"ok": False, "fail_reason": "no plan at the settled pose: " + "; ".join(whys2),
                          "seed": int(seed), "target": key}
    # --record: from here every control step is kept (head camera, state, action), as in run_episode
    REC.update({"on": bool(args.record) and record, "state": [], "state_full": [], "action": [], "action_full": [], "camera1": [],
                "last_a": np.zeros(2 * BLK)})
    info = {"seed": int(seed), "task": task, "target": key, "item": int(n_t), "side": side,
            "grasp": "top" if is_top else "side", "stand": [round(float(v), 3) for v in STAND], "zones": zones,
            "slot_type": {str(s_): k for s_, k in slot_type.items()}}
    if shift_mm is not None:
        info["plan_measured_shift_mm"] = round(shift_mm, 2)
    if GRASP_BY_WIDTH and not is_top:
        info["grasp_radius_m"] = round(ITEM_R[key], 4)
        info["grasp_obj_offset"] = [round(float(v), 4) for v in K.GRASP_OBJ_OFFSET]
    hang = {sd: np.array([HOME[n] for n in KIN.chain(sd)]) for sd in SIDES}
    idle = {sd: np.r_[hang[sd], 0.0] for sd in SIDES}
    item_w = pos[n_t]
    for aim in (aim_angles(np.array([(-1 if side == "left" else 1) * (BAY_HALF + 0.15), -0.15, 1.35])), aim_item(item_w)):
        for _ in range(300):
            control_step(None, *aim)
            if abs(tgt[idx[PAN]] - aim[0]) < 0.01 and abs(tgt[idx[TILT]] - aim[1]) < 0.01:
                break
    pan_t, tilt_t = aim_item(item_w)
    mid = plan.get("leg", [])  # level mode: pose_2 -> pre-grasp through waypoints that keep the arm over the counter
    legs = [("pose_1", step_hang_pose1(hang[side], plan["pose_1"])), ("pose_2", [plan["pose_1"], plan["pose_2"]]),
            ("pre-grasp", [plan["pose_2"], *mid, plan["pre"]])]
    if start is not None:
        info["chain_start"] = "same arm" if start["side"] == side else "other arm"
        if start["side"] == side:  # from the back-off straight to pose_2 (the approved "direct" return's first leg)
            legs = [("pose_2", [start["q_back"], plan["pose_2"]]), legs[2]]
        else:  # the arm that set the first item down goes home as in its approved return, then the other one reaches
            sp_ = start["side"]
            for pts in ([start["q_back"], start["pose_2"]], [start["pose_2"], start["pose_1"]],
                        step_hang_pose1(hang[sp_], start["pose_1"])[::-1]):
                for q in SRCH.path_traj(pts, HZ, P.V_ARM, min_s=1.0):
                    control_step(a14(sp_, q, 0.0, idle), pan_t, tilt_t)
    for name, pts in legs:
        qb = pts[-1]
        traj = SRCH.path_traj(pts, HZ, P.V_ARM, min_s=1.0)
        hits = sum(counter_hit(side, q, STAND) for q in traj[::2])
        for q in traj:
            control_step(a14(side, q, 0.0, idle), pan_t, tilt_t)
        _pt = item_positions()[0][n_t]
        print(f"[reach] at {name}{' (counter FK hit on the way)' if hits else ''}; item moved "
              f"{np.linalg.norm(_pt[:2] - pos[n_t, :2]) * 100:.1f} cm", flush=True)
        for _ in range(int(0.4 * HZ)):
            control_step(a14(side, qb, 0.0, idle), pan_t, tilt_t)
    for q in plan["approach"]:
        for _ in range(2):  # slow: ~1.6 s for the last 10 cm
            control_step(a14(side, q, 0.0, idle), pan_t, tilt_t)
    q_end = plan["approach"][-1]
    if SIDE_V and not is_top:
        # user 2026-12-05: in until the item sits in the corner of the V (it starts to move), then close. Along the V's
        # bisector u, as far as the V's corner (thumb-index web) is from the item's surface (FK), + 1 cm
        names_ = KIN.chain(side)
        Wv = KIN.fk({**dict(zip(names_, q_end)), **K.grasp_pose(0.0, side)})
        web = 0.5 * (Wv[f"{side}_thumb_mp"][:3, 3] + Wv[f"{side}_index_pp"][:3, 3])
        u = np.asarray(plan["axis"], float) * [1, 1, 0]
        u /= np.linalg.norm(u)
        cxy = pos[n_t, :2] - STAND
        rad = ITEM_R[key] if GRASP_BY_WIDTH else float(np.mean(fp) / 2)
        d_ = web[:2] - cxy
        bq = float(d_ @ u[:2])
        disc = bq * bq - (float(d_ @ d_) - rad * rad)
        t_in = (-bq - np.sqrt(disc)) if disc > 0 else float(np.linalg.norm(d_)) - rad
        t_in = float(np.clip(t_in + (0.0 if CLOSE_ON_TOUCH else SIDE_V_EXTRA), 0.0, 0.06))
        g0 = np.asarray(plan["centre"], float)
        q_, z0_ = q_end, item_positions()[0][n_t].copy()
        went = 0.0
        for k_ in range(1, int(np.ceil(t_in / 0.003)) + 1):
            t_ = min(t_in, 0.003 * k_)
            qn, pe_, tl_ = rch._side_ik(side, g0 + t_ * u, q_)
            if pe_ > 5e-3 or tl_ > 0.1:
                break
            q_ = qn
            for _ in range(2):
                control_step(a14(side, q_, 0.0, idle), pan_t, tilt_t)
            went = t_
            if np.linalg.norm(item_positions()[0][n_t, :2] - z0_[:2]) > (0.002 if CLOSE_ON_TOUCH else SIDE_V_TOUCH):
                break
            if CLOSE_ON_TOUCH:  # any hand joint body at the item's side (cylinder of radius rad around cxy)
                Wt = KIN.fk({**dict(zip(names_, q_)), **K.grasp_pose(0.0, side)})
                gap_ = min([float(np.linalg.norm(M[:2, 3] - cxy)) - rad for k_n, M in Wt.items()
                            if k_n.startswith(side + "_") and TOP < M[2, 3] < TOP + h
                            and any(t in k_n for t in ("thumb", "index", "middle", "ring", "pinky", "palm"))] or [1.0])
                if gap_ < CLOSE_TOUCH_GAP:
                    print(f"[reach] V: hand touches the item (gap {100 * gap_:.1f} cm): close now", flush=True)
                    break
        print(f"[reach] V: in {100 * went:.1f} of {100 * t_in:.1f} cm (corner to item {100 * (t_in - SIDE_V_EXTRA):.1f} cm)",
              flush=True)
        q_end = q_
        plan["centre"] = g0 + went * u
    _pt = item_positions()[0][n_t]
    print(f"[reach] V on the item; closing (item moved {np.linalg.norm(_pt[:2] - pos[n_t, :2]) * 100:.1f} cm, "
          f"dxy {np.round((_pt[:2] - pos[n_t, :2]) * 100, 1).tolist()} cm)", flush=True)
    n_close = 40 if K.CLOSE_STAGGER else CLOSE_FAST_STEPS if (CLOSE_ON_TOUCH and not is_top) else 20  # in order: slower
    for i in range(1, n_close + 1):
        control_step(a14(side, q_end, i / n_close, idle), pan_t, tilt_t)
    for _ in range(int(1.5 * HZ)):
        control_step(a14(side, q_end, 1.0, idle), pan_t, tilt_t)
    p_now = item_positions()[0]
    others = [n for n in range(len(ITEM_PATHS)) if n != n_t]
    d_o = np.linalg.norm(p_now[others, :2] - pos[others, :2], axis=1)
    moved, n_m = float(np.max(d_o)), others[int(np.argmax(d_o))]
    print(f"[reach] item moved {np.linalg.norm(p_now[n_t, :2] - pos[n_t, :2]) * 100:.1f} cm, others max {moved * 100:.1f} cm "
          f"({ITEM_KEY[n_m]}#{n_m} at {np.round(pos[n_m], 2).tolist()})", flush=True)
    def follow():  # user 2026-12-04: the head turns with the held item so the camera sees what is in the way
        return aim_item(item_positions()[0][n_t])

    if True:  # user 2026-12-04: pick it up and set it down on the counter in front (both grasps)
        place = None
        sg = -1.0 if side == "left" else 1.0
        # user 2026-12-04: on the front counter (the back slab, y >= 0.19), its middle; the arm reaches its near
        # edge only (IK 2026-12-04: centre ok at y 0.24-0.25, not at 0.28)
        # side grasp (palm vertical): the middle is out of reach, 20-30 cm toward the arm's side is not (IK 2026-12-04);
        # y 0.24 keeps a 6.6 cm can whole on the slab (edge at 0.19)
        spots = (((0.0, 0.25), (0.0, 0.24), (sg * 0.15, 0.26), (sg * 0.15, 0.24)) if is_top else
                 ((sg * 0.20, 0.24), (sg * 0.25, 0.24), (sg * 0.30, 0.24), (sg * 0.30, 0.235)))
        if SIDE_UPRIGHT and not is_top:  # user 2026-12-05: set it down in the middle of the counter
            spots = ((0.0, 0.25), (0.0, 0.24), (sg * 0.05, 0.24), (sg * 0.10, 0.24)) + spots
        if PLACE_Y:
            spots = tuple((0.0, y_) for y_ in PLACE_Y) + spots
        # SHOP2_SNACK_GRASP: the heading term only aligns the fingers for the grasp; holding it while carrying put the
        # carry out of reach (place carry IK 9.8 mm, sim 2026-12-08), so the held box may turn on the way
        K.DOWN_HEADING = None
        if start is not None:  # SHOP2_CHAIN: not on top of the item set down first (or any other item)
            p_cl = item_positions()[0][others, :2]
            spots = tuple(s_ for s_ in spots if np.min(np.linalg.norm(p_cl - np.asarray(s_), axis=1)) > CHAIN_SPOT_CLEAR)
        # side grasp low on the item (5 cm): set down from up to 1.5 cm higher if the arm cannot go lower there
        for pdz in ((SRCH.PLACE_DZ,) if is_top else (SRCH.PLACE_DZ, 0.015)):
            for wx, wy in spots:
                spot = np.array([wx - STAND[0], wy - STAND[1], TOP])
                place, pwhy = rch.plan_place(side, q_end, plan["centre"], spot[:2], TOP, top=is_top, place_dz=pdz)
                if place is not None:
                    break
            if place is not None:
                break
        if place is None:
            print(f"[reach] no place plan ({pwhy}); putting it back", flush=True)
        else:
            spot_w = np.array([spot[0] + STAND[0], spot[1] + STAND[1]])
            print(f"[reach] set-down spot x {spot_w[0]:+.2f} y {spot_w[1]:.3f} (front counter from y {0.19})", flush=True)
            up = None
            if SIDE_UPRIGHT and not is_top:
                # user 2026-12-05 (as for the shop data): set it down standing, then open. Carry it over the spot,
                # turn it upright about its centre (from the item's real pose in the hand), lower until it touches,
                # loosen, open, back out (dual_orca_shop_sim.upright_place / upright_retreat)
                for q in place["up"]:
                    for _ in range(2):
                        control_step(a14(side, q, 1.0, idle), *follow())
                print(f"[reach] lifted: item (z cm, tilt deg) {item_state(n_t)}", flush=True)
                for q in place["carry"]:
                    for _ in range(2):
                        control_step(a14(side, q, 1.0, idle), *follow())
                print(f"[reach] carried: item {item_state(n_t)}", flush=True)
                it_h = TYPES[key][2]
                q_start = place["carry"][-1]
                if SIDE_LOW_FIRST:  # down first (the planned set-down reaches the counter with the item as held), turn low
                    for q in place["down"]:
                        for _ in range(2):
                            control_step(a14(side, q, 1.0, idle), *follow())
                        q_start = q
                        if item_positions()[0][n_t, 2] - TOP < SIDE_LOW_Z:
                            break
                    print(f"[reach] down first: item {item_state(n_t)}", flush=True)

                def center_pose():
                    p_, q_ = item_positions()
                    return p_[n_t] + np.array([0.0, 0.0, it_h / 2]) - np.array([STAND[0], STAND[1], 0.0]), q_[n_t]

                if SIDE_LOW_FIRST:
                    lp, R_lp, tl_lp = lean_place(side, q_start, center_pose, it_h, TOP, spot=spot[:2])
                    up = ([], lp, R_lp) if lp else None
                    print(f"[reach] lean set-down: {len(lp)} steps, planned lean {tl_lp:.0f} deg", flush=True)
                else:
                    up = upright_place(side, key, q_start, center_pose, it_h, TOP - 0.004)
                print(f"[reach] upright: {'none, the planned set-down' if up is None else f'turn {len(up[0])}, lower {len(up[1])} steps'}",
                      flush=True)
            if up is not None:
                rot, lower_q, R_up = up
                q_last = q_start
                for q in rot:
                    for _ in range(2):
                        control_step(a14(side, q, 1.0, idle), *follow())
                    q_last = q
                for q in lower_q:
                    for _ in range(2):
                        control_step(a14(side, q, 1.0, idle), *follow())
                    q_last = q
                    if center_pose()[0][2] - it_h / 2 - TOP < 0.002:
                        break
                print(f"[reach] turned + lowered: item {item_state(n_t)}", flush=True)
                for _ in range(int(0.3 * HZ)):  # settle on the counter before the hand loosens
                    control_step(a14(side, q_last, 1.0, idle), *follow())
                p_up = item_positions()[0]
                pan_t, tilt_t = follow()
                q_low = np.asarray(q_last, float)
                q_rel = q_full()[[idx[n] for n in KIN.chain(side)]].astype(float)
                for i in range(1, 11):  # take the stored arm push out before opening
                    control_step(a14(side, q_low + (q_rel - q_low) * i / 10, 1.0, idle), pan_t, tilt_t)
                for i in range(1, 16):  # loosen: the item stands on its own
                    control_step(a14(side, q_rel, 1.0 - 0.5 * i / 15, idle), pan_t, tilt_t)
                for i in range(1, 13):  # open fully
                    control_step(a14(side, q_rel, 0.5 * (1 - i / 12), idle), pan_t, tilt_t)
                print(f"[reach] opened: item {item_state(n_t)}", flush=True)
                away = upright_retreat(side, q_rel, R_up)
                for q in away:
                    control_step(a14(side, q, 0.0, idle), pan_t, tilt_t)
                print(f"[reach] backed off: item {item_state(n_t)}", flush=True)
                place["away"] = away
                for _ in range(int(0.5 * HZ)):
                    control_step(a14(side, away[-1], 0.0, idle), pan_t, tilt_t)
            else:
                if SIDE_UPRIGHT and not is_top:
                    for q in place["down"]:
                        for _ in range(2):
                            control_step(a14(side, q, 1.0, idle), *follow())
                else:
                    for q in place["up"] + place["carry"] + place["down"]:
                        for _ in range(2):
                            control_step(a14(side, q, 1.0, idle), *follow())
                p_up = item_positions()[0]
                for _ in range(int(0.3 * HZ)):
                    control_step(a14(side, place["down"][-1], 1.0, idle), *follow())
                pan_t, tilt_t = follow()  # keep looking at the set-down item while the hand opens and backs off
                # release (user 2026-12-04): every joint opens out, the fingertips straight too (only the reach in is curled)
                if is_top:
                    for f in ("index", "middle", "ring", "pinky"):
                        K.EGODEX_OPEN_OVERRIDE[f"{f}_pip"] = 0.0
                for i in range(1, 13):
                    control_step(a14(side, place["down"][-1], 1.0 - i / 12, idle), pan_t, tilt_t)
                for q in place["away"]:
                    for _ in range(2):
                        control_step(a14(side, q, 0.0, idle), pan_t, tilt_t)
                for _ in range(int(0.5 * HZ)):
                    control_step(a14(side, place["away"][-1], 0.0, idle), pan_t, tilt_t)
            pf, qf = item_positions()
            tilt = float(np.degrees(np.arccos(np.clip(1.0 - 2.0 * (qf[n_t, 1] ** 2 + qf[n_t, 2] ** 2), -1.0, 1.0))))
            others = [n for n in range(len(ITEM_PATHS)) if n != n_t]
            moved = float(np.max(np.linalg.norm(pf[others, :2] - pos[others, :2], axis=1)))
            dist = float(np.linalg.norm(pf[n_t, :2] - spot_w))
            print(f"[reach] placed: {100 * dist:.1f} cm from the spot, tilt {tilt:.0f} deg, "
                  f"base {100 * (float(pf[n_t, 2]) - float(pos[n_t, 2])):+.1f} cm; others max {moved * 100:.1f} cm moved",
                  flush=True)
            # a kept episode: the item stands on the front counter near the spot and nothing else was knocked
            reasons = [r for r, bad in ((f"{100 * dist:.0f} cm from the spot", dist > PLACE_OK_M),
                                        (f"tilt {tilt:.0f} deg", tilt > 20.0),
                                        (f"others moved {100 * moved:.1f} cm", moved > OTHERS_OK_M)) if bad]
            info.update({"ok": not reasons, "fail_reason": "; ".join(reasons), "place_dist_m": round(dist, 4),
                         "tilt_deg": round(tilt, 1), "others_moved_m": round(moved, 4)})
            if stop_at_backoff:  # SHOP2_CHAIN first item: the scene right after the hand backed off, no way home
                p_s, q_s = item_positions()
                return {"key": key, "n_t": int(n_t), "side": side, "seed": int(seed), "q_back": np.asarray(place["away"][-1], float),
                        "pose_1": np.asarray(plan["pose_1"], float), "pose_2": np.asarray(plan["pose_2"], float),
                        "spot_w": spot_w, "joints": q_full(), "targets": tgt.copy(), "head": np.array([pan_t, tilt_t]),
                        "item_pos": p_s, "item_quat": q_s, "grasp": "top" if is_top else "side"}, info
            # back the way it came (user 2026-12-04: the straight joint move from the place spot to pose_2 swept the
            # arm into the robot's own body / mount): the carry reversed (open hand, lifted), the pre-grasp, the
            # approach legs reversed, pose_2, pose_1, hanging
            back_pts = [place["away"][-1], *place["carry"][::-1], plan["pre"], *mid[::-1], plan["pose_2"]]
            # RETURN_PATH "direct" = the run the user approved up to the set-down (2026-12-04); "back" = the way it came
            # + lower_legs (tried after; it changed the motion the user liked, kept for later)
            seq = ((back_pts, *lower_legs(plan["pose_2"], hang[side])) if RETURN_PATH == "back" else
                   ([place["away"][-1], plan["pose_2"]], [plan["pose_2"], plan["pose_1"]], step_hang_pose1(hang[side], plan["pose_1"])[::-1]))
            for pts in seq:
                for q in SRCH.path_traj(pts, HZ, P.V_ARM, min_s=1.0):
                    control_step(a14(side, q, 0.0, idle), 0.0, 0.3)
            for _ in range(int(1.0 * HZ)):
                control_step(a14(side, hang[side], 0.0, idle), 0.0, 0.3)
            return (dict(REC) if info["ok"] else None), info
    # lift (user 2026-12-04: "it grasped, why does it let go?"): back up the approach with the hand closed, hold, check
    # the item came along, put it back down, then open
    z0 = float(p_now[n_t, 2])
    back = list(reversed(plan["approach"])) + [plan["pre"]]
    for q in back:
        for _ in range(3):
            control_step(a14(side, q, 1.0, idle), *follow())
    for _ in range(int(1.0 * HZ)):
        control_step(a14(side, back[-1], 1.0, idle), *follow())
    p_up = item_positions()[0]
    moved = float(np.max(np.linalg.norm(p_up[others, :2] - pos[others, :2], axis=1)))
    print(f"[reach] lifted: item {100 * (float(p_up[n_t, 2]) - z0):+.1f} cm up, others max {moved * 100:.1f} cm moved",
          flush=True)
    for q in back[::-1]:
        for _ in range(3):
            control_step(a14(side, q, 1.0, idle), pan_t, tilt_t)
    for i in range(1, 13):
        control_step(a14(side, q_end, 1.0 - i / 12, idle), pan_t, tilt_t)
    for q in list(reversed(plan["approach"])) + [plan["pre"]]:  # out along the approach
        control_step(a14(side, q, 0.0, idle), pan_t, tilt_t)
    seq = (([plan["pre"], *mid[::-1], plan["pose_2"]], *lower_legs(plan["pose_2"], hang[side])) if RETURN_PATH == "back"
           else ([plan["pre"], *mid[::-1], plan["pose_2"]], [plan["pose_2"], plan["pose_1"]], step_hang_pose1(hang[side], plan["pose_1"])[::-1]))
    for pts in seq:
        for q in SRCH.path_traj(pts, HZ, P.V_ARM, min_s=1.0):
            control_step(a14(side, q, 0.0, idle), 0.0, 0.3)
    for _ in range(int(1.0 * HZ)):
        control_step(a14(side, hang[side], 0.0, idle), 0.0, 0.3)
    info.update({"ok": False, "fail_reason": "no place plan (put back)"})
    return None, info


def eval_task(seed, target=""):
    """Layout and request of a seed exactly as the reach expert builds them (the grasp words come from its plan)."""
    import shop2_reach as SRCH

    if "reach" not in REACH:
        REACH["reach"] = SRCH.Reach(KIN)
    rch = REACH["reach"]
    selection = reach_target(seed, target)
    if selection is None:
        return None
    pos, yaw, key, n_t, side, fp, h, centre = selection
    pref = "top" if key in SRCH.TOP_GRASP_KEYS else "side"
    other = "side" if pref == "top" else "top"
    order = {"auto": [pref, other], "side": ["side"], "top": ["top"],
             "both": [pref, other] if seed % 2 == 0 else [other, pref]}[args.grasp]
    plan = None
    for mode in order:
        if mode == "top":
            K.set_side_hand(False, top=True)
            plan, _ = rch.plan_top(side, centre[:2], TOP, TOP + h)
        else:
            K.set_side_hand(True, can=True)
            plan, _ = rch.plan(side, centre, float(np.mean(fp) / 2), floor_z=TOP, top_z=TOP + h)
        if plan is not None:
            break
    if plan is None:  # the expert skips these seeds too
        return None
    is_top = bool(plan.get("top"))
    slot_type = shuffle_layout(np.random.default_rng(seed))[0]
    zones = {w: [slot_type[s_] for s_ in slot_type if SLOT_WING[s_] == w] for w in ("left", "right")}
    nice = lambda ks: ", ".join(TYPES[k][0][0] for k in ks)  # noqa: E731
    task = (f"zones: left wing has {nice(zones['left'])}; right wing has {nice(zones['right'])}. "
            f"put the {TYPES[key][0][0]} on the front counter{GRASP_WORDS['top' if is_top else 'side']}")
    return {"pos": pos, "yaw": yaw, "key": key, "n_t": n_t, "side": side, "task": task,
            "grasp": "top" if is_top else "side"}


FRONT_Y = 0.19  # world y where the front counter slab starts (reach_episode's set-down spots are at y 0.235-0.26)


def evaluate_policy():
    """Run the U8 policy against sim, using a local socket for FR2 or the Jetson transport for Gate 2."""
    local = bool(args.port)
    label = "fr2" if local else "gate2"
    if head_cam is None or not args.results_json:
        raise SystemExit("Evaluation requires the head camera and --results-json")
    if args.exec_steps < 1 or args.episode_seconds <= 0 or args.episodes < 1:
        raise SystemExit("Evaluation requires positive episode duration, count and chunk size")
    if local:
        from shop2_local_policy import LocalPolicy
        agent = LocalPolicy(args.port, len(ALL))
    else:
        from jetson_eval_transport import JetsonAgent
        if not (args.agent_profile and args.agent_version):
            raise SystemExit("--agent-url needs --agent-profile and --agent-version")
        agent = JetsonAgent(args.agent_url, args.agent_profile, args.agent_version, ALL, ["camera1"], args.agent_namespace)
    steps = int(round(args.episode_seconds * HZ))
    wins = done = 0
    try:
        for i in range(args.episodes if local else (args.tries or args.episodes * 2)):
            if done >= args.episodes:
                break
            seed = args.seed + i
            ep = eval_task(seed, args.target if local else "")
            if ep is None:
                print(f"[{label}] seed {seed}: no expert plan, skipped", flush=True)
                if local:
                    with open(args.results_json, "a", encoding="utf-8") as out:
                        out.write(json.dumps({"seed": seed, "target": args.target or None, "transport": "local",
                                              "valid": False, "success": False, "reason": "no_expert_plan"}) + "\n")
                continue
            light = set_lighting(seed) if LIGHT_RAND else None
            pos, n_t = ep["pos"], ep["n_t"]
            CONTACT_PAIRS.clear()
            setup_eval_scene(ep)
            track = {"z_max": float(pos[n_t, 2])}
            contact_seen = set()
            contact_step = 0
            trace = {"cmd": [], "q": [], "item": []}

            def place_cam():
                eye, fwd = head_pose()
                XformPrim("/World/head_cam").set_world_poses(positions=np.array([eye]),
                                                             orientations=np.array([look_at_quat(eye, eye + fwd)]))

            def observe():
                return q_full(), [grab_head()]

            def apply(q):
                nonlocal contact_step
                q = np.asarray(q, float).copy()
                q[:len(NAMES)] = np.clip(q[:len(NAMES)], lo_all, hi_all)
                q[idx[PAN]] = float(np.clip(q[idx[PAN]], *PAN_LIM))
                q[idx[TILT]] = float(np.clip(q[idx[TILT]], *TILT_LIM))
                tgt[:] = q
                send(tgt)
                place_cam()
                for _ in range(DEC):
                    simulation_app.update()
                if args.yakult_contacts:
                    contact_step += 1
                    report_item_contacts(f"eval seed {seed}, policy step {contact_step}", contact_seen)
                track["z_max"] = max(track["z_max"], float(item_positions()[0][n_t, 2]))
                if args.frames:  # debug: every step's command + joints, a frame pair every 10 steps
                    k = len(trace["cmd"])
                    trace["cmd"].append(q.astype(np.float32))
                    trace["q"].append(np.asarray(q_full(), np.float32))
                    trace["item"].append(item_positions()[0][n_t].astype(np.float32))
                    if k % 10 == 0:
                        from PIL import Image

                        d, _ = dbg_cam.get_data("rgb")
                        row = [d.numpy()[..., :3].astype(np.uint8)] if d is not None else []
                        row.append(np.array(Image.fromarray(grab_head()).resize((640, 640))))
                        Image.fromarray(np.concatenate(row, 1)).save(
                            os.path.join(args.frames, f"s{seed}_step{k:04d}.png"))

            place_cam()
            for _ in range(3):  # the camera frame shows the new pose
                simulation_app.update()
            if args.yakult_contacts:
                report_item_contacts(f"eval seed {seed}, setup")
            print(f"[{label}] seed {seed} ({done + 1}/{args.episodes}): {ep['task']}", flush=True)
            t0 = time.time()
            err = None
            try:
                episode_options = {"seed": seed} if local else {}
                published = agent.episode(ep["task"], steps, args.exec_steps, observe, apply, **episode_options)
            except (RuntimeError, TimeoutError, ValueError, OSError) as exc:  # OSError: HTTP errors of /commands
                published, err = None, repr(exc)
            for _ in range(int(0.5 * HZ)):  # let it settle with the last targets
                send(tgt)
                for _ in range(DEC):
                    simulation_app.update()
            if args.yakult_contacts:
                report_item_contacts(f"eval seed {seed}, final settle")
            if args.frames and trace["cmd"]:
                np.savez(os.path.join(args.frames, f"trace_s{seed}.npz"), names=np.array(ALL),
                         **{k: np.stack(v) for k, v in trace.items()})
            pf, qf = item_positions()
            tilt = float(np.degrees(np.arccos(np.clip(1.0 - 2.0 * (qf[n_t, 1] ** 2 + qf[n_t, 2] ** 2), -1.0, 1.0))))
            others = [n for n in range(len(ITEM_PATHS)) if n != n_t]
            d_o = np.linalg.norm(pf[others, :2] - pos[others, :2], axis=1)
            moved = float(np.max(d_o))
            dz = float(pf[n_t, 2] - pos[n_t, 2])
            on_front = bool(pf[n_t, 1] >= FRONT_Y and abs(dz) < 0.02)
            lifted = track["z_max"] - float(pos[n_t, 2])
            success = err is None and on_front and tilt <= 20.0 and moved <= OTHERS_OK_M
            if local:
                valid = bool(np.isfinite(pf).all() and np.isfinite(qf).all() and err is None and published == steps)
                wrong = any(pf[n, 1] >= FRONT_Y and abs(pf[n, 2] - pos[n, 2]) < 0.02
                            and pos[n, 1] < FRONT_Y for n in others)
                reason = ("transport_error" if err else "invalid_sim_state" if not valid else
                          "wrong_item_on_counter" if wrong else "target_not_delivered" if not on_front else
                          "target_tilt" if tilt > 20.0 else "neighbor_displaced" if moved > OTHERS_OK_M else None)
                success = valid and success and not wrong
            wins += success
            done += 1
            row = {"seed": seed, "task": ep["task"], "target": ep["key"], "side": ep["side"], "grasp": ep["grasp"],
                   "profile": args.agent_profile, "version": args.agent_version, "success": bool(success),
                   "error": err, "steps": steps, "published_steps": published, "exec_steps": args.exec_steps,
                   "item_moved_m": round(float(np.linalg.norm(pf[n_t, :2] - pos[n_t, :2])), 3),
                   "item_final_xy": [round(float(v), 3) for v in pf[n_t, :2]], "item_dz_m": round(dz, 3),
                   "lifted_m": round(lifted, 3), "on_front_counter": on_front, "tilt_deg": round(tilt, 1),
                   "others_moved_m": round(moved, 4), "wall_s": round(time.time() - t0, 1), "light": light}
            if local:
                row.update(transport="local", valid=valid, wrong_item_on_counter=wrong, reason=reason)
                row["scene"] = {"layout": args.layout, "counter_top_m": args.counter_top,
                                "control_hz": HZ, "episode_seconds": args.episode_seconds}
                if not valid:
                    for field in ("item_moved_m", "item_final_xy", "item_dz_m", "lifted_m",
                                  "tilt_deg", "others_moved_m"):
                        row[field] = None
            print(f"[{label}] {done}/{args.episodes} seed {seed}: {'OK' if success else 'FAIL'} {row} "
                  f"[{wins} successful]", flush=True)
            with open(args.results_json, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
    finally:
        if not local:
            agent.close()
    print(f"[{label}] done: {wins}/{done} successful", flush=True)


# FR2 case set (user 2026-12-09: "FR2 data per the training data; focus on reasoning cases such as asking for another
# item right after one was picked; follow the GR00T bundle standard"). Off unless --fr2-build / --fr2-cases; the old
# FR2 (evaluate_policy) is unchanged.
# --fr2-build: test seeds from --seed (100000+, apart from the training seeds 0-39999). A case is kept only when the reach
#   expert, with the data switches of the run, sets the item down (as the training episodes were kept); its request is
#   the expert's own words (grasp words included); item types as in the training data (no water). A chain case: the
#   expert sets the first item down, then a second item of another type from the backed-off pose (SHOP2_CHAIN's scene);
#   the expert must do both. The header carries the bundle's I/O contract (manifest.json: cameras, the 46 state/action
#   names, control rate, chunk) and the scene + switches, so a case file names the policy interface it was made for.
# --fr2-cases (with --port for FR2, --agent-url for Gate 2): single = from hanging, as the training episodes;
#   chain_expert = the expert sets the first item down, the policy gets the second request in that live scene (no
#   reset: the training data never starts there, so this measures the "next item" reasoning on its own);
#   chain_policy = the policy does the first request, then the second in the same scene (the chat use).
#   One result row per (case, kind) with its stages; "others moved" and "on the counter" compare with the scene at the
#   start of each stage (settled items, or the first item's set-down).
FR2_SCHEMA = "shop2-fr2-cases/1"
FR2_SWITCHES = ("STUDIO_DUAL_EMBODIMENT", "SHOP2_SIDE_V", "SHOP2_SIDE_UPRIGHT", "SHOP2_TOP_KEYS", "SHOP2_YAKULT_TRIPOD",
                "SHOP2_TRIPOD_KEYS", "SHOP2_SNACK_GRASP", "SHOP2_SNACK_HEADING_RETRY", "SHOP2_NO_SIDE_KEYS",
                "SHOP2_PLAN_MEASURED", "SHOP2_GRASP_BY_WIDTH", "SHOP2_ITEM_FRICTION", "SHOP2_LIGHT_RAND")


def bundle_contract(folder):
    """The policy I/O a GR00T (or other) bundle declares in its manifest.json."""
    with open(os.path.join(folder, "manifest.json"), encoding="utf-8") as f:
        m = json.load(f)
    jm = m["joint_map"]
    return {"id": m["id"], "version": m["version"], "family": m.get("family"), "robot_id": m.get("robot_id"),
            "control_hz": m["control_hz"], "state_dim": m["state_dim"], "action_dim": m["action_dim"],
            "chunk_size": m.get("chunk_size"), "exec_steps": m.get("exec_steps"), "uses_task": m.get("uses_task"),
            "cameras": m["cameras"], "state_names": list(jm["state"]), "action_names": list(jm["action"])}


def contract_problems(c):
    """How this sim's observation / command differs from a bundle contract (empty: they match)."""
    bad = []
    if c["state_names"] != list(ALL) or c["action_names"] != list(ALL):
        bad.append(f"joint names differ from the sim's {len(ALL)} joints")
    if abs(float(c["control_hz"]) - HZ) > 1e-6:
        bad.append(f"control_hz {c['control_hz']} != sim {HZ:g}")
    cams = [k["key"] for k in c["cameras"]]
    if cams != ["camera1"]:
        bad.append(f"cameras {cams} != ['camera1']")
    if any((int(k["width"]), int(k["height"])) != (args.img_size, args.img_size) for k in c["cameras"]):
        bad.append(f"camera size != sim {args.img_size}x{args.img_size}")
    if c.get("exec_steps") and args.exec_steps > int(c["exec_steps"]):
        bad.append(f"--exec-steps {args.exec_steps} > bundle exec_steps {c['exec_steps']}")
    if c.get("uses_task") is False:
        bad.append("the bundle ignores the request text (uses_task false): the cases test the request")
    return bad


def fr2_stage(info):
    return {k: info.get(k) for k in ("target", "item", "side", "grasp", "task")}


def fr2_build():
    items = [k for k in args.fr2_items.split(",") if k]
    if not items or any(k not in TYPES for k in items):
        raise SystemExit(f"--fr2-items: unknown item in {items}; known: {', '.join(TYPES)}")
    contract = bundle_contract(args.fr2_bundle) if args.fr2_bundle else None
    if contract and contract_problems(contract):
        raise SystemExit("bundle vs sim: " + "; ".join(contract_problems(contract)))
    need1 = {k: args.fr2_single for k in items}
    need2 = {k: args.fr2_chain for k in items}
    doc = {"schema": FR2_SCHEMA, "made": time.strftime("%Y-%m-%d %H:%M:%S"), "seed_first": args.seed, "items": items,
           "scene": {"layout": args.layout, "counter_top_m": args.counter_top, "control_hz": HZ,
                     "episode_seconds": args.episode_seconds, "img_size": args.img_size, "grasp": args.grasp},
           "switches": {k: os.environ[k] for k in FR2_SWITCHES if k in os.environ},
           "bundle": contract, "cases": []}

    def save():
        with open(args.fr2_build, "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, indent=1)

    for i in range(args.tries or 3000):
        if not any(need1.values()) and not any(need2.values()):
            break
        seed = args.seed + i
        sel = reach_target(seed)
        if sel is None or sel[2] not in items:
            continue
        key = sel[2]
        sel2 = reach_target(seed, exclude=key)
        key2 = sel2[2] if sel2 is not None else None
        if need1[key] <= 0 and not (key2 in items and need2[key2] > 0):
            continue
        light = set_lighting(seed) if LIGHT_RAND else None
        if need1[key] > 0:
            _, info = expert_episode(seed, record=False)
            print(f"[fr2-build] seed {seed} single {key}: {'kept' if info.get('ok') else 'dropped'} "
                  f"{info.get('fail_reason') or ''}", flush=True)
            if info.get("ok"):
                need1[key] -= 1
                doc["cases"].append({"id": f"single_s{seed}", "kind": "single", "seed": seed, "light": light,
                                     "stages": [fr2_stage(info)],
                                     "expert": {k: info.get(k) for k in ("place_dist_m", "tilt_deg", "others_moved_m")}})
                save()
        if not (key2 in items and need2[key2] > 0):
            continue
        snap, info1 = expert_episode(seed, record=False, stop_at_backoff=True)
        if snap is None or not info1.get("ok"):
            print(f"[fr2-build] seed {seed} chain {key} -> {key2}: first item failed "
                  f"{info1.get('fail_reason') or ''}", flush=True)
            continue
        _, info2 = expert_episode(seed, record=False, start=snap)
        print(f"[fr2-build] seed {seed} chain {key} -> {info2.get('target')}: "
              f"{'kept' if info2.get('ok') else 'dropped'} {info2.get('fail_reason') or ''}", flush=True)
        # kept when the expert set the first item down and plans the second (its request text): the expert's own
        # path from the backed-off pose often knocks the first item or a neighbour (2026-12-09: 5 of 6 seeds, 2-32 cm),
        # which says nothing about the request, so its result is only recorded
        if info2.get("task") and info2.get("target") == key2:
            need2[key2] -= 1
            doc["cases"].append({"id": f"chain_s{seed}", "kind": "chain", "seed": seed, "light": light,
                                 "stages": [fr2_stage(info1), fr2_stage(info2)],
                                 "expert_second": {"ok": bool(info2.get("ok")),
                                                   "fail_reason": info2.get("fail_reason") or None}})
            save()
    save()
    short = {k: v for k, v in {**{f"single {k}": n for k, n in need1.items()},
                               **{f"chain {k}": n for k, n in need2.items()}}.items() if v > 0}
    print(f"[fr2-build] {len(doc['cases'])} cases -> {args.fr2_build}" + (f"; still missing {short}" if short else ""),
          flush=True)


def fr2_policy_stage(agent, local, seed, stage, steps):
    """One request to the policy in the scene as it stands; scored against the scene at the start of the request."""
    n_t = int(stage["item"])
    p0 = np.array(item_positions()[0], float)
    on0 = [bool(p0[n, 1] >= FRONT_Y) for n in range(len(ITEM_PATHS))]
    track = {"z_max": float(p0[n_t, 2])}

    def place_cam():
        eye, fwd = head_pose()
        XformPrim("/World/head_cam").set_world_poses(positions=np.array([eye]),
                                                     orientations=np.array([look_at_quat(eye, eye + fwd)]))

    def observe():
        return q_full(), [grab_head()]

    def apply(q):
        q = np.asarray(q, float).copy()
        q[:len(NAMES)] = np.clip(q[:len(NAMES)], lo_all, hi_all)
        q[idx[PAN]] = float(np.clip(q[idx[PAN]], *PAN_LIM))
        q[idx[TILT]] = float(np.clip(q[idx[TILT]], *TILT_LIM))
        tgt[:] = q
        send(tgt)
        place_cam()
        for _ in range(DEC):
            simulation_app.update()
        track["z_max"] = max(track["z_max"], float(item_positions()[0][n_t, 2]))

    place_cam()
    for _ in range(3):
        simulation_app.update()
    t0 = time.time()
    err = None
    try:
        published = agent.episode(stage["task"], steps, args.exec_steps, observe, apply,
                                  **({"seed": seed} if local else {}))
    except (RuntimeError, TimeoutError, ValueError, OSError) as exc:
        published, err = None, repr(exc)
    for _ in range(int(0.5 * HZ)):  # settle with the last targets
        send(tgt)
        for _ in range(DEC):
            simulation_app.update()
    pf, qf = item_positions()
    tilt = float(np.degrees(np.arccos(np.clip(1.0 - 2.0 * (qf[n_t, 1] ** 2 + qf[n_t, 2] ** 2), -1.0, 1.0))))
    others = [n for n in range(len(ITEM_PATHS)) if n != n_t]
    moved = float(np.max(np.linalg.norm(pf[others, :2] - p0[others, :2], axis=1)))
    dz = float(pf[n_t, 2] - p0[n_t, 2])
    on_front = bool(pf[n_t, 1] >= FRONT_Y and abs(dz) < 0.02)
    wrong = any(pf[n, 1] >= FRONT_Y and abs(pf[n, 2] - p0[n, 2]) < 0.02 and not on0[n] for n in others)
    valid = bool(np.isfinite(pf).all() and np.isfinite(qf).all() and err is None and published == steps)
    reason = ("transport_error" if err else "invalid_sim_state" if not valid else
              "wrong_item_on_counter" if wrong else "target_not_delivered" if not on_front else
              "target_tilt" if tilt > 20.0 else "neighbor_displaced" if moved > OTHERS_OK_M else None)
    return {"target": stage["target"], "side": stage["side"], "grasp": stage["grasp"], "task": stage["task"],
            "success": reason is None, "valid": valid, "reason": reason, "error": err, "published_steps": published,
            "on_front_counter": on_front, "tilt_deg": round(tilt, 1), "item_dz_m": round(dz, 3),
            "lifted_m": round(track["z_max"] - float(p0[n_t, 2]), 3),
            "item_moved_m": round(float(np.linalg.norm(pf[n_t, :2] - p0[n_t, :2])), 3),
            "others_moved_m": round(moved, 4), "wrong_item_on_counter": wrong, "wall_s": round(time.time() - t0, 1)}


def fr2_case_scene(seed, stage):
    """The seed's layout, robot hanging at the stand (as the expert and the training episodes start)."""
    sel = reach_target(seed)
    if sel is None or sel[2] != stage["target"] or int(sel[3]) != int(stage["item"]):
        raise SystemExit(f"case seed {seed}: the layout no longer gives {stage['target']}#{stage['item']} "
                         "(the case file was made with other code or switches)")
    setup_eval_scene({"pos": sel[0], "yaw": sel[1]})


def fr2_run():
    with open(args.fr2_cases, encoding="utf-8") as f:
        doc = json.load(f)
    if doc.get("schema") != FR2_SCHEMA:
        raise SystemExit(f"{args.fr2_cases}: not a {FR2_SCHEMA} file")
    sc = doc["scene"]
    if sc["layout"] != args.layout or abs(sc["counter_top_m"] - args.counter_top) > 1e-6:
        raise SystemExit(f"case file scene {sc['layout']} / counter {sc['counter_top_m']}: run with the same "
                         "--layout and --counter-top")
    diff = {k: (v, os.environ.get(k)) for k, v in doc["switches"].items() if os.environ.get(k) != v}
    if diff:
        raise SystemExit(f"set the case file's switches as they were (file, now): {diff}")
    contract = bundle_contract(args.fr2_bundle) if args.fr2_bundle else doc.get("bundle")
    if contract and contract_problems(contract):
        raise SystemExit("bundle vs sim: " + "; ".join(contract_problems(contract)))
    if head_cam is None or not args.results_json:
        raise SystemExit("FR2 cases need the head camera and --results-json")
    kinds = [k for k in args.fr2_kinds.split(",") if k]
    if not set(kinds) <= {"single", "chain_expert", "chain_policy"}:
        raise SystemExit("--fr2-kinds: single, chain_expert, chain_policy")
    local = bool(args.port)
    if local:
        from shop2_local_policy import LocalPolicy
        agent = LocalPolicy(args.port, len(ALL))
    else:
        from jetson_eval_transport import JetsonAgent
        if not (args.agent_profile and args.agent_version):
            raise SystemExit("--agent-url needs --agent-profile and --agent-version")
        agent = JetsonAgent(args.agent_url, args.agent_profile, args.agent_version, ALL, ["camera1"], args.agent_namespace)
    done = set()
    if args.resume and os.path.exists(args.results_json):
        with open(args.results_json, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done.add((r["case"], r["kind"]))
                except (ValueError, KeyError):
                    pass
    steps = int(round(args.episode_seconds * HZ))
    runs = [(c, k) for c in doc["cases"] for k in kinds
            if (k == "single") == (c["kind"] == "single") and (c["id"], k) not in done]
    print(f"[fr2] {len(runs)} runs of {args.fr2_cases} ({', '.join(kinds)}); policy "
          f"{(contract or {}).get('id')} {(contract or {}).get('version')}", flush=True)
    try:
        for i, (case, kind) in enumerate(runs):
            seed = int(case["seed"])
            if LIGHT_RAND:
                set_lighting(seed)
            CONTACT_PAIRS.clear()
            stages, note = [], None
            if kind == "chain_expert":
                snap, info1 = expert_episode(seed, record=False, stop_at_backoff=True)
                if snap is None or not info1.get("ok") or info1.get("target") != case["stages"][0]["target"]:
                    note = "expert_first_failed: " + str(info1.get("fail_reason") or info1.get("target"))
                else:
                    stages.append(fr2_policy_stage(agent, local, seed, case["stages"][1], steps))
            else:
                fr2_case_scene(seed, case["stages"][0])
                for stage in case["stages"]:
                    print(f"[fr2] {i + 1}/{len(runs)} {case['id']} {kind} stage {len(stages) + 1}: {stage['task']}",
                          flush=True)
                    stages.append(fr2_policy_stage(agent, local, seed, stage, steps))
            valid = note is None and all(s["valid"] for s in stages)
            last = stages[-1] if stages else case["stages"][-1]
            # flat fields as the old FR2 rows (seed/target/side/grasp/success/valid/reason): the web's Shopkeeper FR2 list
            # (src/services/shopkeeper_eval.py) reads logs/eval_simtest_shop2_*.episodes.jsonl keyed by seed, so write one
            # file per kind
            row = {"case": case["id"], "kind": kind, "seed": seed, "target": last["target"], "side": last["side"],
                   "grasp": last["grasp"], "task": last["task"],
                   "reason": note.split(":")[0] if note else next((s["reason"] for s in stages if s["reason"]), None), "profile": args.agent_profile,
                   "version": args.agent_version, "transport": "local" if local else "jetson",
                   "valid": valid, "success": bool(valid and all(s["success"] for s in stages)), "note": note,
                   "stages": stages, "scene": sc, "episode_seconds": args.episode_seconds,
                   "exec_steps": args.exec_steps}
            print(f"[fr2] {i + 1}/{len(runs)} {case['id']} {kind}: {'OK' if row['success'] else 'FAIL'} "
                  f"{[(s['target'], s['reason']) for s in stages]} {note or ''}", flush=True)
            with open(args.results_json, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
    finally:
        if not local:
            agent.close()
    print("[fr2] done", flush=True)


def setup_eval_scene(ep):
    """Items of the episode, robot at the stand with arms hanging (as the reach expert starts its recording)."""
    tray_prim.set_world_poses(positions=np.array([[0.0, 0.0, -5.0]]))
    set_items(ep["pos"], ep["yaw"])
    place_robot(STAND)
    tgt[:] = [HOME.get(n, 0.0) for n in ALL]
    send(tgt, teleport=True)
    for _ in range(30):
        simulation_app.update()
    set_items(ep["pos"], ep["yaw"])
    for _ in range(40):
        simulation_app.update()


def chat():
    """Live scene as a ROS 2 peer of the Jetson agent (as dual_orca_shop_sim.py --chat): the user types a request in the
    Jetson frontend /chat, the agent publishes /yellowarm_sim/joint_command (46 joints) and this loop applies one per
    25 Hz step; joint_states (+ camera1 every --image-every steps) echo the last executed command so the agent infers
    the next chunk while the robot moves. Console: `reset` = next seed's layout, `quit`."""
    import queue
    import threading

    from jetson_eval_transport import JetsonLiveLink

    if head_cam is None:
        raise SystemExit("--chat needs the head camera (no --no-img)")
    link = JetsonLiveLink(ALL, ["camera1"])
    typed = queue.Queue()
    threading.Thread(target=lambda: [typed.put(line.strip().lower()) for line in sys.stdin], daemon=True).start()
    seed = [args.seed]

    def place_cam():
        eye, fwd = head_pose()
        XformPrim("/World/head_cam").set_world_poses(positions=np.array([eye]),
                                                     orientations=np.array([look_at_quat(eye, eye + fwd)]))

    def reset():
        while True:
            ep = eval_task(seed[0])
            seed[0] += 1
            if ep is not None:
                break
        setup_eval_scene(ep)
        place_cam()
        link.clear_commands()
        print(f"[chat] scene ready (seed {seed[0] - 1}); request of this layout, paste it in the Jetson /chat page:\n"
              f"  {ep['task']}", flush=True)

    reset()
    period, step, deadline = 1.0 / HZ, 0, time.monotonic()
    prof = {"n": 0, "cmds": 0, "t0": time.monotonic()}
    try:
        while simulation_app.is_running():
            while not typed.empty():
                word = typed.get()
                if word == "reset":
                    reset()
                elif word in ("quit", "exit", "q"):
                    return
            for _ in range(64):
                link.spin()
            command = link.pop_command()
            if command is not None:
                prof["cmds"] += 1
                unknown = set(command) - set(ALL)
                if unknown:
                    raise ValueError(f"Jetson command has joints the robot lacks: {sorted(unknown)[:3]}")
                q = np.array([command.get(n, tgt[i]) for i, n in enumerate(ALL)], float)
                q[:len(NAMES)] = np.clip(q[:len(NAMES)], lo_all, hi_all)
                q[idx[PAN]] = float(np.clip(q[idx[PAN]], *PAN_LIM))
                q[idx[TILT]] = float(np.clip(q[idx[TILT]], *TILT_LIM))
                tgt[:] = q
            send(tgt)
            place_cam()
            for _ in range(DEC):
                simulation_app.update()
            for _ in range(64):
                link.spin()
            images = [grab_head()] if step % max(1, args.image_every) == 0 else None
            link.publish(q_full(), images, echo=True)
            prof["n"] += 1
            if time.monotonic() - prof["t0"] >= 5.0:
                dt = time.monotonic() - prof["t0"]
                print(f"[chat] {prof['n'] / dt:.1f} Hz (target {HZ:g}); Jetson commands {prof['cmds']}, "
                      f"queued {len(link.commands)}", flush=True)
                prof.update(n=0, cmds=0, t0=time.monotonic())
            step += 1
            deadline += period
            time.sleep(max(0.0, deadline - time.monotonic()))
            if deadline < time.monotonic() - 1.0:
                deadline = time.monotonic()
    finally:
        link.close()


def still_check():
    """Debug: does anything move the items before the hand is there? Scene of --seed, (1) robot held still, (2) the arm
    raised hang -> pose_1 -> pose_2 along the expert's path; prints every item that moved more than 3 mm after each stage."""
    import shop2_reach as SRCH

    ep = eval_task(args.seed, args.target)
    if ep is None:
        print(f"[still] seed {args.seed}: no valid grasp plan", flush=True)
        return
    setup_eval_scene(ep)
    pos0 = item_positions()[0].copy()

    def report(stage):
        p = item_positions()[0]
        d = np.linalg.norm(p - pos0, axis=1)
        moved = [(ITEM_KEY[n], n, round(100 * float(d[n]), 1)) for n in np.argsort(-d) if d[n] > 0.003]
        print(f"[still] {stage}: target {ep['key']}#{ep['n_t']} moved {100 * float(d[ep['n_t']]):.1f} cm; "
              f"items moved >3 mm: {moved[:8]}", flush=True)
        report_item_contacts(stage)

    for _ in range(100):
        send(tgt)
        for _ in range(DEC):
            simulation_app.update()
    report("robot still 4 s")
    rch = REACH["reach"]
    side = ep["side"]
    centre = np.r_[pos0[ep["n_t"], :2] - STAND, TOP + S.SIDE_Z.get(ep["key"], 0.0)]
    key = ep["key"]
    fp, h = TYPES[key][1], TYPES[key][2]
    plan = (rch.plan_top(side, centre[:2], TOP, TOP + h)[0] if ep["grasp"] == "top" else
            rch.plan(side, centre, float(np.mean(fp) / 2), floor_z=TOP, top_z=TOP + h)[0])
    if plan is None:
        print("[still] no valid grasp plan after settling", flush=True)
        return
    hang = {sd: np.array([HOME[n] for n in KIN.chain(sd)]) for sd in SIDES}
    idle = {sd: np.r_[hang[sd], 0.0] for sd in SIDES}
    for name, pts in (("pose_1", step_hang_pose1(hang[side], plan["pose_1"])), ("pose_2", [plan["pose_1"], plan["pose_2"]])):
        for q in SRCH.path_traj(pts, HZ, P.V_ARM, min_s=1.0):
            control_step(a14(side, q, 0.0, idle))
        for _ in range(10):
            control_step(a14(side, pts[-1], 0.0, idle))
        report(f"arm at {name}")


REACH = {}


def main():
    if args.still_check:
        still_check()
        return simulation_app.close()
    if args.chat:
        chat()
        return simulation_app.close()
    if args.fr2_build:
        fr2_build()
        return simulation_app.close()
    if args.agent_url or args.port:
        fr2_run() if args.fr2_cases else evaluate_policy()
        if not args.headless:
            while simulation_app.is_running():
                simulation_app.update()
        return simulation_app.close()
    if args.reach and not args.record:  # GUI check: episodes until the window closes
        i = 0
        while simulation_app.is_running():
            reach_episode(args.seed + i)
            i += 1
        return simulation_app.close()
    episode_fn = reach_episode if args.reach else run_episode  # --reach --record: the reach expert's data
    if args.author:
        return author()
    if args.replay:
        return replay()
    if args.jprobe:
        return jprobe()
    if args.probe is not None:
        return probe()
    if args.record:
        os.makedirs(args.record, exist_ok=True)
    tries = args.tries or max(args.episodes * 4, args.episodes + 3)
    saved = 0
    if args.resume and args.record:
        saved = len([f for f in os.listdir(args.record) if f.startswith("episode_") and f.endswith(".npz")])
        print(f"[resume] {saved} episodes already in {args.record}; numbering goes on from there", flush=True)
    for i in range(tries):
        if saved >= args.episodes:
            break
        seed = args.seed + i
        t0 = time.time()
        light = set_lighting(seed) if LIGHT_RAND else None
        rec, info = episode_fn(seed)
        if light is not None and isinstance(info, dict):
            info["light"] = light
        res = info if isinstance(info, dict) else {"ok": False, "fail_reason": info, "seed": seed}
        print(f"[ep {seed}] {'OK' if rec else 'FAIL'} {res.get('fail_reason', '')} {time.time() - t0:.0f}s", flush=True)
        if args.results_json:
            open(args.results_json, "a", encoding="utf-8").write(json.dumps(res) + "\n")
        if rec is not None:
            saved += 1
            if args.record:
                save_episode(rec, os.path.join(args.record, f"episode_{saved - 1:04d}.npz"), info)
    print(f"[done] {saved}/{args.episodes} saved", flush=True)
    if not args.headless:
        while simulation_app.is_running():
            simulation_app.update()
    simulation_app.close()


if __name__ == "__main__":
    main()
