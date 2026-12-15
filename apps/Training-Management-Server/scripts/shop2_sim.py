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
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_capture import (  # noqa: E402
    DEFAULT_CRITERIA, SHOP2_CRITERIA, EvalRecorder, end_state_failure, keep_rerun, parse_criteria, resume_rows, role_of,
    row_case,
)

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
parser.add_argument("--depth-memory", action="store_true",
                    help="reach: record aligned head depth and the overhead map built during the initial head scan")
parser.add_argument("--scene-labels", action="store_true",
                    help="reach: per frame, record every item's pose in the robot root frame and its 2D box in the head "
                         "image (SIM-ONLY ground truth: labels / teacher targets, or the reference a perception model "
                         "such as LocateAnything or SAM 3D is checked against; the real robot has no such input)")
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
parser.add_argument("--layout", default="grid", choices=("half", "row", "grid", "rand"),
                    help="half: 3 items per type, the column next to the bay (user 2026-12-04: half the items; the "
                         "outer column is parked under the floor); row: the picked slot's 6 items in one row along the "
                         "wing (items in front of the target: the forearm hits them); grid: 2 columns x 3 rows as built; "
                         "rand (user 2026-12-09, benchmark): 3-6 items per type at random spots inside that type's zone, "
                         "the target any item of the type in reach (not the one nearest the edge)")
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
parser.add_argument("--agent-cameras", default="camera1",
                    help="policy image inputs, in the bundle's camera order (manifest.json cameras): camera1 = head RGB, "
                         "camera1_depth = head depth as the dataset's grey video (shop2_depth.depth_rgb)")
parser.add_argument("--depth-range", default="0.2,2.0",
                    help="camera1_depth: near,far metres of the grey scale (the dataset's meta/sources.json encoding)")
parser.add_argument("--depth-min-valid", type=float, default=0.0,
                    help="camera1_depth: nearer than this (m) counts as no depth (the dataset's encoding min_valid_m)")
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
parser.add_argument("--fr2-cover-per", type=int, default=4, help="fr2-cover: cases per (item, arm) of the 1st request")
parser.add_argument("--fr2-cover", action="store_true",
                    help="fr2-build (user 2026-12-11, 'bao quát hết các edge case'): two-request cases, --fr2-cover-per per "
                         "(item, arm), every item and arm under every light category (see fr2_build_cover)")
parser.add_argument("--fr2-bundle", default="", help="GR00T bundle folder (manifest.json): fr2-build copies its I/O "
                                                     "contract into the case file, fr2-cases checks the sim against it")
parser.add_argument("--fr2-cases", default="", help="with --port or --agent-url: run the policy on this case file")
parser.add_argument("--fr2-kinds", default="single,chain_expert,chain_policy",
                    help="fr2-cases: which runs (single, chain_expert, chain_policy)")
parser.add_argument("--bt-version", type=int, default=1, choices=(1, 2),
                    help="--fr2-agent classic_bt / bt_vlm (user 2026-12-12): 1 = the expert's skill as it is; 2 = the arm "
                         "that set the last item down lifts straight up off the counter before it goes home")
parser.add_argument("--fr2-agent", default="policy", choices=("policy", "classic_bt", "bt_vlm"),
                    help="fr2-cases (user 2026-12-12): who answers the requests. policy: --port / --agent-url; classic_bt / "
                         "bt_vlm: the PRD's baselines, a behaviour tree on the head RGB-D camera running the expert's "
                         "hand-written skill (BtAgent; bt_vlm finds the item with vlm_client)")
parser.add_argument("--fr2-score", default="stages", choices=("stages", "final"),
                    help="fr2-cases (user 2026-12-10): stages = follow every control step like --bench (step reach / "
                         "grasp / lift / carry / place / release, failure class FC01-FC08, cause; stops once the "
                         "request has failed); final = the old check of the end state only")
# benchmark (user 2026-12-09): fixed scene sets per suite, like the shelf task's benchmarks/<task>/<version>/<split>
parser.add_argument("--bench-build", default="", help="write a benchmark split here (manifest.json + scenes/<suite>.jsonl);"
                    " needs --layout rand; items from --fr2-items")
parser.add_argument("--bench-split", default="dev", choices=("dev", "test"), help="bench-build: dev (screening) or test")
parser.add_argument("--bench-version", default="v1", help="bench-build: benchmark version name")
parser.add_argument("--bench-suites", default="S01,S02,R2,R3,C1", help="suites to build / run (comma list)")
parser.add_argument("--bench-per", type=int, default=0, help="bench-build: scenes per (item, arm) in S01 (0: dev 2, test 1)")
parser.add_argument("--bench", default="", help="with --port or --agent-url: run the policy on this benchmark split folder")
parser.add_argument("--bench-items", default="", help="bench: only scenes whose last request is one of these items")
parser.add_argument("--bench-arms", default="", help="bench: only scenes whose last request is on these arms (left,right)")
parser.add_argument("--bench-limit", type=int, default=0, help="bench: at most this many scenes per suite (0: all)")
parser.add_argument("--capture", default="", help="policy evals: record every failed case here, from its start until 5 s after "
                                                  "the failure (the policy keeps running); pack with eval_package.py. With --resume, "
                                                  "failed cases without a recording are run again")
parser.add_argument("--main-criteria", default=",".join(SHOP2_CRITERIA),
                    help="--bench / --fr2-cases: a request fails, and its scene ends at once, when one of these fails. item = right "
                         "item, grasp = first grasp lifts it, hold = not dropped, neighbors = other items not moved, place = stands "
                         "on the counter, finish = delivered in time")
parser.add_argument("--extra-criteria", default="", help="secondary criteria: a failure is noted, the scene goes on and may still "
                                                         "pass. A criterion in neither list is not scored")
parser.add_argument("--capture-cams", default="head", help="capture views, side by side: head and/or outside (one more camera: "
                                                           "more GPU memory)")
args, _ = parser.parse_known_args()
try:
    CRIT = parse_criteria(args.main_criteria, args.extra_criteria)
except ValueError as exc:
    parser.error(str(exc))
if CRIT != DEFAULT_CRITERIA and not (args.bench or (args.fr2_cases and args.fr2_score == "stages")):
    parser.error("--main-criteria / --extra-criteria need --bench or --fr2-cases with --fr2-score stages")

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
# SHOP2_SCENE=bay150 (Dung 2026-12-12, TwinBelt robot): the wider shop of build_twinbelt_shop.py. Unset: the 1.30 m shop.
_SCENE = os.environ.get("SHOP2_SCENE", "").strip()
_SCENE = f"_{_SCENE}" if _SCENE else ""
GROCERY = os.path.join(ROOT, "robot-resource", "grocery_props", f"grocery_shop{_SCENE}.usda")
LAYOUT = json.load(open(os.path.join(ROOT, "robot-resource", "grocery_props", f"grocery_shop_layout{_SCENE}.json")))
# SHOP2_ROBOT_USD: another USD of the same robot (same prims / joints / cameras), e.g. a decimated-mesh copy that renders
# faster. Unset = the embodiment's USD.
ROBOT_USD = os.environ.get("SHOP2_ROBOT_USD", "").strip() or str(E.path.parent / E.spec["usd"])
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
# SHOP2_CROWD_RETRY=1 (user 2026-12-09: "items too close together: run the seed with both the top and the side grasp,
# keep the one that succeeds"): when the target stands closer than SHOP2_CROWD_GAP (m, surface to surface, layout) to
# another item, a failed run of the preferred grasp is run again on the same seed with the other grasp; the first OK
# run is saved. Default off.
CROWD_RETRY = os.environ.get("SHOP2_CROWD_RETRY", "") == "1"
CROWD_GAP = float(os.environ.get("SHOP2_CROWD_GAP", "0.03"))
FORCE_GRASP = [None]  # "top" / "side": the grasp order of the next _reach_episode (crowd retry); None = --grasp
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



def light_params(r, band):
    """Benchmark lighting of one case (stored in the scene file, so a re-run gets the same light). band dev: moderate
    changes around the training light; test: extremes (very dim or very bright, low hard key light). 35 % (test 50 %)
    warm (yellow)."""
    warm = bool(r.random() < (0.5 if band == "test" else LIGHT_WARM))
    if band == "test":
        d_int = float(r.uniform(150.0, 300.0) if r.random() < 0.5 else r.uniform(1400.0, 2500.0))
        k_int, el = float(r.uniform(1500.0, 4000.0)), float(r.uniform(15.0, 35.0))
    else:
        d_int = float(np.exp(r.uniform(np.log(400.0), np.log(1100.0))))
        k_int, el = (0.0 if r.random() < 0.3 else float(r.uniform(300.0, 1500.0))), float(r.uniform(35.0, 80.0))
    return {"band": band, "warm": warm, "dome_intensity": round(d_int),
            "dome_kelvin": round(float(r.uniform(2200.0, 3200.0) if warm else r.uniform(3200.0, 7500.0))),
            "key_intensity": round(k_int), "key_kelvin": round(float(r.uniform(2000.0, 3000.0) if warm else
                                                                         r.uniform(2700.0, 6500.0))),
            "key_angle_deg": round(float(r.uniform(0.5, 8.0)), 1), "key_elev_deg": round(el),
            "key_azim_deg": round(float(r.uniform(0.0, 360.0)))}


def apply_light(p):
    """Set a light_params() dict; None: the training light (dome 700, white, no key light)."""
    stage_ = omni.usd.get_context().get_stage()
    dome = UsdLux.LightAPI(stage_.GetPrimAtPath("/World/dome"))
    key = UsdLux.DistantLight.Define(stage_, "/World/key_light")
    if p is None:
        dome.CreateIntensityAttr().Set(700.0)
        dome.CreateEnableColorTemperatureAttr().Set(False)
        key.CreateIntensityAttr().Set(0.0)
        return
    dome.CreateIntensityAttr().Set(float(p["dome_intensity"]))
    dome.CreateEnableColorTemperatureAttr().Set(True)
    dome.CreateColorTemperatureAttr().Set(float(p["dome_kelvin"]))
    key.CreateIntensityAttr().Set(float(p["key_intensity"]))
    key.CreateAngleAttr().Set(float(p["key_angle_deg"]))
    key.CreateEnableColorTemperatureAttr().Set(True)
    key.CreateColorTemperatureAttr().Set(float(p["key_kelvin"]))
    UsdGeom.XformCommonAPI(key.GetPrim()).SetRotate(Gf.Vec3f(0.0, 90.0 - float(p["key_elev_deg"]),
                                                             float(p["key_azim_deg"])),
                                                    UsdGeom.XformCommonAPI.RotationOrderXYZ)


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
if not LAYOUT.get("cabinet"):  # SHOP2_SCENE=cabinet150: two open cabinets with their own colliders instead of the wings (2026-12-13)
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
# SHOP2_BASE_YAW=1 (Dung 2026-12-12: "robot giờ xoay ngang dock được. 2 bên shop lúc lấy đồ bạn cho xoay robot"; the
# embodiment needs base_yaw_joint): the robot turns on its dock to face the wanted item, grasps it from the top straight
# ahead, lifts it, turns back to the front and sets it down there. Off: the fixed robot as before (YAW stays 0).
BASE_YAW = os.environ.get("SHOP2_BASE_YAW", "0") == "1"
YAW_J = "base_yaw_joint"
YAW = [0.0]  # rad: the dock yaw the arm plans in (robot frame = turned with the dock)
YAW_WANT = [0.0]  # rad: dock target, rate limited in control_step
YAW_VMAX = 0.6  # rad/s
YAW_LIFT = 0.18  # m: the held item goes this high before the robot turns back with it
YAW_SPOT_R = (0.66, 0.74)  # m from the dock axis: set-down spot straight ahead after turning back (front slab y >= 0.19)


def _rot2(a):
    c, s_ = np.cos(a), np.sin(a)
    return np.array([[c, -s_], [s_, c]])


def to_robot(xy, yaw=None):
    """world xy -> robot frame (STAND, turned by the dock yaw)."""
    return _rot2(-(YAW[0] if yaw is None else yaw)) @ (np.asarray(xy, float)[:2] - STAND)


def to_world(xy, yaw=None):
    return _rot2(YAW[0] if yaw is None else yaw) @ np.asarray(xy, float)[:2] + STAND
if BASE_YAW and YAW_J not in idx:
    raise SystemExit(f"SHOP2_BASE_YAW=1: the embodiment has no {YAW_J}")


def look_at_quat(eye, tgt_):
    m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*tgt_), Gf.Vec3d(0, 0, 1)).GetInverse().ExtractRotationQuat()
    return np.array([m.GetReal(), *m.GetImaginary()])


def make_cam(path, pos, tgt_, fov, res, depth=False):
    cam = RtxCamera(path, translations=np.array(pos, float), orientations=look_at_quat(pos, tgt_))
    c = UsdGeom.Camera(stage.GetPrimAtPath(path))
    ap = c.GetHorizontalApertureAttr().Get()
    c.GetVerticalApertureAttr().Set(ap)
    c.GetFocalLengthAttr().Set(float(ap / (2 * np.tan(np.deg2rad(fov) / 2))))
    c.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 100.0))
    return CameraSensor(cam, resolution=(res, res),
                        annotators=["rgb", "distance_to_image_plane"] if depth else ["rgb"])


def head_pose():
    prim = next(p for p in stage.Traverse() if p.GetName() == "head_camera_link" and p.GetPath().pathString.startswith("/World/robot"))
    M = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
    fwd = np.array(M.TransformDir(Gf.Vec3d(1, 0, 0)), float)
    return np.array(M.ExtractTranslation(), float), fwd / np.linalg.norm(fwd)


eye0, fwd0 = head_pose()
HEAD_REL = eye0 - np.array([0.0, -1.5, 0.0])  # lens at pan 0 / tilt 0 relative to the robot base (the pan axis is near it)
POLICY_CAMS = [c.strip() for c in args.agent_cameras.split(",") if c.strip()]
if not POLICY_CAMS or len(set(POLICY_CAMS)) != len(POLICY_CAMS) or set(POLICY_CAMS) - {"camera1", "camera1_depth"}:
    parser.error("--agent-cameras: camera1 and/or camera1_depth, no repeats")
DEPTH_RANGE = tuple(float(x) for x in args.depth_range.split(","))
if len(DEPTH_RANGE) != 2 or not 0 <= DEPTH_RANGE[0] < DEPTH_RANGE[1]:
    parser.error("--depth-range: near,far with 0 <= near < far")
head_cam = None if args.no_img else make_cam("/World/head_cam", eye0, eye0 + fwd0, 49.5, args.img_size,
                                             depth=args.depth_memory or "camera1_depth" in POLICY_CAMS
                                             or args.fr2_agent != "policy")
if args.depth_memory:
    if args.no_img or not args.reach:
        parser.error("--depth-memory requires --reach and the head camera")
    from shelf_perception import intrinsics
    from shop2_depth import CounterMemory, depth_mm

    head_prim = stage.GetPrimAtPath("/World/head_cam")
    head_optics = UsdGeom.Camera(head_prim)
    depth_k = intrinsics(args.img_size, args.img_size, head_optics.GetFocalLengthAttr().Get(),
                         head_optics.GetHorizontalApertureAttr().Get())
    depth_memory = CounterMemory(BAY_HALF, TOP, args.img_size)
    DEPTH_STRIDE = max(1, int(os.environ.get("SHOP2_DEPTH_STRIDE", "1")))
if args.scene_labels:
    if args.no_img or not args.reach:
        parser.error("--scene-labels requires --reach and the head camera")
    from shelf_perception import intrinsics, quat_to_rot

    head_prim = stage.GetPrimAtPath("/World/head_cam")
    head_optics = UsdGeom.Camera(head_prim)
    label_k = intrinsics(args.img_size, args.img_size, head_optics.GetFocalLengthAttr().Get(),
                         head_optics.GetHorizontalApertureAttr().Get())
CAPTURE_CAMS = [c.strip() for c in args.capture_cams.split(",") if c.strip()]
if not CAPTURE_CAMS or set(CAPTURE_CAMS) - {"head", "outside"}:
    parser.error("--capture-cams: head and/or outside")
if args.capture and not (args.port or args.agent_url):
    parser.error("--capture records policy evaluations: needs --port or --agent-url")
if args.capture and args.fr2_cases and args.fr2_score == "final":
    parser.error("--capture needs the failure class and step: --fr2-score stages")
dbg_cam = (make_cam("/World/dbg_cam", (0.0, 2.2, 2.3), (0.0, -0.3, 1.1), 50.0, 640)
           if args.frames or (args.capture and "outside" in CAPTURE_CAMS) else None)
CAP = EvalRecorder(args.capture, HZ) if args.capture else None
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
    yw = float(tgt[idx[YAW_J]]) if YAW_J in idx else 0.0  # the head turns with the dock
    d = np.asarray(point, float) - (BASE + np.r_[_rot2(yw) @ HEAD_REL[:2], HEAD_REL[2]])
    d[:2] = _rot2(-yw) @ d[:2]
    pan = float(np.arctan2(-d[0], d[1]))
    tilt = float(np.arctan2(-d[2], np.hypot(d[0], d[1])))
    return float(np.clip(pan, *PAN_LIM)), float(np.clip(tilt, *TILT_LIM))


# ---------------------------------------------------------------- recording / stepping ----
REC = {"on": False}
# SHOP2_KEEP_FAILS=<dir>: also save episodes that reached the place stage but failed the check (tipped, off the spot,
# others moved) as <dir>/fail_<seed>.npz, with "stage_marks" = frame index at the end of each stage. Debug data only:
# never in a training dataset (the generation runner does not set it).
KEEP_FAILS = os.environ.get("SHOP2_KEEP_FAILS", "").strip()


def stage_mark(label):
    if REC.get("on") and "state" in REC:
        REC.setdefault("marks", []).append((len(REC["state"]), label))
LOG = {"t": 0, "frames": 0}


def grab_head():
    if head_cam is None:
        return np.zeros((args.img_size, args.img_size, 3), np.uint8)
    d, _ = head_cam.get_data("rgb")
    return np.zeros((args.img_size, args.img_size, 3), np.uint8) if d is None else np.ascontiguousarray(d.numpy()[..., :3].astype(np.uint8))


def grab_head_depth():
    """camera1_depth: the head depth of the same render as grab_head(), encoded like the dataset's depth video."""
    from shop2_depth import depth_mm, depth_rgb

    d, _ = head_cam.get_data("distance_to_image_plane")
    depth = (np.zeros((args.img_size, args.img_size), np.float32) if d is None
             else d.numpy().reshape(args.img_size, args.img_size))
    return depth_rgb(depth_mm(depth), DEPTH_RANGE[0], DEPTH_RANGE[1], args.depth_min_valid)


def grab_policy():
    """The policy's images, in --agent-cameras order."""
    return [grab_head() if c == "camera1" else grab_head_depth() for c in POLICY_CAMS]


def capture_image():
    """The --capture-cams views side by side, 640 px each."""
    from PIL import Image

    views = []
    for cam in CAPTURE_CAMS:
        if cam == "head":
            views.append(np.array(Image.fromarray(grab_head()).resize((640, 640))))
        else:
            d, _ = dbg_cam.get_data("rgb")
            views.append(np.zeros((640, 640, 3), np.uint8) if d is None else d.numpy()[..., :3].astype(np.uint8))
    return np.ascontiguousarray(np.concatenate(views, 1))


def settle(n):
    """n control steps with the last targets (recorded when capturing)."""
    for _ in range(n):
        send(tgt)
        for _ in range(DEC):
            simulation_app.update()
        if CAP:
            CAP.step(capture_image)


def robot_root():
    """(R, p) of the articulation root in the world: the robot frame of the scene labels."""
    p, q = art.get_world_poses()
    return quat_to_rot(q.numpy()[0]), p.numpy()[0].astype(np.float64)


def robot_frame(T_world):
    """4x4 world pose -> the same pose in the robot root frame."""
    R, p = robot_root()
    T = np.eye(4)
    T[:3, :3] = R.T @ T_world[:3, :3]
    T[:3, 3] = R.T @ (T_world[:3, 3] - p)
    return T.astype(np.float32)


def scene_labels(cam_w):
    """Per item: (x, y, z, qw, qx, qy, qz) of its base centre in the robot root frame, and its 2D box (u0, v0, u1, v1)
    in the head image in pixels (projected corners of its bounding box, clipped to the image; -1 when it is behind
    the camera or off screen, parked items included). Occlusion is ignored."""
    R, p0 = robot_root()
    P, Q = item_positions()
    pose = np.zeros((len(ITEM_PATHS), 7), np.float32)
    box = np.full((len(ITEM_PATHS), 4), -1.0, np.float32)
    fx, fy, cx, cy = label_k
    Rc, pc = cam_w[:3, :3], cam_w[:3, 3]
    for n in range(len(ITEM_PATHS)):
        Ri = quat_to_rot(Q[n])
        Rr = R.T @ Ri
        w = np.sqrt(max(1e-12, 1.0 + np.trace(Rr))) / 2
        qr = np.array([w, (Rr[2, 1] - Rr[1, 2]) / (4 * w), (Rr[0, 2] - Rr[2, 0]) / (4 * w), (Rr[1, 0] - Rr[0, 1]) / (4 * w)])
        pose[n] = np.r_[R.T @ (P[n] - p0), qr]
        if P[n][2] < TOP - 0.5:  # parked under the floor (--layout half)
            continue
        fp, h = TYPES[ITEM_KEY[n]][1], TYPES[ITEM_KEY[n]][2]
        ex, ey = fp[0] / 2, fp[1] / 2
        corners = np.array([[sx * ex, sy * ey, z] for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, h)])
        cam = (corners @ Ri.T + P[n] - pc) @ Rc  # camera frame: x right, y up, -z forward
        if np.any(cam[:, 2] > -0.02):
            continue
        u = fx * cam[:, 0] / -cam[:, 2] + cx - 0.5
        v = -fy * cam[:, 1] / -cam[:, 2] + cy - 0.5
        b = np.array([u.min(), v.min(), u.max(), v.max()])
        if b[2] < 0 or b[3] < 0 or b[0] >= args.img_size or b[1] >= args.img_size:
            continue
        box[n] = np.clip(b, 0, args.img_size - 1)
    return pose, box


BT_LIFT_HOME_M = 0.08  # BT v2: lift the hand this much straight up off the back-off pose before the way home ...
BT_PULL_HOME_M = 0.15  # ... then pull it this much straight back toward the robot, off the front counter
BT_CLOSE_HOLD_S = float(os.environ.get("SHOP2_BT_CLOSE_HOLD", "0.4"))  # BT skill: hold closed this long before lifting
STEP_SINK = [None]  # BtAgent: control_step hands each step to the FR2 scorer's apply() while a request runs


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
    if YAW_J in idx:  # turning dock: toward YAW_WANT at YAW_VMAX
        cur = tgt[idx[YAW_J]]
        tgt[idx[YAW_J]] = cur + float(np.clip(YAW_WANT[0] - cur, -YAW_VMAX / HZ, YAW_VMAX / HZ))
    if STEP_SINK[0] is not None:  # BT baselines: the request's scorer sends the targets, steps the sim and watches
        if arm14 is not None:
            REC["last_a"] = arm14
        STEP_SINK[0](tgt.copy())
        LOG["t"] += 1
        return
    send(tgt)
    eye, fwd = head_pose()
    if args.depth_memory and (REC["on"] or REC.get("scanning")):
        # Read the pose that produced the latest render before authoring the next pose.
        camera_to_world = np.asarray(UsdGeom.Xformable(head_prim).ComputeLocalToWorldTransform(0)).T
        data, _ = head_cam.get_data("distance_to_image_plane")
        depth = (np.zeros((args.img_size, args.img_size), dtype=np.float32) if data is None
                 else data.numpy().reshape(args.img_size, args.img_size))
        if REC.get("scanning"):
            depth_memory.observe(depth, depth_k, camera_to_world)
        if REC["on"]:
            REC["depth_mm"].append(depth_mm(depth))
            REC["depth_camera_to_world"].append(camera_to_world.astype(np.float32))
            REC["memory_map"].append(depth_memory.cells.copy())  # raw grid; shop2_depth.CounterMemory.image() renders it
    if head_cam is not None:
        XformPrim("/World/head_cam").set_world_poses(positions=np.array([eye]), orientations=np.array([look_at_quat(eye, eye + fwd)]))
    if REC["on"] and args.scene_labels:
        cam_w = np.asarray(UsdGeom.Xformable(head_prim).ComputeLocalToWorldTransform(0)).T
        pose_r, box_r = scene_labels(cam_w)
        REC["obj_pose_robot"].append(pose_r)
        REC["obj_bbox_head"].append(box_r)
        REC["head_camera_to_robot"].append(robot_frame(cam_w))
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
        if args.depth_memory:
            row.append(np.array(Image.fromarray(depth_memory.image()).resize((640, 640))))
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
    if args.layout == "rand":
        rand_zones(np.random.default_rng(int(rng.integers(1 << 31))), slot_type, pos, yaw)
    return slot_type, pos, yaw


RAND_PAD = 0.04  # m: a --layout rand zone is the built cluster's box (item centres) grown by this on every side
RAND_GAP = 0.03  # m: least clearance between two items of a zone (the training layout's HALF_GAP)
# --layout rand targets: items the arm reaches, any of them (not the one nearest the edge). The first build (0.38-0.68 m
# ahead, any column) missed by 5-9 cm in the IK for most targets (2026-12-09): ahead as the training targets (0.42-0.55)
# plus 3 cm, and not past the zone's middle column from the bay.
RAND_REACH = (0.42, 0.58)
RAND_REACH_X = 0.14  # m from the bay edge to the target's centre at most


def item_radius(key):
    """Radius of the circle around an item's footprint (boxes: half the diagonal), for --layout rand spacing."""
    fp = TYPES[key][1]
    return float(np.hypot(*fp) / 2) if fp[0] != fp[1] else float(fp[0] / 2)


def rand_zones(r, slot_type, pos, yaw):
    """--layout rand: in every slot, 3-6 items of its type at random spots of the zone (the built cluster's box, moved
    to the slot), random turn; the rest parked. Items of one type stay together in their own zone."""
    occupied = []
    for s, key in slot_type.items():
        dxy = SLOT_C[s] - BUILD_CENTERS[key]
        pts = np.array(LAYOUT["clusters"][key])[:, :2] + dxy
        lo, hi = pts.min(0) - RAND_PAD, pts.max(0) + RAND_PAD
        rad = item_radius(key)
        lo = np.maximum(lo, [-BAY_HALF - 0.39 + rad, -1.05 + rad])
        hi = np.minimum(hi, [BAY_HALF + 0.39 - rad, 0.57 - rad])
        edge = BAY_HALF + rad + 0.01  # whole item on the wing, 1 cm from the bay edge
        if SLOT_WING[s] == "right":
            lo[0] = max(lo[0], edge)
        else:
            hi[0] = min(hi[0], -edge)
        n_keep = int(r.integers(3, 7))
        placed = []
        if np.any(lo >= hi):
            n_keep = 0
        for _ in range(400):
            if len(placed) == n_keep:
                break
            p = r.uniform(lo, hi)
            if all(np.linalg.norm(p - q) >= rad + other_rad + RAND_GAP for q, other_rad in occupied):
                placed.append(p)
                occupied.append((p, rad))
        ids = [ITEM_KEY.index(key) + i for i in range(6)]
        for i, n in enumerate(ids):
            if i < len(placed):
                pos[n] = [placed[i][0], placed[i][1], TOP + 0.001]
                yaw[n] = float(r.uniform(-np.pi, np.pi))
            else:
                pos[n] = [PARK_X + 0.12 * (n % 12), 0.12 * (n // 12), PARK_Z + 0.001]
                yaw[n] = 0.0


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
        if not k.startswith(side + "_") or not any(t in k for t in ("palm", "link4", "link5", "link6", "tower", "_ip", "_dp")):
            continue
        x, y = _rot2(YAW[0]) @ M[:2, 3] + np.asarray(stand, float)[:2]
        z = M[2, 3]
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
    rest = list(range(4, NCH))  # joint5 .. wrist (6-chain: [4, 5], the U8 forearm version's 7-chain: [4, 5, 6])
    for groups in ([list(range(NCH))], [[2, 3] + rest, [0, 1]], [[0, 2, 3] + rest, [1]], [[3], [0, 2] + rest, [1]]):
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
if NCH > len(COCKED):  # U8 forearm version (+ yellowarm_joint6, 2026-12-12): joint6 at 0 before the wrist
    COCKED = np.r_[COCKED[:-1], np.zeros(NCH - len(COCKED)), COCKED[-1:]]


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
PROMPT_STYLE = os.environ.get("SHOP2_PROMPT", "zones")  # zones (default) | loc | loc_grasp: see zone_task
if PROMPT_STYLE not in ("zones", "loc", "loc_grasp"):
    raise SystemExit(f"SHOP2_PROMPT={PROMPT_STYLE}: zones, loc or loc_grasp")
# loc_grasp (user 2026-12-11): tall cans are taken from the side, the small / crowded items (yakult, coffee, milk,
# snack) from the top: the one grasp each item has in the v3 data
SIDE_PROMPT_KEYS = ("coca_cola", "pepsi", "lime_soda")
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
    for way in waypoints:
        for _ in range(600):
            control_step(None, way[0], way[1])
            if abs(tgt[idx[PAN]] - way[0]) < 0.01 and abs(tgt[idx[TILT]] - way[1]) < 0.01:
                break
        for _ in range(int(0.4 * HZ)):  # a short look at each place
            control_step(None, way[0], way[1])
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
    depth_fields = {}
    if args.depth_memory:
        depth_fields = {
            # SHOP2_DEPTH_STRIDE (default 1): keep every n-th depth pixel; depth_intrinsics are those of the stored
            # image (pixel centres kept). Depth adds only ~25 MB per episode; the RGB is ~300 MB.
            "depth_mm": np.asarray(rec["depth_mm"], np.uint16)[:, ::DEPTH_STRIDE, ::DEPTH_STRIDE],
            "depth_camera_to_world": np.asarray(rec["depth_camera_to_world"], np.float32),
            "depth_intrinsics": np.asarray([depth_k[0] / DEPTH_STRIDE, depth_k[1] / DEPTH_STRIDE,
                                            (depth_k[2] - 0.5) / DEPTH_STRIDE + 0.5,
                                            (depth_k[3] - 0.5) / DEPTH_STRIDE + 0.5], np.float32),
            "memory_cells": np.asarray(rec["memory_map"], np.uint8),  # (T, rows, cols): 0 unknown, 1 table, 2 raised
            "memory_grid": np.array([depth_memory.left, depth_memory.front, depth_memory.cell], np.float32),
        }
    if args.scene_labels:
        depth_fields.update(
            obj_pose_robot=np.asarray(rec["obj_pose_robot"], np.float32),
            obj_bbox_head=np.asarray(rec["obj_bbox_head"], np.float32),
            head_camera_to_robot=np.asarray(rec["head_camera_to_robot"], np.float32),
            head_intrinsics=np.asarray(label_k, np.float32),
            obj_types=np.array(ITEM_KEY),
            obj_size_m=np.array([[*TYPES[k][1], TYPES[k][2]] for k in ITEM_KEY], np.float32),
            robot_root_world=np.r_[np.c_[robot_root()[0], robot_root()[1]], [[0, 0, 0, 1]]].astype(np.float32),
            counter_top_world_z=np.float32(TOP),
        )
    np.savez_compressed(tmp, state=np.asarray(rec["state"], np.float32), state_full=np.asarray(rec["state_full"], np.float32),
                        action=np.asarray(rec["action"], np.float32), action_full=np.asarray(rec["action_full"], np.float32),
                        camera1=np.asarray(rec["camera1"], np.uint8), task=info["task"], fps=HZ,
                        names_full=np.array(ALL), embodiment=E.id, meta=json.dumps(info),
                        stage_marks=json.dumps(rec.get("marks", [])), **depth_fields)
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
        if args.layout == "rand":  # any item of the zone in reach, picked at random (own stream per seed and slot)
            inn = [n for n in ids_ if pos[n, 2] > 0 and RAND_REACH[0] <= pos[n, 1] - STAND[1] <= RAND_REACH[1]
                   and abs(pos[n, 0]) - BAY_HALF <= RAND_REACH_X]
            return int(np.random.default_rng([seed, 5, s_]).choice(inn)) if inn else None
        x_in = min(abs(pos[n, 0]) for n in ids_)  # the column next to the bay (all 6 in --layout row)
        inn = [n for n in ids_ if abs(pos[n, 0]) <= x_in + 0.03 and 0.42 <= pos[n, 1] - STAND[1] <= 0.55]
        return min(inn, key=lambda n: pos[n, 1]) if inn else None

    slots = [s_ for s_ in slot_type if (not target or slot_type[s_] == target) and slot_type[s_] != exclude
             and (not only or slot_type[s_] in only) and (not sides or SLOT_WING[s_] in sides)
             and front(s_) is not None]
    if not slots:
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


def crowd_gap(seed):
    """(surface gap m from the recorded target to the nearest other item on the counter, preferred grasp) in the
    layout of `seed`; (None, None) when the seed has no target."""
    import shop2_reach as SRCH

    sel = reach_target(seed, only=REACH_TARGETS, sides=REACH_SIDES)
    if sel is None:
        return None, None
    pos, _, key, n_t, *_ = sel
    gaps = [float(np.linalg.norm(pos[n, :2] - pos[n_t, :2])) - item_radius(key) - item_radius(ITEM_KEY[n])
            for n in range(len(ITEM_PATHS)) if n != n_t and pos[n, 2] > TOP - 0.5]
    return (min(gaps) if gaps else None), ("top" if key in SRCH.TOP_GRASP_KEYS else "side")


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


def _reach_episode(seed, record=True, stop_at_backoff=False, start=None, pick=None, perceived=None):
    """GUI check of the reach (user 2026-12-03): head sweep, then hang -> pose_1 -> pose_2 -> pre-grasp -> the V of the
    open hand slides along its axis onto the item; the hand closes, holds, opens, and the arm goes back the same way.
    SHOP2_CHAIN: record=False / stop_at_backoff=True run the first item and return the captured scene instead of going
    back to hang; start=<that scene> runs the second item from the live state (no reset)."""
    import shop2_reach as SRCH

    if "reach" not in REACH:
        REACH["reach"] = SRCH.Reach(KIN)
    rch = REACH["reach"]
    live = start is not None or perceived is not None  # no reset: the scene as it stands
    # SHOP2_TARGETS limits the RECORDED item (the chain's unrecorded first item may be any)
    if perceived is not None:
        # BT baselines (BtAgent): item type, arm and spot come from the head camera; planning uses the perceived spot.
        # The skill's own feedback (the item moving in the V, the held item's pose while setting down) follows the item
        # nearest that spot, so a wrong pick shows up as the wrong item moving.
        p_l, q_l = (np.array(a, float) for a in item_positions())
        pos, yaw = p_l, np.array([quat_yaw(q_) for q_ in q_l])
        key, side = perceived["key"], perceived["side"]
        on = [n for n in range(len(ITEM_PATHS)) if pos[n, 2] > TOP - 0.5]
        n_t = min(on, key=lambda n: float(np.linalg.norm(pos[n, :2] - perceived["xy"])))
        pos[n_t, :2] = perceived["xy"]
        if TYPES[key][1][0] != TYPES[key][1][1]:
            yaw[n_t] = float(perceived["yaw"])
        sel = (pos, yaw, key, n_t, side, TYPES[key][1], TYPES[key][2],
               np.r_[np.asarray(perceived["xy"], float) - STAND, TOP + S.SIDE_Z[key]])
    elif pick is not None:  # benchmark build: this item type on this wing (start: from the live scene)
        sel = reach_target(seed, target=pick["target"], sides=(pick["side"],))
    else:
        sel = reach_target(seed, exclude=start["key"] if start is not None else "", only=REACH_TARGETS if record else (),
                           sides=REACH_SIDES if record else ())
    if sel is None:
        return None, {"ok": False, "fail_reason": "no wanted item in reach in this layout", "seed": int(seed),
                      "target": None}
    pos, yaw, key, n_t, side, fp, h, centre = sel
    yaw_now = [float(yaw[n_t])]  # the target's yaw for SHOP2_SNACK_GRASP (layout, then measured when known)
    if not live:
        YAW[0] = YAW_WANT[0] = 0.0
    turn = BASE_YAW and not live
    if turn:  # SHOP2_BASE_YAW: plan in the robot turned to face the item (the item straight ahead)
        c0 = np.asarray(centre[:2], float)
        YAW[0] = float(np.clip(np.arctan2(c0[1], c0[0]) - np.pi / 2, -1.7, 1.7))
        centre = np.r_[to_robot(pos[n_t, :2]), centre[2]]
        yaw_now[0] -= YAW[0]
    if start is not None and perceived is None:  # the live scene: plan from where everything stands now
        pos = np.array(item_positions()[0], float)
        centre = np.r_[to_robot(pos[n_t, :2]), centre[2]]
        yaw_now[0] = quat_yaw(item_positions()[1][n_t]) - YAW[0]
    # user 2026-12-04: round items from the side, boxes from above (human top-grasp data, palm down); --grasp both
    # records both grasps of every item (alternating by seed)
    pref = "top" if key in SRCH.TOP_GRASP_KEYS else "side"
    if K.N_ARM > 5:  # U8 forearm version (sim 2026-12-12): the side grasp tips the can ~32 deg in the hand and pushes
        pref = "top"  # its neighbour 3-6 cm; the top grasp first for every item, the side grasp as the fallback
    other = "side" if pref == "top" else "top"
    order = {"auto": [pref, other], "side": ["side"], "top": ["top"],
             "both": [pref, other] if seed % 2 == 0 else [other, pref]}[args.grasp]
    if turn:  # facing the item: the top grasp straight ahead (the side V is built for a wing at the robot's side)
        order = ["top"]
    if FORCE_GRASP[0] and not live:  # SHOP2_CROWD_RETRY: this run uses one grasp only
        order = [FORCE_GRASP[0]]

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
                yw_ = (quat_yaw(q_o[n_]) if q_o is not None else float(yaw[n_])) - YAW[0]
                ext_ = ITEM_R[k_] if fp_[0] == fp_[1] else (fp_[0] / 2, fp_[1] / 2)
                obs_.append((f"{k_}#{n_}", to_robot(p_o[n_, :2]), yw_, ext_, TOP, TOP + h_))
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
    # zone prompt as in run_episode (reach_target's layout: the first draw of the same seed); SHOP2_PROMPT picks the text
    slot_type = shuffle_layout(np.random.default_rng(seed))[0]
    zones = {w: [slot_type[s_] for s_ in slot_type if SLOT_WING[s_] == w] for w in ("left", "right")}
    task = perceived["task"] if perceived is not None else zone_task(seed, key, "top" if is_top else "side")
    print(f"[reach {seed}] task: {task}", flush=True)
    if not live:  # SHOP2_CHAIN second item / BT: no reset, the scene goes on as it stands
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
    if PLAN_MEASURED and not live:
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
        centre = np.r_[to_robot(pos[n_t, :2]), centre[2]]
        yaw_now[0] = quat_yaw(q_set[n_t]) - YAW[0]
        plan, whys2, _ = make_plan(centre, [mode_used])
        print(f"[reach {seed}] measured plan: item {shift_mm:.1f} mm from the layout, tilt {tl0:.1f} deg; "
              f"{'; '.join(whys2)}", flush=True)
        if plan is None:
            return None, {"ok": False, "fail_reason": "no plan at the settled pose: " + "; ".join(whys2),
                          "seed": int(seed), "target": key}
    # --record: from here every control step is kept (head camera, state, action), as in run_episode
    REC.update({"on": bool(args.record) and record, "state": [], "state_full": [], "action": [], "action_full": [], "camera1": [], "marks": [],
                "last_a": np.zeros(2 * BLK)})
    if args.depth_memory:
        depth_memory.clear()
        REC.update(depth_mm=[], depth_camera_to_world=[], memory_map=[], scanning=True)
    if args.scene_labels:
        REC.update(obj_pose_robot=[], obj_bbox_head=[], head_camera_to_robot=[])
    info = {"seed": int(seed), "task": task, "target": key, "item": int(n_t), "side": side,
            "grasp": "top" if is_top else "side", "stand": [round(float(v), 3) for v in STAND], "zones": zones,
            "base_yaw_rad": round(float(YAW[0]), 4),
            "slot_type": {str(s_): k for s_, k in slot_type.items()}}
    if shift_mm is not None:
        info["plan_measured_shift_mm"] = round(shift_mm, 2)
    if GRASP_BY_WIDTH and not is_top:
        info["grasp_radius_m"] = round(ITEM_R[key], 4)
        info["grasp_obj_offset"] = [round(float(v), 4) for v in K.GRASP_OBJ_OFFSET]
    hang = {sd: np.array([HOME[n] for n in KIN.chain(sd)]) for sd in SIDES}
    idle = {sd: np.r_[hang[sd], 0.0] for sd in SIDES}
    item_w = pos[n_t]
    for way in (aim_angles(np.array([(-1 if side == "left" else 1) * (BAY_HALF + 0.15), -0.15, 1.35])), aim_item(item_w)):
        for _ in range(300):
            control_step(None, *way)
            if abs(tgt[idx[PAN]] - way[0]) < 0.01 and abs(tgt[idx[TILT]] - way[1]) < 0.01:
                break
    pan_t, tilt_t = aim_item(item_w)
    if turn:  # SHOP2_BASE_YAW: the dock turns the robot to face the item, the head keeps it in view
        stage_mark("turn")
        YAW_WANT[0] = YAW[0]
        for _ in range(int((abs(YAW[0]) / YAW_VMAX + 1.0) * HZ)):
            control_step(None, *aim_item(item_w))
        pan_t, tilt_t = aim_item(item_w)
        print(f"[reach] turned to the item: {np.degrees(YAW[0]):+.0f} deg (dock at "
              f"{np.degrees(q_full()[idx[YAW_J]]):+.1f} deg)", flush=True)
    REC["scanning"] = False
    mid = plan.get("leg", [])  # level mode: pose_2 -> pre-grasp through waypoints that keep the arm over the counter
    legs = [("pose_1", step_hang_pose1(hang[side], plan["pose_1"])), ("pose_2", [plan["pose_1"], plan["pose_2"]]),
            ("pre-grasp", [plan["pose_2"], *mid, plan["pre"]])]
    if start is not None:
        info["chain_start"] = "same arm" if start["side"] == side else "other arm"
        q_back = [start["q_back"]]
        if perceived is not None and args.bt_version >= 2:
            # BT v2 (2026-12-12): the straight joint move from the back-off to pose_2 swept the arm sideways over the
            # front counter and tipped the item just set down; lift straight up, then pull straight back toward the
            # robot (-y), the hand turned as it is, and only then go to pose_2
            nm_ = KIN.chain(start["side"])
            pb_, Rb_ = KIN.palm(start["side"], dict(zip(nm_, np.asarray(start["q_back"], float))))
            qh_ = np.asarray(start["q_back"], float)
            way_ = [np.array([0.0, 0.0, BT_LIFT_HOME_M * i / 8]) for i in range(1, 9)]
            way_ += [np.array([0.0, -BT_PULL_HOME_M * i / 10, BT_LIFT_HOME_M]) for i in range(1, 11)]
            # position only: at the back-off the wrist sits past the IK's joint margin (-64 of -65 deg), so the turned
            # hand could not be held and the first step already failed (v2 went home exactly as v1)
            done_, pe_ = np.zeros(3), 0.0
            for d_ in way_:
                qn_, pe_, _ = KIN.ik(start["side"], pb_ + d_, q0=qh_)
                if pe_ > 0.01:
                    break
                qh_ = qn_
                q_back.append(qh_)
                done_ = d_
            info["bt_home_offset_m"] = [round(float(v), 3) for v in done_]
            print(f"[bt] v2 home: {start['side']} hand moved {info['bt_home_offset_m']} m before pose_2 "
                  f"({len(q_back) - 1}/{len(way_)} steps, last IK error {1000 * pe_:.1f} mm)", flush=True)
        if start["side"] == side:  # from the back-off straight to pose_2 (the approved "direct" return's first leg)
            legs = [("pose_2", [*q_back, plan["pose_2"]]), legs[2]]
        else:  # the arm that set the first item down goes home as in its approved return, then the other one reaches
            sp_ = start["side"]
            for leg_, pts in zip(("q_back->pose_2", "pose_2->pose_1", "pose_1->hang"),
                                 ([*q_back, start["pose_2"]], [start["pose_2"], start["pose_1"]],
                                  step_hang_pose1(hang[sp_], start["pose_1"])[::-1])):
                for q in SRCH.path_traj(pts, HZ, P.V_ARM, min_s=1.0):
                    control_step(a14(sp_, q, 0.0, idle), pan_t, tilt_t)
                if perceived is not None:
                    _p, _q = item_positions()
                    _mv = np.linalg.norm(_p[:, :2] - pos[:, :2], axis=1)
                    _j = int(np.argmax(_mv))
                    print(f"[bt] {sp_} arm home {leg_}: most moved {ITEM_KEY[_j]}#{_j} {100 * _mv[_j]:.1f} cm, "
                          f"tilt max {float(np.max(tilt_deg(_q))):.0f} deg", flush=True)
    for name, pts in legs:
        qb = pts[-1]
        traj = SRCH.path_traj(pts, HZ, P.V_ARM, min_s=1.0)
        hits = sum(counter_hit(side, q, STAND) for q in traj[::2])
        for q in traj:
            control_step(a14(side, q, 0.0, idle), pan_t, tilt_t)
        _pt = item_positions()[0][n_t]
        stage_mark("at_pose")
        print(f"[reach] at {name}{' (counter FK hit on the way)' if hits else ''}; item moved "
              f"{np.linalg.norm(_pt[:2] - pos[n_t, :2]) * 100:.1f} cm", flush=True)
        for _ in range(int(0.4 * HZ)):
            control_step(a14(side, qb, 0.0, idle), pan_t, tilt_t)
    for q in plan["approach"]:
        for _ in range(2):  # slow: ~1.6 s for the last 10 cm
            control_step(a14(side, q, 0.0, idle), pan_t, tilt_t)
    q_end = plan["approach"][-1]
    if turn:  # where the hand is vs the plan (the robot frame turned with the dock)
        pl_ = next(p_ for p_ in stage.Traverse() if p_.GetName() == f"{side}_palm"
                   and p_.GetPath().pathString.startswith("/World/robot"))
        pw_ = np.array(UsdGeom.Xformable(pl_).ComputeLocalToWorldTransform(0).ExtractTranslation(), float)
        pk_ = KIN.fk({**HOME, **dict(zip(KIN.chain(side), q_end))})[f"{side}_palm"][:3, 3]
        print(f"[reach] palm at the grasp: sim {np.round(pw_, 3).tolist()}, plan "
              f"{np.round(np.r_[to_world(pk_[:2]), pk_[2]], 3).tolist()}, item {np.round(pos[n_t], 3).tolist()}", flush=True)
    if SIDE_V and not is_top:
        # user 2026-12-05: in until the item sits in the corner of the V (it starts to move), then close. Along the V's
        # bisector u, as far as the V's corner (thumb-index web) is from the item's surface (FK), + 1 cm
        names_ = KIN.chain(side)
        Wv = KIN.fk({**dict(zip(names_, q_end)), **K.grasp_pose(0.0, side)})
        web = 0.5 * (Wv[f"{side}_thumb_mp"][:3, 3] + Wv[f"{side}_index_pp"][:3, 3])
        u = np.asarray(plan["axis"], float) * [1, 1, 0]
        u /= np.linalg.norm(u)
        cxy = to_robot(pos[n_t, :2])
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
        stage_mark("v_in")
        print(f"[reach] V: in {100 * went:.1f} of {100 * t_in:.1f} cm (corner to item {100 * (t_in - SIDE_V_EXTRA):.1f} cm)",
              flush=True)
        q_end = q_
        plan["centre"] = g0 + went * u
    _pt = item_positions()[0][n_t]
    stage_mark("closing")
    print(f"[reach] V on the item; closing (item moved {np.linalg.norm(_pt[:2] - pos[n_t, :2]) * 100:.1f} cm, "
          f"dxy {np.round((_pt[:2] - pos[n_t, :2]) * 100, 1).tolist()} cm)", flush=True)
    n_close = 40 if K.CLOSE_STAGGER else CLOSE_FAST_STEPS if (CLOSE_ON_TOUCH and not is_top) else 20  # in order: slower
    for i in range(1, n_close + 1):
        control_step(a14(side, q_end, i / n_close, idle), pan_t, tilt_t)
    # BT: a short hold; FR2's step scoring calls a hand closed 1.5 s without lifting a missed grasp (BENCH_CLOSED_S)
    for _ in range(int((BT_CLOSE_HOLD_S if perceived is not None else 1.5) * HZ)):
        control_step(a14(side, q_end, 1.0, idle), pan_t, tilt_t)
    p_now = item_positions()[0]
    others = [n for n in range(len(ITEM_PATHS)) if n != n_t]
    d_o = np.linalg.norm(p_now[others, :2] - pos[others, :2], axis=1)
    moved, n_m = float(np.max(d_o)), others[int(np.argmax(d_o))]
    stage_mark("closed")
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
        if turn:  # SHOP2_BASE_YAW: the item ends straight ahead after the turn back; set it down there
            r_ = float(np.clip(np.linalg.norm(np.asarray(centre[:2], float)), *YAW_SPOT_R))
            spots = ((0.0, STAND[1] + r_), (0.0, 0.27), (0.0, 0.25))
        if K.N_ARM > 5 and not is_top:  # U8 forearm version (2026-12-12): the palm-vertical hand does not reach the
            # middle of the front counter (IK scan); toward the arm's side first
            spots = ((sg * 0.20, 0.25), (sg * 0.20, 0.28), (sg * 0.10, 0.25)) + spots
        # SHOP2_SNACK_GRASP: the heading term only aligns the fingers for the grasp; holding it while carrying put the
        # carry out of reach (place carry IK 9.8 mm, sim 2026-12-08), so the held box may turn on the way
        K.DOWN_HEADING = None
        if start is not None:  # SHOP2_CHAIN: not on top of the item set down first (or any other item)
            # BT: where it set the last item down (its own memory), not the sim's item poses
            p_cl = np.array([start["spot_w"]]) if perceived is not None else item_positions()[0][others, :2]
            spots = tuple(s_ for s_ in spots if np.min(np.linalg.norm(p_cl - np.asarray(s_), axis=1)) > CHAIN_SPOT_CLEAR)
        # side grasp low on the item (5 cm): set down from up to 1.5 cm higher if the arm cannot go lower there
        for pdz in ((SRCH.PLACE_DZ,) if is_top else (SRCH.PLACE_DZ, 0.015)):
            for wx, wy in spots:
                spot = np.array([wx - STAND[0], wy - STAND[1], TOP])
                place, pwhy = rch.plan_place(side, q_end, plan["centre"], spot[:2], TOP, top=is_top, place_dz=pdz,
                                             **({"lift": YAW_LIFT} if turn else {}))
                if place is not None:
                    break
            if place is not None:
                break
        if place is None:
            print(f"[reach] no place plan ({pwhy}); putting it back", flush=True)
        else:
            spot_w = np.array([spot[0] + STAND[0], spot[1] + STAND[1]])
            if perceived is not None:  # the BT's memory for its next request (BtAgent.resume)
                REACH["bt_last"] = {"key": key, "side": side, "pose_1": plan["pose_1"], "pose_2": plan["pose_2"],
                                    "spot_w": spot_w, "away": place.get("away")}
            stage_mark("set_down_spot")
            print(f"[reach] set-down spot x {spot_w[0]:+.2f} y {spot_w[1]:.3f} (front counter from y {0.19})", flush=True)

            def release(*parts, final=True):
                """Set-down hold, open and back-off: parts of (arm q, grip, pan, tilt) steps (pan None: follow the item),
                each with a call after it (stage marks, logs) or None. The scorer may end a BT request at any step once
                the item rests on the counter: BtAgent.resume runs every step left from there, instead of jumping to the
                back-off with the hand snapping open. final=False: more of the set-down comes after these parts."""
                seq = [st_ for part, _ in parts for st_ in part]
                if perceived is not None:
                    REACH["bt_last"].update(release=seq, rel_i=0, rel_final=final,
                                            rel_n=REACH["bt_last"].get("rel_n", 0) + 1)
                i = 0
                for part, after in parts:
                    for q, g, pn, tl in part:
                        if perceived is not None:
                            REACH["bt_last"]["rel_i"] = i
                        control_step(a14(side, q, g, idle), *(follow() if pn is None else (pn, tl)))
                        i += 1
                    if after is not None:
                        after()

            up = None
            if SIDE_UPRIGHT and not is_top:
                # user 2026-12-05 (as for the shop data): set it down standing, then open. Carry it over the spot,
                # turn it upright about its centre (from the item's real pose in the hand), lower until it touches,
                # loosen, open, back out (dual_orca_shop_sim.upright_place / upright_retreat)
                for q in place["up"]:
                    for _ in range(2):
                        control_step(a14(side, q, 1.0, idle), *follow())
                stage_mark("lifted")
                print(f"[reach] lifted: item (z cm, tilt deg) {item_state(n_t)}", flush=True)
                for q in place["carry"]:
                    for _ in range(2):
                        control_step(a14(side, q, 1.0, idle), *follow())
                stage_mark("carried")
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
                    stage_mark("down_first")
                    print(f"[reach] down first: item {item_state(n_t)}", flush=True)

                def center_pose():
                    p_, q_ = item_positions()
                    return np.r_[to_robot(p_[n_t, :2]), p_[n_t, 2] + it_h / 2], q_[n_t]

                if SIDE_LOW_FIRST:
                    lp, R_lp, tl_lp = lean_place(side, q_start, center_pose, it_h, TOP, spot=spot[:2])
                    up = ([], lp, R_lp) if lp else None
                    stage_mark("lean_set_down")
                    print(f"[reach] lean set-down: {len(lp)} steps, planned lean {tl_lp:.0f} deg", flush=True)
                else:
                    up = upright_place(side, key, q_start, center_pose, it_h, TOP - 0.004)
                stage_mark("upright_plan")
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
                stage_mark("turned_lowered")
                print(f"[reach] turned + lowered: item {item_state(n_t)}", flush=True)
                # settle on the counter before the hand loosens
                release(([(q_last, 1.0, None, None)] * int(0.3 * HZ), None), final=False)
                p_up = item_positions()[0]
                pan_t, tilt_t = follow()
                q_low = np.asarray(q_last, float)
                q_rel = q_full()[[idx[n] for n in KIN.chain(side)]].astype(float)
                away = upright_retreat(side, q_rel, R_up)
                if perceived is not None:
                    REACH["bt_last"]["away"] = away
                place["away"] = away

                def opened():
                    stage_mark("opened")
                    print(f"[reach] opened: item {item_state(n_t)}", flush=True)

                def backed_off():
                    stage_mark("backed_off")
                    print(f"[reach] backed off: item {item_state(n_t)}", flush=True)

                release(([(q_low + (q_rel - q_low) * i / 10, 1.0, pan_t, tilt_t) for i in range(1, 11)]  # push out
                         + [(q_rel, 1.0 - 0.5 * i / 15, pan_t, tilt_t) for i in range(1, 16)]  # loosen
                         + [(q_rel, 0.5 * (1 - i / 12), pan_t, tilt_t) for i in range(1, 13)], opened),  # open fully
                        ([(q, 0.0, pan_t, tilt_t) for q in away], backed_off),
                        ([(away[-1], 0.0, pan_t, tilt_t)] * int(0.5 * HZ), None))
            else:
                if SIDE_UPRIGHT and not is_top:
                    for q in place["down"]:
                        for _ in range(2):
                            control_step(a14(side, q, 1.0, idle), *follow())
                else:
                    # U8 forearm version (sim 2026-12-12: ~1 in 3 top-grasped items stayed on the wing): lift slowly
                    n_up = 6 if K.N_ARM > 5 else 2
                    for i_, q in enumerate(place["up"] + place["carry"] + place["down"]):
                        for _ in range(n_up if i_ < len(place["up"]) else 2):
                            control_step(a14(side, q, 1.0, idle), *follow())
                        if turn and i_ == len(place["up"]) - 1:  # SHOP2_BASE_YAW: turn back to the front, item held up
                            stage_mark("turn_back")
                            YAW_WANT[0] = 0.0
                            for _ in range(int((abs(YAW[0]) / YAW_VMAX + 1.0) * HZ)):
                                control_step(a14(side, q, 1.0, idle), *follow())
                            print(f"[reach] turned back with the item: z {100 * (item_positions()[0][n_t, 2] - TOP):.1f} cm",
                                  flush=True)
                            YAW[0] = 0.0
                        if K.N_ARM > 5 and i_ == len(place["up"]) - 1:
                            print(f"[reach] lifted (top): item z {100 * (item_positions()[0][n_t, 2] - TOP):.1f} cm",
                                  flush=True)
                p_up = item_positions()[0]
                q_dn = place["down"][-1]
                release(([(q_dn, 1.0, None, None)] * int(0.3 * HZ), None), final=False)
                pan_t, tilt_t = follow()  # keep looking at the set-down item while the hand opens and backs off
                # release (user 2026-12-04): every joint opens out, the fingertips straight too (only the reach in is curled)
                if is_top:
                    for f in ("index", "middle", "ring", "pinky"):
                        K.EGODEX_OPEN_OVERRIDE[f"{f}_pip"] = 0.0
                opened = []
                release(([(q_dn, 1.0 - i / 12, pan_t, tilt_t) for i in range(1, 13)], lambda: opened.append(item_positions()[0]) if K.N_ARM > 5 else None),
                        ( [(q, 0.0, pan_t, tilt_t) for q in place["away"] for _ in range(2)]
                         + [(place["away"][-1], 0.0, pan_t, tilt_t)] * int(0.5 * HZ), None))
                if K.N_ARM > 5:
                    p_open = opened[0]
                    p_aw = item_positions()[0]
                    print("[reach] item off the spot (dx, dy cm): lowered "
                          + ", ".join(f"{nm_} {100 * (pp_[n_t, 0] - spot_w[0]):+.1f},{100 * (pp_[n_t, 1] - spot_w[1]):+.1f} z {100 * (pp_[n_t, 2] - TOP):.1f}"
                                      for nm_, pp_ in (("", p_up), ("opened", p_open), ("away", p_aw))), flush=True)
            pf, qf = item_positions()
            tilt = float(np.degrees(np.arccos(np.clip(1.0 - 2.0 * (qf[n_t, 1] ** 2 + qf[n_t, 2] ** 2), -1.0, 1.0))))
            others = [n for n in range(len(ITEM_PATHS)) if n != n_t]
            moved = float(np.max(np.linalg.norm(pf[others, :2] - pos[others, :2], axis=1)))
            dist = float(np.linalg.norm(pf[n_t, :2] - spot_w))
            stage_mark("placed")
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
            return (dict(REC) if (info["ok"] or KEEP_FAILS) else None), info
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
    pref = "top" if key in SRCH.TOP_GRASP_KEYS or K.N_ARM > 5 else "side"  # as reach_episode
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
    task = zone_task(seed, key, "top" if is_top else "side")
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
        agent = LocalPolicy(args.port, len(ALL), POLICY_CAMS)
    else:
        from jetson_eval_transport import JetsonAgent
        if not (args.agent_profile and args.agent_version):
            raise SystemExit("--agent-url needs --agent-profile and --agent-version")
        agent = JetsonAgent(args.agent_url, args.agent_profile, args.agent_version, ALL, POLICY_CAMS, args.agent_namespace)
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
                return q_full(), grab_policy()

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
                if CAP:
                    CAP.step(capture_image)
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
            if CAP:
                CAP.start(row_case({"seed": seed}))
            try:
                episode_options = {"seed": seed} if local else {}
                published = agent.episode(ep["task"], steps, args.exec_steps, observe, apply, **episode_options)
            except (RuntimeError, TimeoutError, ValueError, OSError) as exc:  # OSError: HTTP errors of /commands
                published, err = None, repr(exc)
            end_k = CAP.k if CAP else 0
            settle(int(0.5 * HZ))  # with the last targets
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
            if CAP:  # scored at the end only: the failure time is the end of the run
                why = None if success or not row.get("valid", err is None) else end_state_failure(
                    wrong=local and wrong, on_front=on_front, tilted=tilt > 20.0, moved=moved > OTHERS_OK_M, lifted_m=lifted,
                    item_moved_m=row["item_moved_m"], item_dz_m=dz)
                if why:
                    row.update(valid=True, fc=why[0], fail_step=why[1], cause=why[2])
                    CAP.fail(end_k)
                    settle(CAP.remaining())
                CAP.finish(row, failed=bool(why))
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
                "SHOP2_PLAN_MEASURED", "SHOP2_GRASP_BY_WIDTH", "SHOP2_ITEM_FRICTION", "SHOP2_LIGHT_RAND",
                "SHOP2_LIGHT_WARM", "SHOP2_PROMPT", "SHOP2_PLACE_Y")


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
    if cams != POLICY_CAMS:
        bad.append(f"cameras {cams} != --agent-cameras {POLICY_CAMS}")
    if any((int(k["width"]), int(k["height"])) != (args.img_size, args.img_size) for k in c["cameras"]):
        bad.append(f"camera size != sim {args.img_size}x{args.img_size}")
    if c.get("exec_steps") and args.exec_steps > int(c["exec_steps"]):
        bad.append(f"--exec-steps {args.exec_steps} > bundle exec_steps {c['exec_steps']}")
    if c.get("uses_task") is False:
        bad.append("the bundle ignores the request text (uses_task false): the cases test the request")
    return bad


def fr2_stage(info):
    return {k: info.get(k) for k in ("target", "item", "side", "grasp", "task")}


# light kinds of the --fr2-cover cases (apply_light dicts; None = the training light: dome 700, white, no key light)
FR2_LIGHTS = {
    "train": None,
    "white_bright": dict(dome=(1500, 2200), k=(5500, 7000), key=None),
    "white_dim": dict(dome=(150, 250), k=(4500, 6500), key=None),
    "warm": dict(dome=(600, 900), k=(2400, 3000), key=None),
    "warm_dim": dict(dome=(180, 300), k=(2200, 2700), key=None),
    "key_low": dict(dome=(400, 600), k=(5000, 6500), key=dict(i=(2000, 4000), k=(4000, 6000), el=(15, 30))),
    "key_warm": dict(dome=(400, 700), k=(2300, 2900), key=dict(i=(1500, 3000), k=(2200, 2800), el=(30, 60))),
}


# user 2026-12-11: "ánh sáng trắng, vàng, tối, đèn chiếu đủ cả": the categories a (item, arm) goes through in turn,
# each with two variants alternating by item
FR2_COVER_LIGHTS = [["train", "white_bright"], ["warm", "warm"], ["white_dim", "warm_dim"], ["key_low", "key_warm"]]


def fr2_cover_kind(item_i, n):
    cat = FR2_COVER_LIGHTS[n % len(FR2_COVER_LIGHTS)]
    return cat[(item_i + n // len(FR2_COVER_LIGHTS)) % len(cat)]


def fr2_light(kind, seed):
    spec = FR2_LIGHTS[kind]
    if spec is None:
        return None
    r = np.random.default_rng([seed, 21])
    key = spec["key"]
    return {"kind": kind, "warm": spec["k"][1] <= 3200, "dome_intensity": round(float(r.uniform(*spec["dome"]))),
            "dome_kelvin": round(float(r.uniform(*spec["k"]))),
            "key_intensity": round(float(r.uniform(*key["i"]))) if key else 0,
            "key_kelvin": round(float(r.uniform(*key["k"]))) if key else 5000,
            "key_angle_deg": round(float(r.uniform(0.5, 3.0)), 1),
            "key_elev_deg": round(float(r.uniform(*key["el"]))) if key else 60,
            "key_azim_deg": round(float(r.uniform(0.0, 360.0)))}


def fr2_build_cover(doc, save, items):
    """--fr2-cover: two-request cases, --fr2-cover-per of them per (item, arm) of the first request, each a seed (so
    its own layout: other neighbours and another second item), lit by the FR2_COVER_LIGHTS categories in turn (white,
    warm, dim, key light; the variant alternates by item), so every item on every arm sees every kind of light. In
    --layout half one slot per wing is in reach, so the second request is the other wing's reachable item. The expert
    checks the first request (the trained grasp only, up to its back-off); the second is only planned by the policy
    run. Resumes from the case file: its cases count and the seeds after its last one are tried."""
    import shop2_reach as SRCH_
    arms = ("left", "right")
    per = args.fr2_cover_per
    if os.path.exists(args.fr2_build):
        with open(args.fr2_build, encoding="utf-8") as f:
            old = json.load(f)
        doc["cases"] = [c for c in old.get("cases", []) if c["id"].startswith("cover_")]
    have = {(k, a): [c for c in doc["cases"] if (c["stages"][0]["target"], c["stages"][0]["side"]) == (k, a)]
            for k in items for a in arms}
    for (k, a), cs in have.items():  # relabel the light of kept cases by their turn
        for n, c in enumerate(cs):
            kind = fr2_cover_kind(items.index(k), n)
            c["light"], c["cover"]["light_kind"] = fr2_light(kind, int(c["seed"])), kind
    fails = {c: 0 for c in have}
    second_use = {}
    for c in doc["cases"]:
        second_use[c["stages"][1]["target"]] = second_use.get(c["stages"][1]["target"], 0) + 1
    doc["cover"] = {"per_item_arm": per, "light_categories": FR2_COVER_LIGHTS,
                    "light_kinds": {k: FR2_LIGHTS[k] for k in FR2_LIGHTS}}
    start = max([args.seed - 1] + [int(c["seed"]) for c in doc["cases"]]) + 1
    save()
    for seed in range(start, start + (args.tries or 3000)):
        if all(len(v) >= per or fails[c] >= 12 for c, v in have.items()):
            break
        firsts = [(k, a) for a in arms for k in items if len(have[(k, a)]) < per and fails[(k, a)] < 12
                  and reach_target(seed, target=k, sides=(a,)) is not None]
        if not firsts:
            continue
        cand = []
        for k, a in firsts:
            w2 = "right" if a == "left" else "left"
            sel2 = reach_target(seed, exclude=k, sides=(w2,))
            if sel2 is not None and sel2[2] in items:
                cand.append((len(have[(k, a)]), second_use.get(sel2[2], 0), k, a, sel2))
        if not cand:
            print(f"[fr2-cover] seed {seed}: no second item in reach", flush=True)
            continue
        _, _, key, w1, sel2 = min(cand, key=lambda c: c[:2])
        pref = "top" if key in SRCH_.TOP_GRASP_KEYS else "side"
        snap, info1 = expert_episode(seed, record=False, stop_at_backoff=True, pick={"target": key, "side": w1})
        why = None if snap is not None and info1.get("ok") else (info1.get("fail_reason") or "expert failed")
        if why is None and info1.get("grasp") != pref:
            why = f"planned a {info1.get('grasp')} grasp, trained {pref}"
        if why:
            fails[(key, w1)] += 1
            print(f"[fr2-cover] seed {seed} {key} ({w1}): first failed: {why}", flush=True)
            continue
        key2, n2, w2 = sel2[2], int(sel2[3]), sel2[4]
        second_use[key2] = second_use.get(key2, 0) + 1
        kind = fr2_cover_kind(items.index(key), len(have[(key, w1)]))
        case = {"id": f"cover_s{seed}", "kind": "chain", "seed": seed, "light": fr2_light(kind, seed),
                "stages": [fr2_stage(info1), {"target": key2, "item": n2, "side": w2, "grasp": None,
                                               "task": zone_task(seed, key2, "top")}],
                "cover": {"first": key, "first_arm": w1, "second": key2, "second_arm": w2, "light_kind": kind}}
        doc["cases"].append(case)
        have[(key, w1)].append(case)
        save()
        print(f"[fr2-cover] seed {seed}: {key} ({w1}) -> {key2} ({w2}), light {kind}; "
              f"{len(doc['cases'])}/{per * len(have)} done", flush=True)
    doc["cases"].sort(key=lambda c: (items.index(c["stages"][0]["target"]), c["stages"][0]["side"], c["seed"]))
    doc["cover"]["missing"] = {f"{k} {a}": per - len(v) for (k, a), v in have.items() if len(v) < per}
    save()
    print(f"[fr2-cover] {len(doc['cases'])} cases; missing {doc['cover']['missing']}", flush=True)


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

    if args.fr2_cover:
        return fr2_build_cover(doc, save, items)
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
        return q_full(), grab_policy()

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


def fr2_stage_run(agent, local, seed, stage, steps):
    """One FR2 request, scored as --fr2-score says. stages: bench_stage's step tracking; the reason names the step
    (e.g. "FC05 dropped the item @ lift"), so the web's reason counts tell a drop while lifting from one on the way."""
    if args.fr2_score == "final":
        return fr2_policy_stage(agent, local, seed, stage, steps)
    r = bench_stage(agent, local, seed, stage, steps)
    if r.get("fc"):
        r["reason"] = f"{r['reason']} @ {r['fail_step']}"
    return r


def fr2_case_scene(seed, stage):
    """The seed's layout, robot hanging at the stand (as the expert and the training episodes start)."""
    sel = reach_target(seed, target=stage["target"], sides=(stage["side"],))  # --fr2-cover picks target and wing
    if sel is None or sel[2] != stage["target"] or int(sel[3]) != int(stage["item"]):
        raise SystemExit(f"case seed {seed}: the layout no longer gives {stage['target']}#{stage['item']} "
                         "(the case file was made with other code or switches)")
    setup_eval_scene({"pos": sel[0], "yaw": sel[1]})


class BtBudget(Exception):
    """The request's control steps are used up."""


class BtAgent:
    """PRD baselines on shop2 (user 2026-12-12), `agent.episode`-shaped like the VLA's run: a behaviour tree, nothing
    learned. Per request: read the item and wing from the text, look at that wing with the head RGB-D camera, find the
    item (classic_bt: catalog size + label colour, shop2_bt; bt_vlm: the box qwen3-vl draws, vlm_client), then run the
    expert's hand-written reach skill (_reach_episode) on the perceived spot from the live scene. Every step goes
    through the scorer's apply(), so FR2 scores it exactly like a policy. The sim's item poses decide nothing: they are
    only logged (perception error, which item is nearest the chosen spot). One row per request in `<results>.bt.jsonl`."""

    def __init__(self, mode, log_path):
        import shop2_bt
        from shelf_perception import backproject, intrinsics

        self.bt, self.mode, self.log_path, self.backproject = shop2_bt, mode, log_path, backproject
        self.prim = stage.GetPrimAtPath("/World/head_cam")
        optics = UsdGeom.Camera(self.prim)
        self.K = intrinsics(args.img_size, args.img_size, optics.GetFocalLengthAttr().Get(),
                            optics.GetHorizontalApertureAttr().Get())
        self.seed = None

    def close(self):
        if self.mode == "bt_vlm":
            import vlm_client

            vlm_client.unload()

    def look(self, wing):
        """Turn the head to the wing's reach band and take one RGB-D view: (rgb, depth, camera pos, camera rotation)."""
        sign = -1.0 if wing == "left" else 1.0
        pan, tilt = aim_angles(np.array([sign * (BAY_HALF + 0.20), STAND[1] + 0.49, TOP + 0.06]))
        for _ in range(300):
            control_step(None, pan, tilt)
            if abs(tgt[idx[PAN]] - pan) < 0.01 and abs(tgt[idx[TILT]] - tilt) < 0.01:
                break
        hold(None, 10, pan, tilt)  # as the expert's head sweep: a short look once there
        d, _ = head_cam.get_data("distance_to_image_plane")
        depth = (np.full((args.img_size, args.img_size), np.nan, np.float32) if d is None
                 else d.numpy().reshape(args.img_size, args.img_size))
        cam_w = np.asarray(UsdGeom.Xformable(self.prim).ComputeLocalToWorldTransform(0)).T
        if os.environ.get("SHOP2_BT_DEBUG"):  # offline check of the view (shop2_bt on saved frames)
            dbg = os.environ["SHOP2_BT_DEBUG"]
            os.makedirs(dbg, exist_ok=True)
            p_, q_ = item_positions()
            np.savez_compressed(os.path.join(dbg, f"view_{self.seed}_{wing}_{LOG['t']:06d}.npz"), rgb=grab_head(),
                                depth=depth, cam_w=cam_w, K=np.array(self.K), pos=p_, keys=np.array(ITEM_KEY),
                                top=TOP)
        return grab_head(), depth, cam_w[:3, 3].copy(), cam_w[:3, :3].copy()

    def perceive(self, task):
        """(perceived target for _reach_episode or None, log)."""
        key, wing = self.bt.parse_request(task, TYPES)
        info = {"key": key, "wing": wing, "views": []}
        if key is None:
            return None, info | {"reason": "request names no catalog item"}
        name = max(TYPES[key][0], key=len)
        choice = None
        for w in ([wing] if wing else ["left", "right"]):
            rgb, depth, cam_p, cam_R = self.look(w)
            pts = self.backproject(depth, self.K, cam_p, cam_R)
            cands = self.bt.on_wing(self.bt.find_candidates(pts, rgb, TOP, key, TYPES), w, BAY_HALF)
            view = {"wing": w, "candidates": len(cands)}
            info["views"].append(view)
            if self.mode == "classic_bt":
                colour = self.bt.CAN_COLOUR.get(key)
                if colour:
                    view["colours"] = [c.get("colour") for c in cands]
                    cands = [c for c in cands if c.get("colour") == colour]
                c = self.bt.pick(cands, STAND)
            else:
                import vlm_client

                ans = vlm_client.ask(rgb, name, prompt=self.bt.VLM_PROMPT)
                view["vlm"] = {k: v for k, v in ans.to_dict().items() if k != "raw"} | {"raw": (ans.raw or "")[:300]}
                c = (self.bt.match_box(cands, ans.box_px, TOP + TYPES[key][2], self.K, cam_p, cam_R)
                     if ans.decision == "yes" else None)
                if c is not None and self.bt.pick([c], STAND) is None:
                    view["out_of_reach"] = True
                    c = None
            if c is not None:
                choice = (w, c)
                break
        if choice is None:
            why = ("vlm found no reachable item in its box" if self.mode == "bt_vlm" else
                   "no item of that size" + (" and colour" if key in self.bt.CAN_COLOUR else "") + " in reach")
            return None, info | {"reason": why}
        w, c = choice
        p, _ = item_positions()  # ground truth: logged only
        on = [n for n in range(len(ITEM_PATHS)) if p[n, 2] > TOP - 0.5]
        same = [n for n in on if ITEM_KEY[n] == key]
        near = min(on, key=lambda n: float(np.linalg.norm(p[n, :2] - c["xy"])))
        info |= {"side": w, "xy": np.round(c["xy"], 4).tolist(), "yaw": round(float(c["yaw"]), 3),
                 "err_mm": (round(1000 * min(float(np.linalg.norm(p[n, :2] - c["xy"])) for n in same), 1)
                            if same else None),
                 "nearest_item": ITEM_KEY[near], "nearest_n": int(near)}
        return {"key": key, "side": w, "xy": np.asarray(c["xy"], float), "yaw": float(c["yaw"]), "task": task}, info

    def resume(self):
        """The arm as the last request left it: finish its back-off (the scorer may end a request once the item rests on
        the counter, before the hand has backed away), then hand the chain's start to the skill."""
        last = REACH.pop("bt_last", None)
        if last is None or last.get("away") is None:
            return None
        side, away = last["side"], [np.asarray(q, float) for q in last["away"]]
        hang = {sd: np.array([HOME[n] for n in KIN.chain(sd)]) for sd in SIDES}
        idle = {sd: np.r_[hang[sd], 0.0] for sd in SIDES}
        head = (float(tgt[idx[PAN]]), float(tgt[idx[TILT]]))
        seq = last.get("release")
        if seq:  # the set-down as the skill would have gone on: hold, loosen, open, back off, from the step it stopped at
            print(f"[bt] resume: release part {last.get('rel_n')} step {last.get('rel_i')}/{len(seq)}"
                  f"{'' if last.get('rel_final', True) else ' (settle: then open here and back off)'}", flush=True)
            for q, g, pn, tl in seq[int(last.get("rel_i", 0)):]:
                control_step(a14(side, q, g, idle), *(head if pn is None else (pn, tl)))
            if not last.get("rel_final", True):  # stopped in the settle: open where the hand is, then the back-off
                q_h = np.asarray(seq[-1][0], float)
                for i in range(1, 25):
                    control_step(a14(side, q_h, 1.0 - i / 24, idle), *head)
                for q in away:
                    for _ in range(2):
                        control_step(a14(side, q, 0.0, idle), *head)
        else:  # stopped before the release began (should not happen: delivered needs the item at rest on the counter)
            now = tgt[[idx[n] for n in KIN.chain(side)]].astype(float)
            i0 = int(np.argmin([np.linalg.norm(q - now) for q in away]))
            for q in away[i0:]:
                for _ in range(2):
                    control_step(a14(side, q, 0.0, idle), *head)
        return {"key": last["key"], "side": side, "q_back": away[-1], "pose_1": last["pose_1"],
                "pose_2": last["pose_2"], "spot_w": last["spot_w"]}

    def episode(self, task, steps, exec_steps, observe, apply, *, seed=None):
        count = [0]

        def sink(q):
            if count[0] >= steps:
                raise BtBudget
            apply(q)
            count[0] += 1

        if seed != self.seed:  # a new case: the scene was set up again, nothing to carry over
            REACH.pop("bt_last", None)
            self.seed = seed
        row = {"mode": self.mode, "seed": seed, "task": task}
        t0 = time.time()
        STEP_SINK[0] = sink
        p_a, q_a = item_positions()

        def drift(when):  # the item that tilted most since the request began: where the BT's own moves knock things
            p_b, q_b = item_positions()
            d = np.abs(tilt_deg(q_b) - tilt_deg(q_a))
            n = int(np.argmax(d))
            row.setdefault("drift", {})[when] = {"n": n, "key": ITEM_KEY[n], "tilt": round(float(d[n]), 1),
                                                  "front": bool(p_a[n, 1] >= FRONT_Y)}

        try:
            start = self.resume()
            drift("after_resume")
            per, info = self.perceive(task)
            drift("after_look")
            row |= {"perception": info, "chain": start is not None}
            if per is not None:
                _, r_info = _reach_episode(seed, record=False, stop_at_backoff=True, start=start, perceived=per)
                row["skill"] = {k: r_info.get(k) for k in ("ok", "fail_reason", "grasp", "target")}
            while count[0] < steps:  # the tree is done (or gave up): hold still until the scorer decides
                sink(tgt.copy())
        except BtBudget:
            row["budget_used"] = True
        finally:
            STEP_SINK[0] = None
            row |= {"steps": count[0], "wall_s": round(time.time() - t0, 1)}
            print(f"[bt] {json.dumps(row, default=str)[:600]}", flush=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, default=str) + "\n")
        return count[0]


def write_case(row, old):
    """Append a case's row; `old` is its earlier failed row when it was run again only to record the failure."""
    row["criteria"] = CRIT
    row["secondary"] = [e for s_ in row["stages"] for e in s_.get("secondary", [])]
    if CAP:
        settle(CAP.remaining())  # up to 5 s after the last failure
        CAP.finish(row, failed=row["valid"] and not row["success"])
    if not keep_rerun(row, old):
        print(f"[capture] {row['case']}: the failure did not happen again, the old result stays and has no video. For a "
              "complete package run the whole eval again under a new name", flush=True)
        return
    with open(args.results_json, "a", encoding="utf-8") as f:
        f.write(json.dumps(row if old is None else {**row, "recaptured": True}) + "\n")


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
    local = bool(args.port) or args.fr2_agent != "policy"
    if args.fr2_agent != "policy":
        agent = BtAgent(args.fr2_agent, os.path.splitext(args.results_json)[0] + ".bt.jsonl")
    elif local:
        from shop2_local_policy import LocalPolicy
        agent = LocalPolicy(args.port, len(ALL), POLICY_CAMS)
    else:
        from jetson_eval_transport import JetsonAgent
        if not (args.agent_profile and args.agent_version):
            raise SystemExit("--agent-url needs --agent-profile and --agent-version")
        agent = JetsonAgent(args.agent_url, args.agent_profile, args.agent_version, ALL, POLICY_CAMS, args.agent_namespace)
    done, redo = (resume_rows(args.results_json, lambda r: (r["case"], r["kind"]), args.capture, CRIT) if args.resume
                  else (set(), {}))
    steps = int(round(args.episode_seconds * HZ))
    runs = [(c, k) for c in doc["cases"] for k in kinds
            if (k == "single") == (c["kind"] == "single") and (c["id"], k) not in done]
    print(f"[fr2] {len(runs)} runs of {args.fr2_cases} ({', '.join(kinds)}); policy "
          f"{(contract or {}).get('id')} {(contract or {}).get('version')}", flush=True)
    try:
        for i, (case, kind) in enumerate(runs):
            seed = int(case["seed"])
            # the light stored in the case (built with SHOP2_LIGHT_RAND=1), else the training light: the run no longer
            # depends on the switch being set again, and a case never inherits the previous case's light
            apply_light(case.get("light"))
            CONTACT_PAIRS.clear()
            stages, note = [], None
            if CAP and kind != "chain_expert":
                CAP.start(row_case({"case": case["id"], "kind": kind}))
            if kind == "chain_expert":
                snap, info1 = expert_episode(seed, record=False, stop_at_backoff=True)
                if snap is None or not info1.get("ok") or info1.get("target") != case["stages"][0]["target"]:
                    note = "expert_first_failed: " + str(info1.get("fail_reason") or info1.get("target"))
                else:
                    if CAP:  # the policy's case starts here: the expert did the first item
                        CAP.start(row_case({"case": case["id"], "kind": kind}))
                    stages.append(fr2_stage_run(agent, local, seed, case["stages"][1], steps))
            else:
                fr2_case_scene(seed, case["stages"][0])
                for stage in case["stages"]:
                    print(f"[fr2] {i + 1}/{len(runs)} {case['id']} {kind} stage {len(stages) + 1}: {stage['task']}",
                          flush=True)
                    stages.append(fr2_stage_run(agent, local, seed, stage, steps))
                    if not stages[-1]["success"]:
                        break  # later requests would start from a scene that is not the one asked about
            valid = note is None and all(s["valid"] for s in stages)
            last = stages[-1] if stages else case["stages"][-1]
            # flat fields as the old FR2 rows (seed/target/side/grasp/success/valid/reason): the web's Shopkeeper FR2 list
            # (src/services/shopkeeper_eval.py) reads logs/eval_simtest_shop2_*.episodes.jsonl keyed by seed, so write one
            # file per kind
            row = {"case": case["id"], "kind": kind, "seed": seed, "target": last["target"], "side": last["side"],
                   "grasp": last["grasp"], "task": last["task"],
                   "reason": note.split(":")[0] if note else next((s["reason"] for s in stages if s["reason"]), None), "profile": args.agent_profile,
                   **{k: next((s.get(k) for s in stages if s.get("fc")), None) for k in ("fc", "fail_step", "cause")},
                   # which request of the case failed (1-based; 2 = the first item was delivered), and its target
                   "fail_request": next((j + 1 for j, s in enumerate(stages) if not s["success"]), None),
                   "fail_target": next((s["target"] for s in stages if not s["success"]), None),
                   "light": case.get("light"),
                   "score": args.fr2_score,
                   "version": args.agent_version,
                   "transport": args.fr2_agent if args.fr2_agent != "policy" else "local" if local else "jetson",
                   "valid": valid, "success": bool(valid and all(s["success"] for s in stages)), "note": note,
                   "stages": stages, "scene": sc, "episode_seconds": args.episode_seconds,
                   "exec_steps": args.exec_steps}
            print(f"[fr2] {i + 1}/{len(runs)} {case['id']} {kind}: {'OK' if row['success'] else 'FAIL'} "
                  f"{[(s['target'], s['reason'], s.get('cause')) for s in stages]} {note or ''}", flush=True)
            write_case(row, redo.get((case["id"], kind)))
    finally:
        if not local or args.fr2_agent != "policy":
            agent.close()
    print("[fr2] done", flush=True)


# ---------------------------------------------------------------- benchmark (user 2026-12-09) ----
# Like the shelf task's benchmark (benchmarks/<task>/<version>/{dev,test}/manifest.json + scenes/<suite>.jsonl): fixed
# scenes per suite, the web picks suites / items / arms. Every scene stores its item poses and light, so a re-run is the
# same scene whatever the layout code does later. Suites:
#   S01  one request, every item x arm, training light      S02  the S01 scenes with other light
#   R2   a 2nd request right after the 1st item was set down  R3  three requests in a row (the 3rd: the 1st type again)
#   C1   the R2 scenes with other light
# Each request runs until its outcome is decided (early stop) and gets a failure class + the step it failed at.
BENCH_SCHEMA = "shop2-bench/1"
BENCH_SUITES = {"S01": "one request per item and arm, training light", "S02": "S01 scenes, other light",
                "R2": "second request right after the first item was set down", "R3": "three requests in a row",
                "C1": "R2 scenes, other light"}
BENCH_SEED_BASE = {"dev": 200000, "test": 300000}
BENCH_FC = {"FC01": "wrong item", "FC02": "missed grasp", "FC03": "target not reached", "FC05": "dropped the item",
            "FC06": "knocked other items", "FC07": "set down badly", "FC08": "timeout / stalled"}
BENCH_LIFT_M = 0.02  # m above its start: held
BENCH_TOUCH_M = 0.01  # m moved (or 10 deg tilt): touched
BENCH_FELL_M = 0.10  # m below the counter top: fell off
BENCH_REST_STEPS = 25  # 1 s at rest on the front counter -> outcome decided
BENCH_STALL_S = 5.0  # arm commands moved < BENCH_STALL_RAD over this long, nothing delivered -> stalled
BENCH_GRASP_S = 8.0  # user 2026-12-09: a failed grasp ends the scene: touched this long without lifting it
BENCH_STALL_RAD = 0.05  # rad: largest joint change over that window (a held still arm still sags ~0.02-0.04)
BENCH_CLOSED_FRAC = 0.25  # finger flex commands moved this share of their range since the request began: hand closed
BENCH_CLOSED_S = 1.5  # user 2026-12-10 ("stop where it goes wrong"): hand closed this long, item not lifted -> missed
BENCH_LIFT_XY_M = 0.05  # m: held but still this close to where it stood -> step "lift" (then "carry")
BENCH_FALLEN_DEG = 60.0  # deg: set down on the front counter and lying this far over -> fell over at once
STEP_VERB = {"lift": "lifting", "carry": "carrying", "place": "placing", "release": "releasing"}


def tilt_deg(q):
    q = np.asarray(q, float)
    return np.degrees(np.arccos(np.clip(1.0 - 2.0 * (q[..., 1] ** 2 + q[..., 2] ** 2), -1.0, 1.0)))


def zone_task(seed, key, grasp):
    """The request text of a seed's layout. SHOP2_PROMPT=zones (default, the v1-v3 data): every type's wing + the
    request + the expert's grasp words. SHOP2_PROMPT=loc (user 2026-12-11: "không quan tâm cách cầm; prompt chỉ cho biết
    vị trí vật, yêu cầu của người dùng"): where the asked item stands + the request; the VLA picks the motion."""
    slot_type = shuffle_layout(np.random.default_rng(seed))[0]
    zones = {w: [slot_type[s_] for s_ in slot_type if SLOT_WING[s_] == w] for w in ("left", "right")}
    name = TYPES[key][0][0]
    if PROMPT_STYLE == "loc":
        wing = next(w for w, ks in zones.items() if key in ks)
        return f"the {name} is on the {wing} wing. put the {name} on the front counter"
    if PROMPT_STYLE == "loc_grasp":
        wing = next(w for w, ks in zones.items() if key in ks)
        return (f"the {name} is on the {wing} wing. put the {name} on the front counter"
                f"{GRASP_WORDS['side' if key in SIDE_PROMPT_KEYS else 'top']}")
    nice = lambda ks: ", ".join(TYPES[k][0][0] for k in ks)  # noqa: E731
    return (f"zones: left wing has {nice(zones['left'])}; right wing has {nice(zones['right'])}. "
            f"put the {name} on the front counter{GRASP_WORDS[grasp]}")


class BenchStop(Exception):
    """Raised from the control loop once a request's outcome is decided."""


def bench_stage(agent, local, seed, stage, steps):
    """One request in the scene as it stands. Any item of the asked type set upright on the front counter counts.
    Tracks every control step; stops early when the outcome is decided; returns the result with a failure class and
    the step (reach / grasp / carry / place / release) it failed at."""
    key = stage["target"]
    p0, q0 = (np.array(a, float) for a in item_positions())
    live = [n for n in range(len(ITEM_PATHS)) if p0[n, 2] > TOP - 0.5]
    ids_t = [n for n in live if ITEM_KEY[n] == key]
    front0 = p0[:, 1] >= FRONT_Y
    tilt0 = tilt_deg(q0)
    flex = {sd: [ALL.index(n) for n in FINGERS[sd] if "abd" not in n and n in ALL] for sd in SIDES}
    span = np.maximum(np.asarray(hi_all, float) - np.asarray(lo_all, float), 1e-3)
    tgt0 = tgt.copy()
    # closure of each hand: finger flex targets away from the open hand, as a share of their range. "Closed" is closing
    # by BENCH_CLOSED_FRAC from the most open the hand has been in this request (2026-12-12: was "since the request
    # began", so a hand that began the request still round the item it had just delivered counted as closing while it
    # opened, and the request failed FC02 before the agent reached anything)
    open_ = {sd: np.array([K.grasp_pose(0.0, sd).get(ALL[j], float(tgt0[j])) for j in js]) for sd, js in flex.items()}

    def closure(sd):
        js = flex[sd]
        return float(np.mean(np.abs(tgt[js] - open_[sd]) / span[js])) if js else 0.0

    c_min = {sd: closure(sd) for sd in flex}
    st = {"k": 0, "phase": "reach", "phases": [["reach", 0.0]], "lift": {n: 0.0 for n in ids_t}, "events": [],
          "rest": 0, "deliv": None, "wrong": set(), "last_p": None, "q_hist": [], "y_max": {n: float(p0[n, 1]) for n in ids_t}}

    def event(code, what, stop=False, step=None, at=None):
        """A criterion failed. Main: the request has failed (`stop`: end it now). Secondary: noted once, the scene goes
        on. Not chosen: ignored. `at`: step of the recording, for failures only seen at the end."""
        role = role_of(CRIT, code)
        if role is None:
            return
        if not any(e["fc"] == code for e in st["events"]):
            cap_k = (CAP.k if at is None else at) if CAP else None
            st["events"].append({"fc": code, "step": step or st["phase"], "t_s": round(st["k"] / HZ, 2) if at is None else None,
                                 "what": what, "role": role, "case_t_s": None if cap_k is None else round(cap_k / HZ, 2)})
            if CAP and role == "secondary":
                CAP.mark(cap_k)
        if stop and role == "main":
            raise BenchStop(code)

    def watch():
        p, q = (np.array(a, float) for a in item_positions())
        tl = tilt_deg(q)
        for n in ids_t:
            st["lift"][n] = max(st["lift"][n], float(p[n, 2] - p0[n, 2]))
            st["y_max"][n] = max(st["y_max"][n], float(p[n, 1]))
        carried = max(ids_t, key=lambda n: st["lift"][n]) if ids_t else None
        lifted = carried is not None and st["lift"][carried] >= BENCH_LIFT_M
        touched = any(np.linalg.norm(p[n, :2] - p0[n, :2]) > BENCH_TOUCH_M or abs(tl[n] - tilt0[n]) > 10 for n in ids_t)
        # the item being handled (not "another item"): the one held, else the one of the type pushed most
        handled = carried if lifted else (max(ids_t, key=lambda n: np.linalg.norm(p[n, :2] - p0[n, :2]))
                                          if ids_t and touched else None)
        # step label
        if lifted:
            c = carried
            on_front = p[c, 1] >= FRONT_Y
            low = p[c, 2] - p0[c, 2] < 0.01
            phase = ("release" if on_front and low else "place" if on_front else
                     "carry" if not low else st["phase"] if st["phase"] in ("place", "release") else "carry")
            # user 2026-12-10: tell a drop while lifting it off its spot from one on the way
            if (phase == "carry" and st["phase"] in ("reach", "grasp", "lift")
                    and np.linalg.norm(p[c, :2] - p0[c, :2]) < BENCH_LIFT_XY_M):
                phase = "lift"
        else:
            phase = "grasp" if touched else "reach"
        if phase != st["phase"]:
            st["phase"] = phase
            st["phases"].append([phase, round(st["k"] / HZ, 2)])
        # failed grasp (user 2026-12-09: stop the scene, go to the next): touched but not lifted for BENCH_GRASP_S,
        # or lifted and back on the counter outside the front zone (slipped out of the hand)
        if phase == "grasp":
            st.setdefault("grasp_k", st["k"])
            if (st["k"] - st["grasp_k"]) / HZ > BENCH_GRASP_S:
                event("FC02", f"touched the item for {BENCH_GRASP_S:.0f} s without lifting it", stop=True)
        # hand closed but the item did not come up (closed beside it / on air): decided, stop now
        if not lifted:
            for sd in flex:
                c_min[sd] = min(c_min[sd], closure(sd))
            closed = [sd for sd, js in flex.items() if js and closure(sd) - c_min[sd] > BENCH_CLOSED_FRAC]
            if closed:
                st.setdefault("closed_k", st["k"])
                if (st["k"] - st["closed_k"]) / HZ > BENCH_CLOSED_S:
                    event("FC02", f"{closed[0]} hand closed for {BENCH_CLOSED_S:.1f} s "
                                  f"{'but the item did not lift' if touched else 'without touching the item'}", stop=True)
            else:
                st.pop("closed_k", None)
        if lifted and p[carried, 1] < FRONT_Y and p[carried, 2] - p0[carried, 2] < 0.01 and p[carried, 2] > TOP - 0.05:
            event("FC05", f"slipped out of the hand back onto the counter while "
                          f"{STEP_VERB.get(st['phase'], 'carrying')} (lifted {100 * st['lift'][carried]:.0f} cm)", stop=True)
        # wrong item: another type lifted
        for n in live:
            if ITEM_KEY[n] != key and p[n, 2] - p0[n, 2] > 0.03:
                st["wrong"].add(n)  # counted as the wrong item, not also as a pushed neighbour
                event("FC01", f"lifted a {TYPES[ITEM_KEY[n]][0][0]} instead", stop=True)
        # the item in the hand fell off the counter / lies flat off the front
        if lifted:
            c = carried
            if p[c, 2] < TOP - BENCH_FELL_M:
                if st["y_max"][c] >= FRONT_Y:
                    event("FC07", f"set down, then fell off the counter (lifted {100 * st['lift'][c]:.0f} cm)", stop=True)
                else:
                    event("FC05", f"dropped to the floor while {STEP_VERB.get(st['phase'], 'carrying')} "
                                  f"(lifted {100 * st['lift'][c]:.0f} cm)", stop=True)
            if p[c, 1] < FRONT_Y and p[c, 2] - p0[c, 2] < 0.01 and tl[c] > 60:
                event("FC05", f"dropped on the counter while {STEP_VERB.get(st['phase'], 'carrying')}, "
                              f"lying at {tl[c]:.0f} deg", stop=True)
        elif ids_t:
            for n in ids_t:
                if p[n, 2] < TOP - BENCH_FELL_M:
                    event("FC02", "knocked the item off the counter while grasping", stop=True)
                if tl[n] > 60 and tilt0[n] < 20:
                    event("FC02", f"knocked the item over while grasping ({tl[n]:.0f} deg)", stop=True)
        # other items
        others = [n for n in live if n != handled and n not in st["wrong"]]
        if others:
            mv = np.linalg.norm(p[others, :2] - p0[others, :2], axis=1)
            j = int(np.argmax(mv))
            n_o = others[j]
            if p[n_o, 2] < TOP - BENCH_FELL_M or any(p[n, 2] < TOP - BENCH_FELL_M for n in others):
                event("FC06", "knocked another item off the counter", stop=True)
            # tipped: the most tilted other item, not the most pushed one (2026-12-11: rows said "pushed a water 0.1 cm"
            # when the water had tipped over)
            dt = np.abs(tl[others] - tilt0[others])
            k = int(np.argmax(dt))
            if dt[k] > 20:  # already a failed request: stop here
                n_k = others[k]
                st["fc06_item"] = {"n": int(n_k), "xy": [round(float(v), 3) for v in p[n_k, :2]],
                                   "front": bool(p0[n_k, 1] >= FRONT_Y)}
                event("FC06", f"tipped a {TYPES[ITEM_KEY[n_k]][0][0]} over {dt[k]:.0f} deg", stop=True)
            elif mv[j] > OTHERS_OK_M:
                st["fc06_item"] = {"n": int(n_o), "xy": [round(float(v), 3) for v in p[n_o, :2]],
                                   "front": bool(p0[n_o, 1] >= FRONT_Y)}
                event("FC06", f"pushed a {TYPES[ITEM_KEY[n_o]][0][0]} {100 * mv[j]:.1f} cm", stop=True)
        # delivered: an item of the type newly on the front counter, at counter height, at rest
        deliv = [n for n in ids_t if p[n, 1] >= FRONT_Y and not front0[n] and p[n, 2] - p0[n, 2] < 0.02
                 and p[n, 2] > TOP - 0.05]  # on the front counter (upright or lying)
        if deliv:
            n = deliv[0]
            still = st["last_p"] is not None and np.linalg.norm(p[n] - st["last_p"][n]) < 0.0004
            st["rest"] = st["rest"] + 1 if still else 0
            st["deliv"] = n
            if tl[n] > BENCH_FALLEN_DEG and tilt0[n] < 20:  # set down and fell over (no need to wait for rest)
                event("FC07", f"fell over when set down ({tl[n]:.0f} deg)", stop=True)
            if st["rest"] >= BENCH_REST_STEPS:
                if tl[n] > 20:
                    event("FC07", f"set down tilted {tl[n]:.0f} deg", stop=True)
                raise BenchStop("delivered")
        else:
            st["rest"], st["deliv"] = 0, None
        st["last_p"] = p
        # stalled: the arm commands no longer change
        st["q_hist"].append(tgt[:len(NAMES)].copy())
        w = int(BENCH_STALL_S * HZ)
        if len(st["q_hist"]) > w:
            dq = float(np.max(np.abs(st["q_hist"][-1] - st["q_hist"][-1 - w])))
            st["still_min"] = min(st.get("still_min", 9.0), dq)
            if dq < BENCH_STALL_RAD:
                event("FC08", f"arm stopped moving for {BENCH_STALL_S:.0f} s", stop=True)

    def place_cam():
        eye, fwd = head_pose()
        XformPrim("/World/head_cam").set_world_poses(positions=np.array([eye]),
                                                     orientations=np.array([look_at_quat(eye, eye + fwd)]))

    def observe():
        return q_full(), grab_policy()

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
        if CAP:
            CAP.step(capture_image)
        if "decided" in st:  # capturing: the request has failed, the policy goes on until 5 s after it
            st["post"] += 1
            if st["post"] == int(0.5 * HZ):  # the score looks at the scene 0.5 s after the failure, as without --capture
                st["final"] = tuple(np.array(a, float) for a in item_positions())
            if not CAP.remaining():
                raise BenchStop(st["decided"])
            return
        st["k"] += 1
        try:
            watch()
        except BenchStop as exc:
            if not CAP or str(exc) == "delivered":
                raise
            st.update(decided=str(exc), post=0)
            CAP.fail()

    place_cam()
    for _ in range(3):
        simulation_app.update()
    t0 = time.time()
    err, stop = None, None
    try:
        published = agent.episode(stage["task"], steps, args.exec_steps, observe, apply,
                                  **({"seed": seed} if local else {}))
    except BenchStop as exc:
        published, stop = st["k"], str(exc)
    except (RuntimeError, TimeoutError, ValueError, OSError) as exc:
        published, err = None, repr(exc)
    if "decided" in st:  # time up or connection lost while recording after the failure: the outcome stands
        published, stop, err = st["k"], st["decided"], None
    end_k = CAP.k if CAP else 0
    if "final" not in st:
        settle(int(0.5 * HZ) - st.get("post", 0))  # with the last targets
    pf, qf = st.get("final") or (np.array(a, float) for a in item_positions())
    tl = tilt_deg(qf)
    deliv = [n for n in ids_t if pf[n, 1] >= FRONT_Y and not front0[n] and pf[n, 2] - p0[n, 2] < 0.02
             and pf[n, 2] > TOP - 0.05]
    if deliv:
        n_d = deliv[0]
    elif ids_t and max(st["lift"].values()) >= BENCH_LIFT_M:
        n_d = max(ids_t, key=lambda n: st["lift"][n])
    elif ids_t:
        n_d = max(ids_t, key=lambda n: np.linalg.norm(pf[n, :2] - p0[n, :2]))
    else:
        n_d = None
    others = [n for n in live if n != n_d and n not in st["wrong"]]
    moved = float(np.max(np.linalg.norm(pf[others, :2] - p0[others, :2], axis=1))) if others else 0.0
    valid = bool(np.isfinite(pf).all() and np.isfinite(qf).all() and err is None)
    if valid and not any(e["role"] == "main" for e in st["events"]):  # the run went to its end: check the end state
        lift = st["lift"][n_d] if n_d is not None else 0.0
        if deliv and tl[deliv[0]] > 20:
            event("FC07", f"set down tilted {tl[deliv[0]]:.0f} deg", step="release", at=end_k)
        if moved > OTHERS_OK_M:
            event("FC06", f"pushed another item {100 * moved:.1f} cm", at=end_k)
        if not deliv:
            if st["phase"] != "reach" and lift < BENCH_LIFT_M:
                event("FC02", f"touched but lifted only {100 * lift:.1f} cm", step="grasp", at=end_k)
            if st["phase"] == "reach":
                event("FC03", "never touched an item of the type", at=end_k)
            else:
                event("FC08", f"time up in step '{st['phase']}' (lifted {100 * lift:.0f} cm)", at=end_k)
    fails = [e for e in st["events"] if e["role"] == "main"]
    ok = valid and not fails
    if CAP and valid and not ok:
        CAP.fail(end_k)  # no effect when the failure was seen earlier
    first = fails[0] if fails else None
    reason = ("transport_error" if err else "invalid_sim_state" if not valid else None if ok else
              f"{first['fc']} {BENCH_FC[first['fc']]}")
    return {"target": key, "side": stage["side"], "grasp": stage["grasp"], "task": stage["task"], "success": ok,
            "valid": valid, "reason": reason, "error": err, "fc": first["fc"] if first else None,
            "fail_step": first["step"] if first else None, "cause": first["what"] if first else None,
            "events": st["events"], "phases": st["phases"],
            # failures of secondary criteria, as the eval package lists them (seconds from the start of the case)
            "secondary": [{"fc": e["fc"], "fail_step": e["step"], "cause": e["what"], "t_s": e["case_t_s"]}
                          for e in st["events"] if e["role"] == "secondary"], "stopped_early": stop is not None, "stop": stop,
            "control_steps": st["k"], "published_steps": published, "still_min_rad": st.get("still_min"), "sim_s": round(st["k"] / HZ, 2),
            "item": n_d, "delivered": bool(deliv), "tilt_deg": round(float(tl[n_d]), 1) if n_d is not None else None,
            "lifted_m": round(st["lift"][n_d], 3) if n_d is not None else None, "others_moved_m": round(moved, 4),
            "knocked": st.get("fc06_item"), "wall_s": round(time.time() - t0, 1)}


def bench_dir_paths(root):
    return os.path.join(root, "manifest.json"), os.path.join(root, "scenes")


def bench_build():
    """Write the benchmark of one split: expert-checked scenes per suite (--layout rand)."""
    if args.layout != "rand":
        raise SystemExit("--bench-build needs --layout rand")
    split = args.bench_split
    items = [k for k in args.fr2_items.split(",") if k]
    suites = [s for s in args.bench_suites.split(",") if s]
    if any(s not in BENCH_SUITES for s in suites) or any(k not in TYPES for k in items):
        raise SystemExit(f"--bench-suites from {list(BENCH_SUITES)}; --fr2-items from {list(TYPES)}")
    per = args.bench_per or (2 if split == "dev" else 1)
    man_p, scenes_d = bench_dir_paths(args.bench_build)
    os.makedirs(scenes_d, exist_ok=True)
    contract = bundle_contract(args.fr2_bundle) if args.fr2_bundle else None
    if contract and contract_problems(contract):
        raise SystemExit("bundle vs sim: " + "; ".join(contract_problems(contract)))
    import shop2_reach as SRCH_

    base = BENCH_SEED_BASE[split]
    pool_p = os.path.join(args.bench_build, "expert_pool.jsonl")  # every seed tried: resumable
    pool = {}
    if os.path.exists(pool_p):
        for line in open(pool_p, encoding="utf-8"):
            r = json.loads(line)
            pool[r["seed"]] = r
    arms = ("left", "right")
    cells = {(k, a): 0 for k in items for a in arms}

    def wing_items(seed):
        """(arm, type, selection) of every type in reach on each wing whose (type, arm) still needs scenes; one per
        wing, picked at random when several are in reach."""
        out = {}
        for a in arms:
            cand = [(k, sel) for k in items if cells[(k, a)] < per
                    and (sel := reach_target(seed, target=k, sides=(a,))) is not None]
            if cand:
                out[a] = cand[int(np.random.default_rng([seed, 13]).integers(len(cand)))]
        return out

    def scene_of(seed, sel):
        pos, yaw = sel[0], sel[1]
        return {"pos": np.round(pos, 5).tolist(), "yaw": np.round(yaw, 5).tolist()}

    # 1) seed pool: the expert on each wing's reachable type, until every (item, arm) has `per` OK seeds (S01)
    seed = base
    while any(v < per for v in cells.values()) and seed < base + (args.tries or 4000):
        if seed not in pool:
            rec = {"seed": seed, "wings": {}}
            for a, (k, sel) in wing_items(seed).items():
                if k not in items:
                    continue
                _, info = expert_episode(seed, record=False, pick={"target": k, "side": a})
                # only the grasp the model was trained on for this type counts (the expert falls back to the other)
                pref = "top" if k in SRCH_.TOP_GRASP_KEYS else "side"
                why = info.get("fail_reason") or ("" if info.get("grasp") == pref else
                                                  f"planned a {info.get('grasp')} grasp, trained {pref}")
                rec["wings"][a] = {"target": k, "item": int(sel[3]), "ok": bool(info.get("ok")) and not why,
                                   "grasp": info.get("grasp"), "fail_reason": why or None}
                info = {**info, "ok": rec["wings"][a]["ok"], "fail_reason": why}
                print(f"[bench-build] seed {seed} {a} {k}: {'ok' if info.get('ok') else 'expert failed'} "
                      f"{info.get('fail_reason') or ''}", flush=True)
            pool[seed] = rec
            with open(pool_p, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        for a, w in pool[seed]["wings"].items():
            if w["ok"] and (w["target"], a) in cells:
                cells[(w["target"], a)] += 1
        seed += 1
    ok_seeds = [s for s in sorted(pool) if any(w["ok"] for w in pool[s]["wings"].values())]

    def stage(seed_, a):
        w = pool[seed_]["wings"][a]
        return {"target": w["target"], "side": a, "grasp": w["grasp"], "task": zone_task(seed_, w["target"], w["grasp"]),
                "expert_item": w["item"], "expert_ok": w["ok"]}

    out = {s: [] for s in BENCH_SUITES}
    used = {(k, a): 0 for k in items for a in arms}
    for s in ok_seeds:  # S01: per (item, arm)
        for a, w in pool[s]["wings"].items():
            if w["ok"] and used.get((w["target"], a), per) < per:
                used[(w["target"], a)] += 1
                sel = reach_target(s, target=w["target"], sides=(a,))
                out["S01"].append({"seed": s, "stages": [stage(s, a)], "items": scene_of(s, sel)})
    both = [s for s in ok_seeds if len(pool[s]["wings"]) == 2 and all(w["ok"] for w in pool[s]["wings"].values())]
    r2_need = {(k, a): max(1, per // 2) for k in items for a in arms}  # by SECOND item and arm
    for s in both:
        for first in arms:
            second = "right" if first == "left" else "left"
            k2 = pool[s]["wings"][second]["target"]
            if r2_need.get((k2, second), 0) > 0:
                r2_need[(k2, second)] -= 1
                sel = reach_target(s, target=pool[s]["wings"][first]["target"], sides=(first,))
                out["R2"].append({"seed": s, "stages": [stage(s, first), stage(s, second)], "items": scene_of(s, sel)})
                break
    for i, s in enumerate(both[:max(1, len(items) * per // 2)]):  # R3: A, B, A again
        first = arms[i % 2]
        second = arms[1 - i % 2]
        sel = reach_target(s, target=pool[s]["wings"][first]["target"], sides=(first,))
        out["R3"].append({"seed": s, "stages": [stage(s, first), stage(s, second), stage(s, first)],
                          "items": scene_of(s, sel)})
    for src, dst in (("S01", "S02"), ("R2", "C1")):  # same scenes, other light
        for sc in out[src]:
            out[dst].append({**sc, "light": light_params(np.random.default_rng([sc["seed"], 9]), split)})
    man = {"schema": BENCH_SCHEMA, "task": "shop2", "version": args.bench_version, "split": split,
           "made": time.strftime("%Y-%m-%d %H:%M:%S"), "seed_base": base, "items": items, "per_cell": per,
           "scene": {"layout": args.layout, "counter_top_m": args.counter_top, "control_hz": HZ,
                     "episode_seconds": args.episode_seconds, "img_size": args.img_size},
           "switches": {k: os.environ[k] for k in FR2_SWITCHES if k in os.environ}, "bundle": contract,
           "suites": {}, "failure_classes": BENCH_FC}
    for s in suites:
        with open(os.path.join(scenes_d, f"{s}.jsonl"), "w", encoding="utf-8") as f:
            for i, sc in enumerate(out[s]):
                f.write(json.dumps({"id": f"{s}-{split}-{i}", "suite": s, "split": split, "light": None, **sc}) + "\n")
        man["suites"][s] = {"about": BENCH_SUITES[s], "scenes": len(out[s])}
    with open(man_p, "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=1)
    short = {f"{k} {a}": per - v for (k, a), v in used.items() if v < per}
    print(f"[bench-build] {split}: " + ", ".join(f"{s} {len(out[s])}" for s in suites) + f" -> {args.bench_build}"
          + (f"; S01 still missing {short}" if short else ""), flush=True)


def bench_run():
    man_p, scenes_d = bench_dir_paths(args.bench)
    with open(man_p, encoding="utf-8") as f:
        man = json.load(f)
    if man.get("schema") != BENCH_SCHEMA:
        raise SystemExit(f"{man_p}: not a {BENCH_SCHEMA} manifest")
    sc0 = man["scene"]
    if sc0["layout"] != args.layout or abs(sc0["counter_top_m"] - args.counter_top) > 1e-6:
        raise SystemExit(f"benchmark scene {sc0['layout']} / counter {sc0['counter_top_m']}: run with the same "
                         "--layout and --counter-top")
    diff = {k: (v, os.environ.get(k)) for k, v in man["switches"].items() if os.environ.get(k) != v}
    if diff:
        raise SystemExit(f"set the benchmark's switches as they were (manifest, now): {diff}")
    contract = bundle_contract(args.fr2_bundle) if args.fr2_bundle else man.get("bundle")
    if contract and contract_problems(contract):
        raise SystemExit("bundle vs sim: " + "; ".join(contract_problems(contract)))
    if head_cam is None or not args.results_json:
        raise SystemExit("the benchmark needs the head camera and --results-json")
    suites = [s for s in args.bench_suites.split(",") if s] or list(man["suites"])
    items = {k for k in args.bench_items.split(",") if k}
    arms = {a for a in args.bench_arms.split(",") if a}
    scenes = []
    for s in suites:
        p_ = os.path.join(scenes_d, f"{s}.jsonl")
        if not os.path.exists(p_):
            raise SystemExit(f"{p_}: suite {s} is not in this benchmark")
        rows = [json.loads(line) for line in open(p_, encoding="utf-8") if line.strip()]
        rows = [r for r in rows if (not items or r["stages"][-1]["target"] in items)
                and (not arms or r["stages"][-1]["side"] in arms)]
        scenes += rows[:args.bench_limit] if args.bench_limit else rows
    done, redo = resume_rows(args.results_json, lambda r: r["case"], args.capture, CRIT) if args.resume else (set(), {})
    todo = [s for s in scenes if s["id"] not in done]
    local = bool(args.port)
    if local:
        from shop2_local_policy import LocalPolicy
        agent = LocalPolicy(args.port, len(ALL), POLICY_CAMS)
    else:
        from jetson_eval_transport import JetsonAgent
        if not (args.agent_profile and args.agent_version):
            raise SystemExit("--agent-url needs --agent-profile and --agent-version")
        agent = JetsonAgent(args.agent_url, args.agent_profile, args.agent_version, ALL, POLICY_CAMS, args.agent_namespace)
    steps = int(round(args.episode_seconds * HZ))
    print(f"[bench] {len(todo)} of {len(scenes)} scenes ({', '.join(suites)}) of {args.bench}; policy "
          f"{(contract or {}).get('id')} {(contract or {}).get('version')}", flush=True)
    try:
        for i, sc in enumerate(todo):
            seed = int(sc["seed"])
            apply_light(sc.get("light"))
            setup_eval_scene({"pos": np.array(sc["items"]["pos"]), "yaw": np.array(sc["items"]["yaw"])})
            stages, t0 = [], time.time()
            if CAP:
                CAP.start(row_case({"case": sc["id"]}))
            for j, stage in enumerate(sc["stages"]):
                print(f"[bench] {i + 1}/{len(todo)} {sc['id']} request {j + 1}/{len(sc['stages'])}: {stage['task']}",
                      flush=True)
                r = bench_stage(agent, local, seed, stage, steps)
                r["request"] = j + 1
                stages.append(r)
                print(f"[bench]   -> {'OK' if r['success'] else 'FAIL'} {r['reason'] or ''} "
                      f"(step {r['fail_step']}: {r['cause']}) {r['sim_s']} s sim"
                      f"{' early stop' if r['stopped_early'] else ''}", flush=True)
                if not r["success"]:
                    break  # the rest of the chain is not run: the scene is no longer the one asked about
            valid = all(s_["valid"] for s_ in stages)
            bad = next((s_ for s_ in stages if not s_["success"]), None)
            last = bad or stages[-1]
            row = {"case": sc["id"], "suite": sc["suite"], "split": sc["split"], "kind": sc["suite"], "seed": seed,
                   "target": last["target"], "side": last["side"], "grasp": last["grasp"], "task": last["task"],
                   "light": sc.get("light"), "requests": len(sc["stages"]), "requests_done": len(stages),
                   "success": bool(valid and bad is None and len(stages) == len(sc["stages"])), "valid": valid,
                   "reason": bad["reason"] if bad else None, "fc": bad["fc"] if bad else None,
                   "fail_request": bad["request"] if bad else None, "fail_step": bad["fail_step"] if bad else None,
                   "cause": bad["cause"] if bad else None, "stages": stages, "profile": args.agent_profile,
                   "version": args.agent_version, "transport": "local" if local else "jetson",
                   "benchmark": {k: man.get(k) for k in ("task", "version", "split")},
                   "wall_s": round(time.time() - t0, 1), "episode_seconds": args.episode_seconds,
                   "exec_steps": args.exec_steps}
            print(f"[bench] {i + 1}/{len(todo)} {sc['id']}: {'OK' if row['success'] else 'FAIL'} "
                  f"{row['reason'] or ''} {row['wall_s']} s", flush=True)
            write_case(row, redo.get(sc["id"]))
    finally:
        apply_light(None)
        if not local:
            agent.close()
    print("[bench] done", flush=True)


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
    link = JetsonLiveLink(ALL, POLICY_CAMS)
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
            images = grab_policy() if step % max(1, args.image_every) == 0 else None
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
    if args.bench_build:
        bench_build()
        return simulation_app.close()
    if args.fr2_agent != "policy" and not args.fr2_cases:
        raise SystemExit("--fr2-agent classic_bt / bt_vlm runs an FR2 case file: add --fr2-cases")
    if args.agent_url or args.port or args.fr2_agent != "policy":
        bench_run() if args.bench else fr2_run() if args.fr2_cases else evaluate_policy()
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
    saved = next_index = 0
    if args.resume and args.record:
        # only episode_NNNN.npz (other tools add episode_NNNN.<tag>.npz next to them); number after the highest one so a gap
        # never makes a new episode overwrite an old one
        done = [int(f[8:-4]) for f in os.listdir(args.record) if re.fullmatch(r"episode_\d+\.npz", f)]
        saved = len(done)
        next_index = max(done) + 1 if done else 0
        print(f"[resume] {saved} episodes already in {args.record}; numbering goes on from {next_index}", flush=True)
    for i in range(tries):
        if saved >= args.episodes:
            break
        seed = args.seed + i
        gap, pref = crowd_gap(seed) if (CROWD_RETRY and args.reach) else (None, None)
        crowded = gap is not None and gap < CROWD_GAP
        grasps = [pref, "side" if pref == "top" else "top"] if crowded else [None]
        for g_try in grasps:
            FORCE_GRASP[0] = g_try
            t0 = time.time()
            light = set_lighting(seed) if LIGHT_RAND else None
            try:
                rec, info = episode_fn(seed)
            finally:
                FORCE_GRASP[0] = None
            if light is not None and isinstance(info, dict):
                info["light"] = light
            if gap is not None and isinstance(info, dict):  # logged for every seed: to tune SHOP2_CROWD_GAP
                info["crowd_gap_m"] = round(gap, 4)
            if crowded and isinstance(info, dict):
                info.update(crowd_grasp=g_try, crowd_try=grasps.index(g_try) + 1)
            res = info if isinstance(info, dict) else {"ok": False, "fail_reason": info, "seed": seed}
            tag = f" [crowded {100 * gap:.1f} cm: {g_try}]" if crowded else ""
            print(f"[ep {seed}]{tag} {'OK' if rec else 'FAIL'} {res.get('fail_reason', '')} {time.time() - t0:.0f}s",
                  flush=True)
            if args.results_json:
                open(args.results_json, "a", encoding="utf-8").write(json.dumps(res) + "\n")
            if rec is not None and not res.get("ok") and KEEP_FAILS:  # debug copy of a failed place, not an episode
                os.makedirs(KEEP_FAILS, exist_ok=True)
                save_episode(rec, os.path.join(KEEP_FAILS, f"fail_{seed}.npz"), info)
                print(f"[keep-fails] saved {KEEP_FAILS}/fail_{seed}.npz", flush=True)
                rec = None
            if rec is not None:
                break
        if rec is not None:
            saved += 1
            if args.record:
                save_episode(rec, os.path.join(args.record, f"episode_{next_index:04d}.npz"), info)
                next_index += 1
    print(f"[done] {saved}/{args.episodes} saved", flush=True)
    if not args.headless:
        while simulation_app.is_running():
            simulation_app.update()
    simulation_app.close()


if __name__ == "__main__":
    main()
