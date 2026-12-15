"""Shelf-picking sim of task `shelfpicking_local_data` (spec 008), started from `shelf_pick_sim.py` (left unchanged).

Same scene, expert and wire protocol as the old sim, plus:
- per-trial telemetry at 30 Hz (gripper command / width, held item, tool tip in the shelf, target position), item poses
  before and after, and arm / hand contacts with the shelf (PhysX contact report; if that API is not available the
  contacts are recorded as "not measured");
- failure classes FC01-FC08 from `shelf_local_fc.classify` in every trial record (environment data: never in an
  episode file or a policy request);
- scenario sets built step by step (`--mode scenarios --until-feasible N`): slot k of suite S in version V / split P
  always has seed `base(P, V) + 2000 * index(S) + k`, so extra trials use slots not used before and stay reproducible.

    <isaac>\\python.bat shelf_local_sim.py --headless --mode expert --episodes 1 --seed 100000 --results-json t.jsonl
    <isaac>\\python.bat shelf_local_sim.py --headless --mode scenarios --bench-dir <b>/v1/dev --split dev --version v1 \\
        --suites E01,E02 --until-feasible 20
    <isaac>\\python.bat shelf_local_sim.py --headless --mode policy --port 5555 --bench-dir <b>/v1/dev --split dev \\
        --trials-per-suite E01:20,E02:20 --skip-used used.json --results-json run.jsonl --run-id R
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--record-depth", action="store_true", help="save wrist depth aligned with the recorded RGB")
parser.add_argument("--episodes", type=int, default=5)
parser.add_argument("--seed", type=int, default=100000, help="episode i uses seed + i (training 0-39999, test >= 100000)")
parser.add_argument("--results-json", default="")
parser.add_argument("--save-frames", default="", help="debug: save camera frames of the first episode here")
parser.add_argument("--ycb-dir", default=os.environ.get("SHELF_YCB_DIR", ""),
                    help="local copy of the YCB models (<name>.usd + Materials/Textures); empty = Isaac's asset store")
parser.add_argument("--front-cam", default="", help="debug: front camera 'ex,ey,ez,tx,ty,tz[,focal]' (eye, look-at)")
parser.add_argument("--warehouse", action="store_true", help="load Isaac's warehouse around the cell (slower)")
parser.add_argument("--mode", choices=["expert", "record", "policy", "dagger", "scenarios", "classic_bt", "hybrid_bt",
                                        "grounding"],
                    default="expert",
                    help="expert: scripted skill, scored; record: expert, successful skills saved to --record as "
                         "episode_*.npz (npz_to_lerobot.py); policy: the in-bin skill comes from a policy server; "
                         "dagger: the policy starts the skill, the expert takes over (wrong lane, or a random time) and "
                         "finishes it from that state, the expert's part saved to --record as in record; "
                         "classic_bt / hybrid_bt: the PRD's baselines, the expert's hand-written skill on what the wrist "
                         "RGB-D camera sees (no ground truth): classic_bt finds the target by its catalog size, hybrid_bt "
                         "asks a VLM (vlm_client.py) whether it can be picked and where it is")
parser.add_argument("--record", default="", help="record mode: directory for episode_*.npz")
parser.add_argument("--port", type=int, default=0, help="policy mode: policy server port (wire.py)")
parser.add_argument("--agent-url", default="",
                    help="policy mode, Jetson Check: the robot-agent on the Jetson (base URL up to /api/vla) infers each "
                         "chunk from observations sent over ROS 2 (jetson_eval_transport.py) instead of a policy server")
parser.add_argument("--agent-profile", default="", help="Jetson Check: bundle id deployed on the Jetson")
parser.add_argument("--agent-version", default="", help="Jetson Check: bundle version deployed on the Jetson")
parser.add_argument("--agent-namespace", default="franka_sim", help="Jetson Check: robot namespace of the bundle")
parser.add_argument("--exec-steps", type=int, default=10, help="policy mode: actions executed per chunk")
parser.add_argument("--smooth", choices=["none", "blend", "ensemble"], default="blend",
                    help="policy mode (policy server): smooth the switch between chunks. blend (default, as the "
                         "robot-agent does on the robot, motion.rs): the first --blend-steps actions of a new chunk fade "
                         "in from the old chunk's unexecuted tail; ensemble: infer every control step and average the "
                         "overlapping chunks (ACT temporal ensembling); none: execute each chunk as predicted")
parser.add_argument("--blend-steps", type=int, default=8,
                    help="--smooth blend: actions faded in from the old chunk (the robot-agent blends at most 8)")
parser.add_argument("--ensemble-k", type=float, default=0.01,
                    help="--smooth ensemble: weight exp(-k * i), i = 0 for the oldest prediction (ACT's m)")
parser.add_argument("--skill-seconds", type=float, default=15.0, help="policy mode: time limit of the in-bin skill")
parser.add_argument("--tool", choices=["gripper", "suction"], default="gripper",
                    help="end effector: the Franka hand's parallel fingers, or a suction rod (Vulcan-style)")
parser.add_argument("--ranges", default="",
                    help='scene variation (map-v1): JSON (or @file with it) {"visual": [lo, hi], "spatial": [...], "geometry": [...], '
                         '"physical": [...]} on a 0-100 axis; each episode draws its values from these ranges (20%% '
                         'nominal, 50%% one group, 30%% two groups). Empty: every group at 50 (the fixed scene)')
parser.add_argument("--target-demos", type=int, default=0,
                    help="record mode: stop once this many demos are saved (--episodes is then the attempt cap)")
parser.add_argument("--dart-noise", type=float, default=0.0,
                    help="record mode, gripper: DART noise (rad, std per arm joint) on the executed arm targets while "
                         "the skill reaches and extracts; the recorded action stays the expert's clean target, so the "
                         "demos show the expert pulling back from small deviations. 0: off")
parser.add_argument("--dart-tau", type=float, default=0.25, help="record mode: DART noise correlation time (s)")
parser.add_argument("--dart-taper", type=float, default=0.3,
                    help="record mode: the DART noise fades to 0 over the last N s of the reach and of the extract, so "
                         "the fingers close on the planned pose")
parser.add_argument("--hard-target", action="store_true",
                    help="record / dagger on seeds: only scenes where another front item is taller than the target (the "
                         "policy picked the taller neighbour instead: 12 of 12 wrong picks, 07/12)")
parser.add_argument("--front-target", type=int, default=-1,
                    help="seeds: take the K-th front item as the target instead of the random one (the layout stays "
                         "the same). Two runs on the same seeds with K=0 and K=1 give pairs of demos with the same "
                         "picture and different instructions, so a policy can only fit them by reading the "
                         "instruction (08/12: TurboVLA ignored it). No K-th front item: no target, the seed is skipped")
parser.add_argument("--takeover-window", default="0.3,1.8",
                    help="dagger: the expert takes over at a random time in this window (s after the skill starts) if "
                         "the policy has not headed into the wrong lane before; plus80k reached the bin at ~1.1 s and "
                         "closed at ~1.95 s (07/12), a later time never comes")
parser.add_argument("--min-target-height", type=float, default=0.0,
                    help="record mode: skip (refuse) episodes whose target is shorter than this (m); 0.14 keeps the tall "
                         "items (soup can, sugar box, mustard bottle, wood block)")
parser.add_argument("--scenarios", default="",
                    help="expert / policy: replay the scenes of this manifest (from --mode scenarios) instead of seeds")
parser.add_argument("--split", choices=["dev", "test"], default="dev",
                    help="scenarios: which split to generate / replay (dev: values 10-90; test: 0-10 and 90-100)")
parser.add_argument("--suites", default="", help="scenarios: comma-separated suite ids (default: every supported suite)")
parser.add_argument("--per-suite", type=int, default=20, help="scenarios: feasible scenes per suite to generate")
parser.add_argument("--out", default="", help="scenarios: manifest file to write (rewritten after every scene)")
parser.add_argument("--bench-dir", default="", help="scenario set folder (<root>/benchmarks/shelfpicking_local_data/<V>/<split>)")
parser.add_argument("--version", default="v1", help="scenarios: scenario set version (seed base)")
parser.add_argument("--until-feasible", type=int, default=0, help="scenarios: add slots until each suite has this many feasible")
parser.add_argument("--trials-per-suite", default="", help="expert / policy on a scenario set: S1:M1,S2:M2 trials per suite")
parser.add_argument("--skip-used", default="", help="JSON list of scenario ids already used by this merge key")
parser.add_argument("--trial-plan", default="",
                    help="JSON list of trials built by the backend (spec 009): a checked scene layout (items, bin, target "
                         "as saved) with its own id, suite, part and scope; the scope's lighting / mass / friction are "
                         "applied on top of the saved layout (they do not change whether the expert can do it)")
parser.add_argument("--run-id", default="", help="written into every trial record")
parser.add_argument("--media-dir", default="",
                    help="trial videos (shelf_local_video.py): folder of this run's sampled videos, contact sheets and "
                         "index.jsonl; empty = no video")
parser.add_argument("--media-quota", default="", help="JSON {counts: {'<suite>|<class>': n}}: videos earlier runs kept")
parser.add_argument("--media-suite", default="",
                    help="suite of a replayed E01 pass (F0x / P0x): names the videos and counts the quota under it")
parser.add_argument("--media-label", default="", help="controller name shown on the videos (checkpoint label)")
parser.add_argument("--pose-stress", choices=["P01", "P02"], default=None,
                    help="object-pose stress on the replayed scenes (shelf_local_pose.py): P01 target pose, P02 clutter "
                         "(test only); the level follows --split")
# spec 009 (contracts/sim-and-train-scripts.md): none of these touch what is recorded into episode files
parser.add_argument("--expert-range", default="", help="expert handover range JSON: fills handover.in_range")
parser.add_argument("--round", type=int, default=0, help="scenario set: after N trials of a suite apply --stop-below")
parser.add_argument("--stop-below", type=float, default=None,
                    help="skip the rest of a suite when the Wilson 95%% upper bound of its success rate is below this")
parser.add_argument("--end-at-handover", action="store_true",
                    help="policy: end the trial at handover (stage 'handover', tote 'not run'); pre-screening only")
parser.add_argument("--render", choices=["always", "on-demand"], default="always",
                    help="on-demand: physics steps without rendering, full render on the step before each observation "
                         "(policy / scenarios only; enable only after render_parity_check.py passes)")
parser.add_argument("--obs-log", default="", help="debug (render_parity_check.py): sha256 of every policy observation")
parser.add_argument("--asset-root", default=os.environ.get(
    "ISAAC_ASSET_ROOT", "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0"))
args = parser.parse_args()
if args.render == "on-demand" and args.mode not in ("policy", "scenarios", "grounding"):
    parser.error("--render on-demand is only for --mode policy, scenarios or grounding (record / expert always render)")
if args.agent_url and (args.mode != "policy" or args.port or not args.agent_profile or not args.agent_version):
    parser.error("--agent-url needs --mode policy, --agent-profile and --agent-version, and no --port")
if args.end_at_handover and args.mode != "policy":
    parser.error("--end-at-handover is only for --mode policy")
if args.round and args.stop_below is None:
    parser.error("--round needs --stop-below")
ON_DEMAND = args.render == "on-demand"
GROUNDING_RENDER_STEPS = int(os.environ.get("GROUNDING_RENDER_STEPS", "60"))
BASELINE = args.mode in ("classic_bt", "hybrid_bt")

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": args.headless, "width": 1280, "height": 720})

import isaacsim.core.experimental.utils.stage as stage_utils  # noqa: E402
import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.experimental.prims import Articulation, RigidPrim, XformPrim  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera  # noqa: E402
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import shelf_local_fc as lfc  # noqa: E402
import shelf_local_pose as lpose  # noqa: E402
import shelf_local_video as lvid  # noqa: E402
import shelf_perception as sp  # noqa: E402
from chunk_smoothing import Ensemble, blend  # noqa: E402
from motion_jitter import motion_jitter  # noqa: E402
from shelf_reach_scan import Chain  # noqa: E402
from shelf_reach_scan import ik as _ik  # noqa: E402
from wire import HOST, recv_msg, send_msg  # noqa: E402

PHYSICS_HZ = 60.0
REC_EVERY = 2  # record / control at 30 Hz
W, H = 640, 480

def franka_urdf():
    """The Franka URDF shipped with the Isaac Sim running this script (cuMotion extension), so the script works wherever
    Isaac is installed. `SHELF_FRANKA_URDF` overrides it. This script runs on Isaac's own Python:
    <isaac>/kit/python/python.exe, so the install root is two levels above the interpreter's folder."""
    override = os.environ.get("SHELF_FRANKA_URDF")
    if override:
        path = Path(override)
    else:
        isaac = Path(sys.executable).resolve().parents[2]
        path = isaac / "exts" / "isaacsim.robot_motion.cumotion" / "robot_configurations" / "franka" / "robot.urdf"
    if not path.is_file():
        raise SystemExit(f"[sim] Franka URDF not found at {path}; run with Isaac Sim's python.bat or set SHELF_FRANKA_URDF")
    return path


URDF = franka_urdf()
# Franka Panda and FR3 share the kinematic chain; joint limits are read from the FR3 articulation at start.
GRIPPER = args.tool == "gripper"
# Bins (row, col) this arm cannot serve from its stand with one continuous IK branch (straight-line planner; a
# collision-aware planner such as cuMotion may recover them). The layout never puts the target there.
if GRIPPER:
    HAND_TO_TIP = 0.1034  # hand origin -> TCP between the finger pads
    BASE_Z, FACE_X = 0.70, 0.55  # whole-path planning with the fingers held horizontal (grip_scan)
    UNSERVED = {(0, 0), (1, 0), (0, 1)}  # of the 2 x 4 wide bins: (0, 0), (1, 0) out of reach (grip_scan_wide);
    # (0, 1): the elbow catches the tote when the hand reaches down into it (100-seed check: 4/4 missed)
else:
    HAND_TO_TIP = 0.255  # hand origin -> suction cup tip along the hand's z (fingertips end at ~0.10)
    BASE_Z, FACE_X = 0.70, 0.66  # whole-path planning (insert, lift, out, rise, slide, tote): 10/12 bins
    UNSERVED = {(0, 0), (2, 1)}
ROD = (0.105, 0.255, 0.015)  # suction rod: start, end along hand z, radius
CUP_R = 0.015  # item face must be at least 2 x CUP_R wide and high for the cup to seal
GRIP_MAX = 0.08  # widest finger gap (2 x 0.04 m)
# Failure classes (score / failure_classes). Starting values to review with the team, not calibrated yet.
CLOSE_CMD = 0.01  # gripper command under this counts as closing (the expert squeezes with 0.0; items are >= 6 cm wide)
TILT_MAX_DEG = 20.0  # FC06: a neighbour whose up axis turned more than this is "tilted"
SETTLE_CHECK_S = 0.3  # FC07: extra settle after the episode to see whether the target is still moving
SETTLE_DRIFT_M = 0.01  # FC07: target moved more than this during that settle = not at rest
FINGER_T = 0.012  # each finger's width outside its pad: the room it needs beside the item
PAD = 0.015  # how far the pads reach over a box's front
# FR3 hand body, measured in the hand frame (Isaac bounding box): +-0.104 m across the finger axis, +-0.049 m across
# the other, front face 0.078 m along the approach, i.e. 0.025 m behind the TCP; pads end 0.013 m beyond the TCP.
HAND_HALF_W, HAND_HALF_H, HAND_FRONT, PAD_TIP = 0.104, 0.049, 0.1034 - 0.078, 0.013
# fingers close along world y, with one fixed roll (the wrist camera must see the same view every episode; this roll
# reaches more bins than the opposite one, so the camera sits on the hand's -x side, which is up)
LATERAL = np.array([0.0, 1.0, 0.0]) if GRIPPER else None


def ik(*a, **k):
    return _ik(*a, lateral=LATERAL, either_sign=False, **k)
# gripper: 2 columns of 0.48 m bins (same ~1 m pod). In 0.33 m bins the 20 cm wide Franka hand hit the side walls
# or the neighbours in most layouts (60-seed check: 44 refused, 5 placed); suction keeps Vulcan's narrower bins.
COLS, ROWS = (2, 4) if GRIPPER else (3, 4)
BIN_W, BIN_H, BIN_D, BOARD, BOTTOM, LIP = 0.48 if GRIPPER else 0.33, 0.30, 0.35, 0.02, 0.45, 0.025
GRIP_Z = LIP + 0.010 + HAND_HALF_H + 0.001  # above the bin floor: the hand body clears the lip by 1 cm
SHELF_W = COLS * BIN_W
TOTE = {"center": (0.30, -0.60, 0.40), "size": (0.45, 0.40, 0.15), "wall": 0.01}  # floor top at z = 0.40
HOME = np.array([0.0, -0.6, 0.0, -2.2, 0.0, 1.8, 0.785])
FRONT_EYE, FRONT_AT, FRONT_FOCAL = (0.05, -0.15, 2.35), (0.62, -0.05, 1.00), 14.0  # scene camera above, sees every bin + the tote (01/12; was behind the arm)
WRIST_FOCAL, APERTURE = 12.0, 20.955  # mm; square pixels, so fx = fy = W * focal / aperture
GRASP_MIN_GAP = 0.01  # baselines: fingers stopped wider than this on closing = something is between them (items >= 6 cm)

# name, shape, size (depth x, width y, height z) or (diameter, height), colour (rgb), mass kg. The collider keeps these
# simple shapes (physics, planning and scoring unchanged); what the cameras see is the YCB model of the same product
# (ycb_model), fitted to that size (local-map-v2, 01/12). The colour is only the fallback when the model cannot load.
ITEMS = [
    ("cracker box", "box", (0.10, 0.07, 0.12), (0.85, 0.10, 0.10), 0.30),
    ("sugar box", "box", (0.08, 0.065, 0.16), (0.10, 0.25, 0.85), 0.40),
    ("pudding box", "box", (0.12, 0.06, 0.10), (0.10, 0.65, 0.20), 0.25),
    ("wood block", "box", (0.09, 0.065, 0.20), (0.90, 0.80, 0.10), 0.45),
    ("foam brick", "box", (0.07, 0.10, 0.08), (0.92, 0.92, 0.92), 0.20),  # the one too wide to grip
    ("coffee can", "cyl", (0.07, 0.11), (0.95, 0.50, 0.05), 0.35),
    ("soup can", "cyl", (0.06, 0.14), (0.55, 0.15, 0.70), 0.30),
    ("mustard bottle", "cyl", (0.06, 0.19), (0.08, 0.08, 0.08), 0.50),
]
YCB_MODEL = {"cracker box": "003_cracker_box", "sugar box": "004_sugar_box", "pudding box": "008_pudding_box",
             "wood block": "036_wood_block", "foam brick": "061_foam_brick", "coffee can": "002_master_chef_can",
             "soup can": "005_tomato_soup_can", "mustard bottle": "006_mustard_bottle"}
# Isaac's public asset store; a local copy (same layout: <name>.usd + Materials/Textures/) via --ycb-dir for offline hosts
YCB_URL = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Props/YCB/Axis_Aligned"


# ------------------------------------------------------------------------------------------------ scene variation
# Đạt's four groups on a 0-100 axis (map-v1). 50 is the fixed scene used before 30/11, so old seeds and results hold.
MAP_VERSION = "local-map-v2"  # v2 (01/12): scene camera above the shelf, YCB-looking items
# Keep in sync with src.services.shelf_local.TRIAL_RULE_VERSION.
TRIAL_RULE_VERSION = "id-domain-v2"
# sim2 (07/12): policy starts from the expert's park (grip_plan) and chunks blend by default; sim1 policy runs at bins
# (2,2), (3,1), (3,2) started from a pose the demos never had. Keep in sync with src.services.shelf_local.SIM_REVISION.
SIM_REVISION = "sim2"
SIM_VERSION = f"{MAP_VERSION}+{lfc.FC_VERSION_V2}+{SIM_REVISION}+{TRIAL_RULE_VERSION}"  # scene/scoring/trial-rule merge key
GROUPS = ("visual", "spatial", "geometry", "physical")
APPLIED = ("visual", "spatial", "physical")  # geometry: recorded as None until the shelf / item sizes can vary
NOMINAL = 50.0


EXPERT_RANGE = json.loads(Path(args.expert_range).read_text(encoding="utf-8")) if args.expert_range else None


def parse_ranges(text):
    if not text:
        return {g: (NOMINAL, NOMINAL) for g in GROUPS}
    raw = json.loads(Path(text[1:]).read_text(encoding="utf-8") if text.startswith("@") else text)
    out = {}
    for g in GROUPS:
        lo, hi = raw.get(g, (NOMINAL, NOMINAL))
        lo, hi = float(lo), float(hi)
        if not 0 <= lo <= hi <= 100:
            raise SystemExit(f"--ranges: {g} must satisfy 0 <= lo <= hi <= 100, got {lo}, {hi}")
        out[g] = (lo, hi)
    return out


# Suites the sim can build (Đạt's E01-E10): which values vary. Position / clutter splits into its two sim parameters,
# jitter (pose) and items behind (occlusion). Not built yet: E03 Clutter (the gripper layout is fixed at 2 lanes), E05,
# E06 and C3 (geometry).
SUITE_VARY = {
    "E01": (), "E02": ("spatial_jitter",), "E04": ("spatial_behind",), "E07": ("visual",), "E08": ("physical",),
    "E09": (), "C1": ("spatial_jitter", "spatial_behind"), "C2": ("visual", "spatial_behind"),
}
UNSUPPORTED_SUITES = ("E03", "E05", "E06", "C3")


def suite_scope(suite, split, rng):
    """Values of one scenario: the suite's varied values drawn from the split's band (dev 10-90; test 0-10 or 90-100),
    everything else nominal."""
    scope = {g: NOMINAL for g in GROUPS}
    scope["geometry"] = None
    for key in SUITE_VARY[suite]:
        if split == "dev":
            v = rng.uniform(10.0, 90.0)
        else:
            v = rng.uniform(0.0, 10.0) if rng.random() < 0.5 else rng.uniform(90.0, 100.0)
        scope[key] = round(float(v), 1)
    return scope


def sample_scope(seed, ranges):
    """This episode's value per group. Its own random stream (not the layout's), so with every group at 50 the layouts
    are the ones of the fixed scene. Nominal = 50 clamped into the group's range."""
    rng = np.random.default_rng([seed, 7])
    nominal = {g: float(np.clip(NOMINAL, *ranges[g])) for g in GROUPS}
    k = rng.random()
    n_var = 0 if k < 0.15 else 1 if k < 0.55 else 2 if k < 0.85 else min(3, len(APPLIED))
    varied = [] if n_var == 0 else list(rng.choice(APPLIED, size=n_var, replace=False))
    scope = {g: round(float(rng.uniform(*ranges[g])), 1) if g in varied else nominal[g] for g in GROUPS}
    scope["geometry"] = None
    return scope, varied


# ------------------------------------------------------------------------------------------------ helpers
def bin_origin(r, c):
    """Front-left-bottom inner corner of bin (row r from the bottom, column c from the left seen from the robot)."""
    y_left = SHELF_W / 2 - c * BIN_W - BOARD / 2
    return np.array([FACE_X, y_left, BOTTOM + r * BIN_H])


def look_at_quat(eye, target, up=(0.0, 0.0, 1.0)):
    """USD camera orientation (wxyz): looks along -Z local with +Y up."""
    f = np.asarray(target, float) - np.asarray(eye, float)
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    R = np.stack([s, u, -f], axis=1)
    w = np.sqrt(max(1e-9, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    return np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)])


def box(stage, path, center, size, color, collide=True):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xf = UsdGeom.Xformable(cube)
    xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    xf.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    if collide:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return cube.GetPrim()


# ------------------------------------------------------------------------------------------------ scene
class Sim:
    def __init__(self):
        stage_utils.create_new_stage()
        SimulationManager.set_physics_dt(1.0 / PHYSICS_HZ)
        self.stage = stage = omni.usd.get_context().get_stage()
        self.t, self.frames = 0, None
        self.rec, self.last_target, self.tool_cmd = None, None, 0.0
        self.video, self.phase, self.park_shift_cm = None, "", None  # trial video (--media-dir), its phase label
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdPhysics.Scene.Define(stage, "/World/physicsScene")
        if args.warehouse:
            stage_utils.add_reference_to_stage(
                usd_path=f"{args.asset_root}/Isaac/Environments/Simple_Warehouse/warehouse.usd", path="/World/Warehouse")
        else:
            box(stage, "/World/Floor", (0, 0, -0.01), (6, 6, 0.02), (0.4, 0.4, 0.42))
        self.dome = dome = UsdLux.DomeLight.Define(stage, "/World/Light")
        dome.CreateIntensityAttr(1500.0)
        self.sun = sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
        sun.CreateIntensityAttr(2500.0)
        UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(-40, 10, 0))

        box(stage, "/World/Pedestal", (0, 0, BASE_Z / 2), (0.3, 0.3, BASE_Z), (0.25, 0.25, 0.28))
        self._shelf(stage)
        self._tote(stage)
        stage_utils.add_reference_to_stage(
            usd_path=f"{args.asset_root}/Isaac/Robots/FrankaRobotics/FrankaFR3/fr3.usd", path="/World/Robot")
        XformPrim("/World/Robot").set_world_poses(positions=np.array([[0.0, 0.0, BASE_Z]]),
                                                  orientations=np.array([[1.0, 0.0, 0.0, 0.0]]))
        self.hand_path = self._find("/World/Robot", "hand")
        if GRIPPER:
            self._finger_setup(stage)
        else:
            self._rod(stage)
        self.items = {}
        for i, (name, shape, size, color, mass) in enumerate(ITEMS):
            self.items[name] = self._item(stage, i, name, shape, size, color, mass)
        self.cams = self._cameras(stage)

        self.tl = omni.timeline.get_timeline_interface()
        self.tl.play()
        simulation_app.update()
        root = self._articulation_root("/World/Robot")
        self.art = Articulation(root)
        self.dof = list(self.art.dof_names)
        self.arm = [i for i, n in enumerate(self.dof) if "finger" not in n][:7]
        self.fingers = [i for i, n in enumerate(self.dof) if "finger" in n]
        lo, hi = (v.numpy()[0] for v in self.art.get_dof_limits())
        self.chain = Chain(str(URDF), "panda_hand", HAND_TO_TIP)
        self.chain.lower, self.chain.upper = lo[self.arm] + 0.02, hi[self.arm] - 0.02
        self.hand = XformPrim(self.hand_path)
        self.suction = None
        print(f"[sim] articulation {root}; dofs {self.dof}; arm {self.arm}; hand {self.hand_path}")
        print(f"[sim] FR3 arm limits lo {np.round(lo[self.arm], 3).tolist()} hi {np.round(hi[self.arm], 3).tolist()}")
        self.tel = None  # telemetry of the running trial (see start_telemetry)
        self.skill_t0, self.handover_t, self.infer_ms = None, None, []  # spec 009: per trial, reset in main()
        self.contacts_ok = self._contact_setup()
        self.set_arm(HOME)
        for _ in range(30):
            simulation_app.update()
        self._check_fk()

    # -------------------------------------------------------------------- telemetry (spec 008)
    def _contact_setup(self):
        """Contact report on every rigid link of the robot (threshold 0). False when the API is missing: FC04 is then
        "not measured" instead of a guess. Not run on Isaac 6.0.1 yet (research R2)."""
        try:
            from pxr import PhysxSchema

            n = 0
            for prim in Usd.PrimRange(self.stage.GetPrimAtPath("/World/Robot")):
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    api = PhysxSchema.PhysxContactReportAPI.Apply(prim)
                    api.CreateThresholdAttr().Set(0.0)
                    n += 1
            from omni.physx import get_physx_simulation_interface

            self._physx_sim = get_physx_simulation_interface()
            print(f"[sim] contact report on {n} robot links", flush=True)
            return n > 0
        except Exception as e:  # noqa: BLE001 - any failure means "not measured", never a crash
            print(f"[sim] contact report unavailable ({e}); FC04 not measured", flush=True)
            return False

    def _read_contacts(self):
        if not self.contacts_ok or self.tel is None:
            return
        try:
            from pxr import PhysicsSchemaTools

            headers, data = self._physx_sim.get_contact_report()
            for h in headers:
                a0 = str(PhysicsSchemaTools.intToSdfPath(h.actor0))
                a1 = str(PhysicsSchemaTools.intToSdfPath(h.actor1))
                robot, shelf = (a0, a1) if a0.startswith("/World/Robot") else (a1, a0)
                if not (robot.startswith("/World/Robot") and shelf.startswith("/World/Shelf")):
                    continue
                imp = sum(float(np.linalg.norm(np.asarray(data[h.contact_data_offset + k].impulse)))
                          for k in range(h.num_contact_data))
                key = (robot.rsplit("/", 1)[-1], shelf.rsplit("/", 1)[-1])
                c = self.tel["contacts"].setdefault(key, {"link": key[0], "shelf_part": key[1], "max_force_n": 0.0,
                                                          "first_t": round(self.t / PHYSICS_HZ, 3), "steps": 0})
                c["max_force_n"] = round(max(c["max_force_n"], imp * PHYSICS_HZ), 2)
                c["steps"] += 1
        except Exception as e:  # noqa: BLE001
            print(f"[sim] contact report failed ({e}); FC04 not measured from here on", flush=True)
            self.contacts_ok = False

    def start_telemetry(self, target, candidates):
        self.tel = {"target": target, "candidates": list(candidates), "t": [], "grip_cmd": [], "grip_width": [],
                    "held": [], "tip_in_shelf": [], "target_pos": [], "tip_pos": [], "tip_quat": [], "contacts": {}}

    def _sample(self):
        tel = self.tel
        tip = self.tip_world()[0]
        tel["t"].append(round(self.t / PHYSICS_HZ, 3))
        tel["grip_cmd"].append(float(self.tool_cmd))
        tel["grip_width"].append(self.gap() if GRIPPER else float(self.suction is not None))
        tel["held"].append(self.held_item(tel["candidates"]) if GRIPPER else None)
        tel["tip_in_shelf"].append(bool(tip[0] >= FACE_X - 0.06))
        tel["target_pos"].append([round(float(v), 4) for v in self.pos(tel["target"])])
        tel["tip_pos"].append([round(float(v), 4) for v in tip])
        tel["tip_quat"].append([round(float(v), 5) for v in self.hand.get_world_poses()[1].numpy()[0]])  # wxyz

    def stop_telemetry(self):
        tel, self.tel = self.tel, None
        return tel

    # -------------------------------------------------------------------- building
    def _find(self, root, word):
        for p in Usd.PrimRange(self.stage.GetPrimAtPath(root)):
            if p.GetName().endswith(word) and p.HasAPI(UsdPhysics.RigidBodyAPI):
                return str(p.GetPath())
        raise SystemExit(f"[sim] no rigid body named *{word} under {root}")

    def _articulation_root(self, root):
        for p in Usd.PrimRange(self.stage.GetPrimAtPath(root)):
            if p.HasAPI(UsdPhysics.ArticulationRootAPI):
                return str(p.GetPath())
        return root

    def _shelf(self, stage):
        frame = (0.55, 0.52, 0.45)
        depth_c = FACE_X + BIN_D / 2
        z0, z1 = BOTTOM - BOARD, BOTTOM + ROWS * BIN_H
        for r in range(ROWS + 1):  # horizontal boards: bin floors / ceilings
            z = BOTTOM + r * BIN_H - BOARD / 2
            box(stage, f"/World/Shelf/board_{r}", (depth_c, 0, z), (BIN_D, SHELF_W + BOARD, BOARD), frame)
            if r < ROWS:  # lip at the front of each floor
                box(stage, f"/World/Shelf/lip_{r}", (FACE_X + 0.005, 0, BOTTOM + r * BIN_H + LIP / 2),
                    (0.01, SHELF_W, LIP), (0.75, 0.62, 0.25))
        for c in range(COLS + 1):  # side walls
            y = SHELF_W / 2 - c * BIN_W
            box(stage, f"/World/Shelf/wall_{c}", (depth_c, y, (z0 + z1) / 2), (BIN_D, BOARD, z1 - z0), frame)
        box(stage, "/World/Shelf/back", (FACE_X + BIN_D + BOARD / 2, 0, (z0 + z1) / 2), (BOARD, SHELF_W, z1 - z0), frame)
        box(stage, "/World/Shelf/legs", (depth_c, 0, z0 / 2), (BIN_D, SHELF_W, z0), (0.35, 0.33, 0.30))

    def _tote(self, stage):
        (cx, cy, cz), (sx, sy, sz), t = TOTE["center"], TOTE["size"], TOTE["wall"]
        col = (0.15, 0.35, 0.65)
        box(stage, "/World/Tote/floor", (cx, cy, cz - t / 2), (sx, sy, t), col)
        box(stage, "/World/Tote/stand", (cx, cy, (cz - t) / 2), (sx * 0.8, sy * 0.8, cz - t), (0.3, 0.3, 0.3))
        for k, (dx, dy, ex, ey) in enumerate([(sx / 2, 0, t, sy), (-sx / 2, 0, t, sy), (0, sy / 2, sx, t), (0, -sy / 2, sx, t)]):
            box(stage, f"/World/Tote/wall_{k}", (cx + dx, cy + dy, cz + sz / 2), (ex, ey, sz), col)

    def _finger_setup(self, stage):
        """Finger drives that squeeze like the Franka hand (70 N continuous) and high-friction pads: a friction grasp
        must hold a 0.5 kg item through the carry."""
        mat = UsdShade.Material.Define(stage, "/World/finger_pad_mat")
        pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        pm.CreateStaticFrictionAttr(1.2)
        pm.CreateDynamicFrictionAttr(1.0)
        for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Robot")):
            n = prim.GetName()
            if "finger_joint" in n and prim.IsA(UsdPhysics.PrismaticJoint):
                d = UsdPhysics.DriveAPI.Get(prim, "linear")
                if not d:
                    d = UsdPhysics.DriveAPI.Apply(prim, "linear")
                old = [a.Get() if a else None for a in (d.GetStiffnessAttr(), d.GetDampingAttr(), d.GetMaxForceAttr())]
                (d.GetStiffnessAttr() or d.CreateStiffnessAttr()).Set(2000.0)
                (d.GetDampingAttr() or d.CreateDampingAttr()).Set(100.0)
                (d.GetMaxForceAttr() or d.CreateMaxForceAttr()).Set(70.0)
                print(f"[sim] {n} drive (stiffness, damping, max force) {old} -> (2000, 100, 70)")
            if "finger" in n and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.strongerThanDescendants, "physics")

    def _rod(self, stage):
        a, b, r = ROD
        rod = UsdGeom.Cylinder.Define(stage, f"{self.hand_path}/suction_rod")
        rod.CreateAxisAttr("Z")
        rod.CreateRadiusAttr(r)
        rod.CreateHeightAttr(b - a)
        UsdGeom.Xformable(rod).AddTranslateOp().Set(Gf.Vec3d(0, 0, (a + b) / 2))
        rod.CreateDisplayColorAttr([Gf.Vec3f(0.7, 0.7, 0.72)])
        UsdPhysics.CollisionAPI.Apply(rod.GetPrim())

    def _item(self, stage, i, name, shape, size, color, mass):
        path = f"/World/Items/item_{i}"
        if shape == "box":
            prim = box(stage, path, (2 + i * 0.3, 2, 0.2), size, color)
        else:
            cyl = UsdGeom.Cylinder.Define(stage, path)
            cyl.CreateAxisAttr("Z")
            cyl.CreateRadiusAttr(size[0] / 2)
            cyl.CreateHeightAttr(size[1])
            UsdGeom.Xformable(cyl).AddTranslateOp().Set(Gf.Vec3d(2 + i * 0.3, 2, 0.2))
            cyl.CreateDisplayColorAttr([Gf.Vec3f(*color)])
            UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())
            prim = cyl.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)
        mat = UsdShade.Material.Define(stage, f"{path}_mat")
        pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        pm.CreateStaticFrictionAttr(0.6)
        pm.CreateDynamicFrictionAttr(0.5)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
        dims = (size[0], size[1], size[2]) if shape == "box" else (size[0], size[0], size[1])
        vis = self._ycb_visual(stage, i, name, dims, prim)
        return {"path": path, "rigid": RigidPrim(path), "shape": shape, "dims": np.array(dims), "mass": mass,
                "mass_attr": UsdPhysics.MassAPI(prim).GetMassAttr(), "friction": pm, "vis": vis}

    def _ycb_visual(self, stage, i, name, dims, collider):
        """What the cameras see: the product's YCB model, turned (axis permutation, a proper rotation) and scaled so its box
        matches the collider's, under /World/ItemVis (no physics). The collider is hidden. None = keep the plain shape."""
        model = YCB_MODEL.get(name)
        if not model:
            return None
        url = f"{args.ycb_dir.rstrip('/')}/{model}.usd" if args.ycb_dir else f"{YCB_URL}/{model}.usd"
        root = UsdGeom.Xform.Define(stage, f"/World/ItemVis/item_{i}")
        ops = (root.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble), root.AddOrientOp(UsdGeom.XformOp.PrecisionDouble))
        fit = UsdGeom.Xform.Define(stage, f"/World/ItemVis/item_{i}/fit")
        asset = stage.DefinePrim(f"/World/ItemVis/item_{i}/fit/model", "Xform")
        asset.GetReferences().AddReference(url)
        rng = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeUntransformedBound(asset)
        rng = rng.ComputeAlignedRange()
        if rng.IsEmpty():
            print(f"[sim] YCB model {model} did not load from {url}; {name} keeps its plain shape", flush=True)
            stage.RemovePrim(f"/World/ItemVis/item_{i}")
            return None
        ext, mid = np.array(rng.GetSize()), np.array(rng.GetMidpoint())
        perm = [0, 0, 0]  # perm[j]: the model axis that becomes item axis j (same size rank)
        for a, b in zip(np.argsort(dims), np.argsort(ext)):
            perm[int(a)] = int(b)
        sign = np.ones(3)
        if np.linalg.det(np.eye(3)[:, perm]) < 0:  # a mirror would flip the labels: turn one axis round instead
            sign[0] = -1.0
        m = np.zeros((4, 4))
        for j in range(3):
            sj = sign[j] * dims[j] / ext[perm[j]]
            m[perm[j], j] = sj
            m[3, j] = -mid[perm[j]] * sj
        m[3, 3] = 1.0
        fit.AddTransformOp().Set(Gf.Matrix4d(*m.flatten().tolist()))
        UsdGeom.Imageable(collider).MakeInvisible()
        return ops

    def sync_visuals(self):
        """Move each YCB model onto its collider (before the frame renders)."""
        live = [it for it in self.items.values() if it.get("vis")]
        for it in live:
            p, q = it["rigid"].get_world_poses()
            p, q = p.numpy()[0], q.numpy()[0]
            it["vis"][0].Set(Gf.Vec3d(*map(float, p)))
            it["vis"][1].Set(Gf.Quatd(float(q[0]), float(q[1]), float(q[2]), float(q[3])))

    def apply_scope(self, scope):
        """Lighting: intensity x0.5-x2 and colour temperature 3000-7500 K (item colours untouched: the instruction names
        them). Mass x0.5-x2; friction 0.3-0.9 static (dynamic 5/6 of it). Position / clutter go to `layout`."""
        v = scope["visual"]
        f = 2.0 ** ((v - NOMINAL) / NOMINAL)
        for light, base in ((self.dome, 1500.0), (self.sun, 2500.0)):
            light.GetIntensityAttr().Set(base * f)
            light.CreateEnableColorTemperatureAttr().Set(v != NOMINAL)
            light.CreateColorTemperatureAttr().Set(3000.0 + 45.0 * v)
        ph = scope["physical"]
        m = 2.0 ** ((ph - NOMINAL) / NOMINAL)
        mu = 0.3 + 0.6 * ph / 100.0
        for it in self.items.values():
            it["mass_attr"].Set(float(it["mass"] * m))
            it["friction"].GetStaticFrictionAttr().Set(mu)
            it["friction"].GetDynamicFrictionAttr().Set(mu * 5.0 / 6.0)
        if os.environ.get("SHELF_DEBUG"):  # confirm the USD changes reach PhysX (masses as the physics view sees them)
            simulation_app.update()
            it = next(iter(self.items.values()))
            print(f"[debug] scope {scope}: {it['path']} mass usd {it['mass_attr'].Get():.3f} physx "
                  f"{np.round(it['rigid'].get_masses().numpy(), 3).tolist()}", flush=True)

    def _cameras(self, stage):
        cams = {}
        eye, target, focal = np.array(FRONT_EYE), np.array(FRONT_AT), FRONT_FOCAL
        if args.front_cam:
            v = [float(x) for x in args.front_cam.split(",")]
            eye, target, focal = np.array(v[:3]), np.array(v[3:6]), (v[6] if len(v) > 6 else focal)
        cams["front"] = self._camera("/World/front_camera", eye, look_at_quat(eye, target), focal)
        # wrist camera on the hand, looking along the suction rod (hand +z); USD cameras look along -Z. The baselines
        # also read its depth (their only sense of where the items are); the policy's observation stays RGB only.
        self.wrist_path = f"{self.hand_path}/wrist_camera"
        cams["wrist"] = self._camera(self.wrist_path, np.array([-0.065 if GRIPPER else 0.065, 0.0, 0.06]),
                                     np.array([0.0, 1.0, 0.0, 0.0]), WRIST_FOCAL, depth=BASELINE or args.record_depth)
        return cams

    def _camera(self, path, pos, q, focal, depth=False):
        cam = RtxCamera(path, translations=np.array([pos], float), orientations=np.array([q]))
        c = UsdGeom.Camera(self.stage.GetPrimAtPath(path))
        c.GetFocalLengthAttr().Set(float(focal))
        c.GetHorizontalApertureAttr().Set(APERTURE)
        c.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 50.0))
        return CameraSensor(cam, resolution=(H, W),
                            annotators=["rgb", "distance_to_image_plane"] if depth else ["rgb"])

    def wrist_rgbd(self):
        """Baselines: the wrist camera's RGB, depth (m along the optical axis, inf = nothing) and world pose."""
        d, _ = self.cams["wrist"].get_data("rgb")
        rgb = np.zeros((H, W, 3), np.uint8) if d is None else np.ascontiguousarray(d.numpy()[..., :3].astype(np.uint8))
        z, _ = self.cams["wrist"].get_data("distance_to_image_plane")
        depth = np.full((H, W), np.inf) if z is None else np.squeeze(z.numpy()).astype(np.float64)
        p, q = (v.numpy()[0].astype(np.float64) for v in XformPrim(self.wrist_path).get_world_poses())
        return rgb, depth, p, sp.quat_to_rot(q)

    # -------------------------------------------------------------------- robot
    def base(self):
        T = np.eye(4)
        T[2, 3] = BASE_Z
        return T

    def arm_q(self):
        return self.art.get_dof_positions().numpy()[0][self.arm].astype(np.float64)

    def set_arm(self, q, fingers=0.0):
        full = self.art.get_dof_positions().numpy()[0].copy()
        full[self.arm] = q
        full[self.fingers] = fingers
        self.art.set_dof_positions(full)
        self.art.set_dof_velocities(np.zeros_like(full))
        self.art.set_dof_position_targets(full)

    dart_off = 0.0  # DART: offset on the executed arm target; last_target (the recorded action) stays clean
    dart_gen = None  # the episode's Dart (record --dart-noise), else None

    def target(self, q):
        self.last_target = np.asarray(q, np.float64)
        full = self.art.get_dof_positions().numpy()[0].copy()
        full[self.arm] = self.last_target + self.dart_off
        full[self.fingers] = self.tool_cmd / 2 if GRIPPER else 0.0
        self.art.set_dof_position_targets(full)

    def tip_world(self):
        p, q = (v.numpy()[0].astype(np.float64) for v in self.hand.get_world_poses())
        w, x, y, z = q
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        return p + R[:, 2] * HAND_TO_TIP, R[:, 2]

    def _check_fk(self):
        T, _, _ = self.chain.fk(self.arm_q(), self.base())
        tip, z = self.tip_world()
        err = np.linalg.norm(T[:3, 3] - tip)
        print(f"[sim] FK check at home: URDF tip {np.round(T[:3, 3], 3).tolist()} sim tip {np.round(tip, 3).tolist()} "
              f"error {1000 * err:.1f} mm; approach {np.round(z, 2).tolist()}")
        if err > 0.02:
            print("[sim] WARNING: URDF kinematics and the FR3 asset disagree by > 2 cm; the expert will miss")

    def solve(self, pos, approach, q0, seeds=12):
        """IK from q0 first; if that fails, from HOME and random seeds (one seed gets stuck in local minima); the
        solution closest to q0 wins."""
        pos, approach = np.asarray(pos, float), np.asarray(approach, float)
        q, ok = ik(self.chain, self.base(), pos, approach, q0, iters=200)
        if ok:
            return q, True
        rng = np.random.default_rng(0)
        best = None
        for s in [HOME] + [rng.uniform(self.chain.lower, self.chain.upper) for _ in range(seeds)]:
            q, ok = ik(self.chain, self.base(), pos, approach, s, iters=200)
            if ok and (best is None or np.abs(q - q0).sum() < np.abs(best - q0).sum()):
                best = q
        return (best, True) if best is not None else (q0, False)

    def run(self, q_goal, seconds):
        """Joint-space move to q_goal over `seconds` (linear interpolation of targets), stepping physics."""
        q0 = self.arm_q()
        n = max(1, int(seconds * PHYSICS_HZ))
        for k in range(1, n + 1):
            self.target(q0 + (q_goal - q0) * k / n)
            self.step()

    def line(self, p0, p1, approach, speed=0.12, approach_end=None):
        """Straight tool-tip line p0 -> p1 at `speed` m/s, the tool turning from `approach` to `approach_end` on the way.
        IK is warm-started from the previous step only (no reseeding), so the arm cannot flip into another
        configuration mid-path; False if a step fails or would jump."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        a0 = np.asarray(approach, float)
        a1 = a0 if approach_end is None else np.asarray(approach_end, float)
        turn = np.degrees(np.arccos(np.clip(a0 @ a1, -1, 1)))
        n = max(2, int(max(np.linalg.norm(p1 - p0) / speed, turn / 45.0) * PHYSICS_HZ))
        q = self.arm_q()
        for k in range(1, n + 1):
            a = a0 + (a1 - a0) * k / n
            qn, ok = ik(self.chain, self.base(), p0 + (p1 - p0) * k / n, a / np.linalg.norm(a), q, iters=200)
            if not ok or np.abs(qn - q).max() > 0.2:
                return False
            q = qn
            self.target(q)
            self.step()
        return True

    def gap(self):
        return float(self.art.get_dof_positions().numpy()[0][self.fingers].sum())

    def state(self):
        last = self.gap() if GRIPPER else float(self.suction is not None)
        return np.r_[self.arm_q(), last].astype(np.float32)

    def _physics_only(self):
        """One physics step without rendering (--render on-demand); poses are written back for telemetry and IK."""
        from omni.physx import get_physx_interface

        px = get_physx_interface()
        px.update_simulation(1.0 / PHYSICS_HZ, self.t / PHYSICS_HZ)
        px.update_transformations(False, True)

    def step(self, render=False):
        if self.rec is not None and self.t % REC_EVERY == 0:  # observation, then the action commanded for it
            imgs = [im[::2, ::2] for im in self.grab()]  # 320 x 240
            self.rec["state"].append(self.state())
            self.rec["action"].append(np.r_[self.last_target, self.tool_cmd].astype(np.float32))
            self.rec["front"].append(imgs[0])
            self.rec["wrist"].append(imgs[1])
            if args.record_depth:
                z, _ = self.cams["wrist"].get_data("distance_to_image_plane")
                depth = np.zeros(imgs[1].shape[:2], dtype=np.uint16)
                if z is not None:
                    metres = z.numpy().reshape(H, W)[::2, ::2]
                    valid = np.isfinite(metres) & (metres > 0)
                    depth[valid] = np.rint(metres[valid] * 1000).astype(np.uint16)
                self.rec.setdefault("depth_mm", []).append(depth)
        if self.tel is not None and self.t % REC_EVERY == 0:
            self._sample()
        video_every = int(PHYSICS_HZ) // lvid.VIDEO_FPS
        if self.video is not None:
            if self.t % video_every == 0:  # the frame rendered on the step before (on-demand: forced below)
                self.video.add(self.grab(), self.phase, self.t / PHYSICS_HZ, self.gap() if GRIPPER else None)
            elif self.t % video_every == video_every - 1:
                render = True
        if ON_DEMAND and not (render or self.rec is not None or self.frames is not None):
            self._physics_only()
        else:
            self.sync_visuals()
            simulation_app.update()
        self._read_contacts()
        self.t += 1
        if self.frames is not None and self.t % 15 == 0:
            from PIL import Image
            Image.fromarray(np.concatenate(self.grab(), 1)).save(self.frames / f"f{self.t:05d}.jpg")

    def grab(self):
        out = []
        for n in ("front", "wrist"):
            d, _ = self.cams[n].get_data("rgb")
            img = np.zeros((H, W, 3), np.uint8) if d is None else d.numpy()[..., :3]
            out.append(np.ascontiguousarray(img.astype(np.uint8)))
        return out

    # -------------------------------------------------------------------- suction
    def suction_on(self, candidates):
        """Attach to whichever of `candidates` the cup tip is on (front face, large enough, facing the cup): the wrong
        item can be picked too. Returns (attached item or None, why not for the nearest)."""
        tip = self.tip_world()[0]
        name = min(candidates, key=lambda n: np.linalg.norm(self.pos(n) - tip))
        ok, why = self._seal(name)
        return (name if ok else None), why

    def _seal(self, name):
        it = self.items[name]
        tip, z = self.tip_world()
        p = self.pos(name)
        front_x = p[0] - it["dims"][0] / 2
        face_w, face_h = it["dims"][1], it["dims"][2]
        on_face = abs(tip[0] - front_x) < 0.012 and abs(tip[1] - p[1]) < face_w / 2 - CUP_R * 0.5 \
            and abs(tip[2] - p[2]) < face_h / 2 - CUP_R * 0.5
        big = face_w >= 2 * CUP_R and face_h >= 2 * CUP_R
        facing = z[0] > 0.95  # approach within ~18 degrees of the face normal
        if it["shape"] == "cyl":  # curved front: seal only near the axis
            big = big and abs(tip[1] - p[1]) < 0.25 * face_w
        if not (on_face and big and facing):
            return False, {"on_face": bool(on_face), "face_big_enough": bool(big), "facing": bool(facing)}
        from omni.physx.scripts import utils as physx_utils

        joint = physx_utils.createJoint(stage=self.stage, joint_type="Fixed",
                                        from_prim=self.stage.GetPrimAtPath(self.hand_path),
                                        to_prim=self.stage.GetPrimAtPath(it["path"]))
        self.suction = str(joint.GetPath())
        return True, {}

    def suction_off(self):
        if self.suction:
            self.stage.RemovePrim(self.suction)
            self.suction = None

    # -------------------------------------------------------------------- gripper
    def held_item(self, candidates):
        """The item between the pads: the fingers are held apart by something (gap > 5 mm and wider than commanded)
        and that item is the nearest to the TCP. None otherwise."""
        g = self.gap()
        if g < 0.005 or g < self.tool_cmd + 0.003:
            return None
        tip, z = self.tip_world()
        p, q = (v.numpy()[0].astype(np.float64) for v in self.hand.get_world_poses())
        w, x, y, zq = q
        y_axis = np.array([2 * (x * y - w * zq), 1 - 2 * (x * x + zq * zq), 2 * (y * zq + w * x)])
        for n in candidates:  # between the pads: across the finger axis no wider than the gap, pads over the item
            rel = self.pos(n) - tip
            d = self.items[n]["dims"]
            across = abs(rel @ y_axis)
            along = rel @ z  # item centre ahead of the TCP by up to its half depth (+ slack)
            side = np.linalg.norm(rel - (rel @ y_axis) * y_axis - along * z)
            if across < g / 2 + 0.01 and -0.02 < along < d[0] / 2 + 0.03 and side < max(d) / 2 + 0.02:
                return n
        return None

    def release_tool(self):
        if GRIPPER:
            self.tool_cmd = GRIP_MAX
            if self.last_target is not None:
                self.target(self.last_target)
        else:
            self.suction_off()

    # -------------------------------------------------------------------- items
    def pos(self, name):
        return self.items[name]["rigid"].get_world_poses()[0].numpy()[0].astype(np.float64)

    def park(self, name, k):
        self.items[name]["rigid"].set_world_poses(positions=np.array([[-2.5 + 0.3 * k, 2.5, 0.15]]),
                                                  orientations=np.array([[1.0, 0, 0, 0]]))
        self.items[name]["rigid"].set_velocities(np.zeros((1, 3)), np.zeros((1, 3)))

    def layout(self, rng, spatial=NOMINAL, jitter=None, behind=None):
        """One bin, 2-4 items in lanes across its width, a second item behind in some lanes; the target is a front
        item. Returns (row, col, {name: placed position}, target name)."""
        self.suction_off()
        for k, name in enumerate(self.items):
            self.park(name, k)
        served = [(rr, cc) for rr in range(ROWS) for cc in range(COLS) if (rr, cc) not in UNSERVED]
        r, c = served[int(rng.integers(len(served)))]
        o = bin_origin(r, c)
        names = list(rng.permutation(list(self.items)))
        # gripper: 2 items side by side at most, near the lane centres (3 lanes pushed items to the walls, where the
        # 20 cm hand has no room: 20 of 60 seeds refused)
        n_lanes = 2 if GRIPPER else int(rng.integers(2, 4))
        inner = BIN_W - BOARD
        lane_w = inner / n_lanes
        placed, front = {}, []
        for lane in range(n_lanes):
            y_c = o[1] - lane_w * (lane + 0.5)
            depth = 0.0
            # spatial 0-100: chance of an item behind 0.1-0.7 (0.4 at 50), lateral jitter 2-18 mm (10 mm at 50)
            for row in range(1 + int(rng.random() < 0.1 + 0.6 * (spatial if behind is None else behind) / 100.0)):
                if not names:
                    break
                name = names.pop()
                d = self.items[name]["dims"]
                if d[1] > lane_w - 0.01 or d[2] > BIN_H - BOARD - 0.02:
                    continue
                # gripper: front items nearly at the lip, so the hand stays outside the bin while the pads reach in
                x = o[0] + (0.012 if GRIPPER else 0.02) + depth + rng.uniform(0.0, 0.006 if GRIPPER else 0.03) + d[0] / 2
                if x + d[0] / 2 > o[0] + BIN_D - 0.01:
                    continue
                slack = max(0.0, (lane_w - d[1]) / 2 - 0.005)
                jit = spatial if jitter is None else jitter
                y = y_c + rng.uniform(-1, 1) * (min(slack, 0.002 + 0.016 * jit / 100.0) if GRIPPER else slack)
                z = o[2] + d[2] / 2 + 0.002
                self.items[name]["rigid"].set_world_poses(positions=np.array([[x, y, z]]),
                                                          orientations=np.array([[1.0, 0, 0, 0]]))
                self.items[name]["rigid"].set_velocities(np.zeros((1, 3)), np.zeros((1, 3)))
                placed[name] = np.array([x, y, z])
                if row == 0:
                    front.append(name)
                depth += d[0] + 0.01
        target = front[int(rng.integers(len(front)))] if front else None
        self.last_front = list(front)
        return r, c, placed, target

    def pose(self, name):
        p, q = self.items[name]["rigid"].get_world_poses()
        return p.numpy()[0].astype(np.float64), q.numpy()[0].astype(np.float64)

    def place_scenario(self, sc):
        """Put the items of a manifest scene back exactly (settled poses), the rest parked. Returns (row, col, placed)."""
        self.suction_off()
        for k, name in enumerate(self.items):
            self.park(name, k)
        for name, pq in sc["items"].items():
            self.items[name]["rigid"].set_world_poses(positions=np.array([pq["pos"]]), orientations=np.array([pq["quat"]]))
            self.items[name]["rigid"].set_velocities(np.zeros((1, 3)), np.zeros((1, 3)))
        r, c = sc["bin"][0] - 1, sc["bin"][1] - 1
        return r, c, list(sc["items"])

    def plan(self, start, segments, seeds=60, seed_q=None):
        """Plan a whole tool-tip path before moving: `start` = (pos, approach); `segments` = [(pos, approach, speed,
        tag)] straight lines with the tool turning linearly. Tries IK seeds for the start and keeps the first whose
        warm-started path stays continuous (per physics step: joint change <= 0.06 rad) and inside the joint limits.
        Returns [(q, tag)] per physics step, or None."""
        samples = []
        p_prev, a_prev = np.asarray(start[0], float), np.asarray(start[1], float)
        for pos, app, speed, tag in segments:
            pos, app = np.asarray(pos, float), np.asarray(app, float)
            turn = np.degrees(np.arccos(np.clip(a_prev @ app, -1, 1)))
            n = max(2, int(max(np.linalg.norm(pos - p_prev) / speed, turn / 45.0) * PHYSICS_HZ))
            for k in range(1, n + 1):
                a = a_prev + (app - a_prev) * k / n
                samples.append((p_prev + (pos - p_prev) * k / n, a / np.linalg.norm(a), tag))
            p_prev, a_prev = pos, app
        rng = np.random.default_rng(1)
        base = self.base()
        tries = [seed_q] if seed_q is not None else [HOME] + [rng.uniform(self.chain.lower, self.chain.upper)
                                                              for _ in range(seeds)]
        for s in tries:
            q, ok = ik(self.chain, base, start[0], start[1], s, iters=400)
            if not ok:
                continue
            out, good = [(q, "start")], True
            for pos, a, tag in samples:
                qn, ok = ik(self.chain, base, pos, a, q, iters=120)
                if not ok or np.abs(qn - q).max() > 0.08 or (GRIPPER and self._arm_in_shelf(qn, base)):
                    good = False
                    break
                q = qn
                out.append((q, tag))
            if good:
                return out
        return None

    def _arm_in_shelf(self, q, base):
        """Gripper: elbow and wrist joints (FK points 1-5, up to joint 6) within 6 cm of the shelf face. Only the hand
        may go in: an elbow held out sideways at shelf height pushed the other lane's item (100-seed check: 12 drags)."""
        pts = self.chain.fk(q, base)[2]
        return any(pt[0] > FACE_X - 0.06 for pt in pts[1:6])

    def stream(self, qs, dart=None):
        """Follow per-physics-step targets. `dart` (a Dart): noise on the executed targets, fading to 0 at the end."""
        qs = list(qs)
        for k, q in enumerate(qs):
            if dart is not None:
                self.dart_off = dart.next((len(qs) - 1 - k) / dart.taper_steps)
            self.target(q)
            self.step()
        self.dart_off = 0.0

    def settle(self, seconds=0.5, render_last=False):
        n = int(seconds * PHYSICS_HZ)
        for k in range(n):
            self.step(render=render_last and k == n - 1)

    def in_tote(self, name):
        (cx, cy, cz), (sx, sy, sz), _ = TOTE["center"], TOTE["size"], TOTE["wall"]
        p = self.pos(name)
        return abs(p[0] - cx) < sx / 2 and abs(p[1] - cy) < sy / 2 and cz - 0.02 < p[2] < cz + sz + 0.1

    def in_bin(self, name, r, c):
        o, p = bin_origin(r, c), self.pos(name)
        return o[0] - 0.01 < p[0] < o[0] + BIN_D and o[1] - BIN_W < p[1] < o[1] + 0.01 and o[2] - 0.02 < p[2] < o[2] + BIN_H


# ------------------------------------------------------------------------------------------------ BT + skill
APPROACH = np.array([1.0, 0.0, 0.0])
DOWN = np.array([0.0, 0.0, -1.0])  # release pointing down into the tote (Vulcan drops onto a conveyor below)
JOINT_NAMES = [f"fr3_joint{i}" for i in range(1, 8)] + ["gripper_width" if GRIPPER else "suction"]


def bin_front(r, c):
    """Where the BT parks the tool before the skill: 10 cm in front of the bin, centred, just above the lip (gripper:
    at the grip height)."""
    o = bin_origin(r, c)
    return np.array([FACE_X - 0.10, o[1] - (BIN_W - BOARD) / 2, o[2] + (GRIP_Z + 0.01 if GRIPPER else LIP + 0.05)])


_PARK = {}


def park_path(sim, r, c):
    """Gripper BT: the standard Cartesian approach to the bin front (straight in from 25 cm in front of the shelf). A
    joint-space move straight to the bin front snagged the hand on the board above low bins. The expert re-plans it on
    another arm configuration where the pick cannot continue from it (grip_plan); the policy run parks the same way
    (bt_park). [q per physics step] or None."""
    if (r, c) not in _PARK:
        end = bin_front(r, c)
        far = end - np.array([0.15, 0.0, 0.0])
        path = sim.plan((far, APPROACH), [(end, APPROACH, 0.15, "park")])
        _PARK[(r, c)] = [q for q, _ in path] if path else None
    return _PARK[(r, c)]


def bt_park(sim, r, c, target=None, placed=()):
    """Policy run: park where the expert parks for this target (grip_plan). At some bins (2,2 / 3,1 / 3,2) the pick
    cannot continue from the standard park, the expert re-plans on another arm configuration and every demo starts
    there; a policy started from the standard park would see a pose it was never trained on. Standard park when there
    is no target or the expert refuses it."""
    plan = grip_plan(sim, r, c, target, placed)[1] if target is not None else None
    path = plan["park"] if plan is not None else park_path(sim, r, c)
    if path is None:
        return False
    print(f"[sim] start park: {'expert plan' if plan is not None else 'standard'}", flush=True)
    sim.run(path[0], 2.0)  # away from the shelf: an arm configuration change happens here, not at the bin front
    sim.stream(path[1:])
    return True


def transfer_segments(tip):
    """BT carry from an item held outside the shelf to above the tote: rise in front of the shelf, slide toward the
    tote side, then turn the tool down over the tote."""
    (cx, cy, cz) = TOTE["center"]
    up = np.array([FACE_X - 0.12, tip[1], max(tip[2], 0.75)])
    slide = np.array([FACE_X - 0.12, 0.6 * cy, max(tip[2], 0.75)])
    above = np.array([cx, cy, cz + 0.30])
    return [(up, APPROACH, 0.15, "carry"), (slide, APPROACH, 0.20, "carry"), (above, DOWN, 0.25, "carry")], above


def release(sim, above):
    sim.phase = "BT: release, home"
    sim.settle(0.3)
    if np.linalg.norm(sim.tip_world()[0] - above) > 0.05:
        sim.release_tool()
        return "handoff", {"reason": "blocked in transfer", "tip": np.round(sim.tip_world()[0], 3).tolist()}
    sim.release_tool()
    sim.settle(0.8)
    go_home(sim)
    return "placed", {}


def go_home(sim):
    """Home in two moves: the home posture turned toward the tote, then joint 1 back. A single joint-space move from
    over the tote swept the arm through the right-hand bins (100-seed check: all 12 'dragged' neighbours moved only in
    this move). In the home posture the hand is 0.40 m out, short of the shelf face."""
    (cx, cy, _) = TOTE["center"]
    toward_tote = HOME.copy()
    toward_tote[0] = np.arctan2(cy, cx)
    sim.run(toward_tote, 1.0)
    sim.run(HOME, 1.0)


class Dart:
    """DART noise (Laskey et al. 2017) for the recorded expert: an Ornstein-Uhlenbeck offset on the 7 executed arm
    targets, per physics step, stationary std `sigma` rad. The recorded action stays the expert's planned target, so a
    demo shows the arm a little off the path with the action that leads back to it, which a policy trained only on
    clean demos never sees (07/12: the policy knocked tall items over and never recovered). Own RNG per episode
    (seed, 31): layouts and scopes match a clean run of the same seeds."""

    def __init__(self, rng, sigma, tau_s, taper_s):
        self.rng, self.sigma = rng, sigma
        self.a = float(np.exp(-1.0 / max(tau_s * PHYSICS_HZ, 1e-6)))
        self.taper_steps = max(1.0, taper_s * PHYSICS_HZ)
        self.x = np.zeros(7)
        self.peak = 0.0  # largest |offset| applied (rad), logged per episode

    def next(self, fade):
        """Offset for one physics step; `fade` >= 1 is full noise, it scales the offset down to 0 at the path's end."""
        self.x = self.a * self.x + np.sqrt(1.0 - self.a ** 2) * self.rng.normal(0.0, self.sigma, 7)
        off = min(1.0, max(0.0, fade)) * self.x
        self.peak = max(self.peak, float(np.abs(off).max()))
        return off


def expert(sim, r, c, target, record=False):
    """Scripted skill (the baseline), on one continuous IK branch: BT parks the tool in front of the bin -> skill:
    to the target, straight in to its front face, suction, lift over the lip, out of the bin -> BT carries it to the
    tote and releases. With `record`, the skill part (30 Hz) is returned as an episode. Returns (stage, detail, rec)."""
    it = sim.items[target]
    p = sim.pos(target)
    grip_z = min(p[2], bin_origin(r, c)[2] + LIP + 0.03)  # low on the face: lifts the item over the lip cleanly
    face = np.array([p[0] - it["dims"][0] / 2 + 0.004, p[1], grip_z])
    pre = np.array([FACE_X - 0.06, p[1], grip_z + 0.01])
    lift = face + np.array([0, 0, LIP + 0.015])
    out = np.array([FACE_X - 0.10, lift[1], lift[2]])
    carry, above = transfer_segments(out)
    # one continuous IK branch for the whole pick (a branch that reaches one pose but not the straight lines after it
    # made the arm jump configuration mid-path and swing the item into the shelf)
    path = sim.plan((bin_front(r, c), APPROACH), [(pre, APPROACH, 0.12, "reach"), (face, APPROACH, 0.10, "reach"),
                                                  (lift, APPROACH, 0.05, "extract"), (out, APPROACH, 0.10, "extract")]
                    + carry)
    if path is None:
        return "refused", {"reason": "no continuous path for this item"}, None
    sim.run(path[0][0], 2.0)  # BT: park in front of the bin
    sim.settle(0.2)
    if record:
        sim.rec = {"state": [], "action": [], "front": [], "wrist": []}
    sim.tool_cmd = 0.0
    sim.stream([q for q, tag in path if tag == "reach"])
    sim.tool_cmd = 1.0
    attached, why = sim.suction_on([target])
    sim.settle(0.2)
    if attached is None:
        sim.rec, sim.tool_cmd = None, 0.0
        sim.run(path[0][0], 1.0)
        return "handoff", {"reason": "suction did not seal", **why}, None
    sim.stream([q for q, tag in path if tag == "extract"])
    sim.settle(0.1)
    rec, sim.rec = sim.rec, None
    sim.stream([q for q, tag in path if tag == "carry"])
    stage, detail = release(sim, above)
    sim.tool_cmd = 0.0
    return stage, detail, rec


def grip_plan(sim, r, c, target, placed, world=None):
    """The expert's plan for one gripper pick (no motion): the park it goes to and the whole tool-tip path from there
    (reach, extract, carry). The park is the standard one or, when the pick and carry cannot continue from it, the
    branch the whole path is re-planned on. Returns (refusal detail, None) or (None, plan). Shared by the expert and
    the policy run, so a policy starts from the arm configuration the recorded demos started from."""
    if world is None:
        world = {n: (sim.pos(n), sim.items[n]["dims"], sim.items[n]["shape"]) for n in placed}
    p, d, shape = world[target]
    if d[1] > GRIP_MAX - 0.01:
        return {"reason": "too wide for the gripper", "width_m": round(float(d[1]), 3)}, None
    open_w = min(GRIP_MAX, d[1] + 0.02)
    need = open_w / 2 + FINGER_T  # from the item's axis to each finger's outer side
    front = p[0] - d[0] / 2
    o = bin_origin(r, c)
    if p[1] + need > o[1] or p[1] - need < o[1] - (BIN_W - BOARD):
        return {"reason": "no room for the fingers", "blocked_by": "bin wall"}, None
    for n, (q, dn, _) in world.items():
        if n == target:
            continue
        if q[0] - dn[0] / 2 > front + PAD + 0.01:  # behind the pads
            continue
        if abs(q[1] - p[1]) - dn[1] / 2 < need:
            return {"reason": "no room for the fingers", "blocked_by": n}, None
    grip_z = o[2] + GRIP_Z
    if p[2] + d[2] / 2 < grip_z + 0.005:
        return {"reason": "too short for the pads above the lip", "height_m": round(float(d[2]), 3)}, None
    # pads over a box's front; a can's pads must pass its axis (60-seed check: pad tips at the axis squeezed every can
    # backwards out of the fingers). The hand body (20 cm wide, front 2.5 cm behind the TCP) must stop before the side
    # walls and the neighbours' fronts it would cross.
    cyl = shape == "cyl"
    tcp_x, blocked = (p[0] + 0.005 if cyl else front + PAD), None
    span = (p[1] - HAND_HALF_W, p[1] + HAND_HALF_W)
    if span[1] > o[1] or span[0] < o[1] - (BIN_W - BOARD):
        if FACE_X - 0.002 + HAND_FRONT < tcp_x:
            tcp_x, blocked = FACE_X - 0.002 + HAND_FRONT, "bin wall"
    for n, (q, dn, _) in world.items():
        if n == target:
            continue
        if q[1] + dn[1] / 2 > span[0] and q[1] - dn[1] / 2 < span[1] and q[2] + dn[2] / 2 > grip_z - HAND_HALF_H:
            lim = q[0] - dn[0] / 2 - 0.004 + HAND_FRONT
            if lim < tcp_x:
                tcp_x, blocked = lim, n
    if tcp_x + PAD_TIP - front < (d[0] / 2 + 0.015 if cyl else 0.02):
        return {"reason": "hand would hit the neighbours or the bin", "blocked_by": blocked}, None
    grasp = np.array([tcp_x, p[1], grip_z])
    pre = np.array([FACE_X - 0.06, p[1], grip_z + 0.01])
    lift = grasp + np.array([0, 0, LIP + 0.015])
    out = np.array([FACE_X - 0.10, lift[1], lift[2]])
    carry, above = transfer_segments(out)
    segs = [(pre, APPROACH, 0.12, "reach"), (grasp, APPROACH, 0.10, "reach"), (lift, APPROACH, 0.05, "extract"),
            (out, APPROACH, 0.10, "extract")] + carry
    park = park_path(sim, r, c)
    path = sim.plan((bin_front(r, c), APPROACH), segs, seed_q=park[-1]) if park else None
    if path is None:
        # not from the standard parked pose: plan the approach and the pick as one branch, so the arm changes
        # configuration away from the shelf (a joint-space swing at the bin front knocked the neighbours: 7/7 drags)
        far = bin_front(r, c) - np.array([0.15, 0.0, 0.0])
        full = sim.plan((far, APPROACH), [(bin_front(r, c), APPROACH, 0.15, "park")] + segs)
        if full is None:
            return {"reason": "no continuous path for this item"}, None
        k = max(i for i, (_, tag) in enumerate(full) if tag in ("start", "park"))
        park, path = [q for q, _ in full[: k + 1]], full[k:]
    return None, {"open_w": open_w, "grasp": grasp, "shape": shape, "park": park, "path": path, "above": above}


def expert_grip(sim, r, c, target, placed, record=False, world=None, sense=False):
    """Scripted gripper skill (the baseline), same structure as `expert`: BT parks the closed hand in front of the bin
    -> skill: open to the item's width + 2 cm, in to the pads over its front, close, lift over the lip, out of the
    bin -> BT carries it to the tote and opens. Refuses an item too wide for the fingers or without room for them.

    `world` (name -> (centre, dims, shape)) is what the skill plans with: by default the sim's true poses (the expert);
    the BT baselines pass what their camera saw (target + obstacle boxes). `sense`: judge the grasp by the finger gap,
    as a real gripper would,
    instead of asking the sim which item is held (the sim's answer is still logged as `held`)."""
    refusal, plan = grip_plan(sim, r, c, target, placed, world)
    if refusal is not None:
        return "refused", refusal, None
    open_w, grasp, shape, park, path, above = (plan[k] for k in ("open_w", "grasp", "shape", "park", "path", "above"))
    phase = {}

    def shift(name):  # largest move of any other item so far (cm), per phase: which phase pushes the neighbours
        phase[name] = round(100 * max((float(np.linalg.norm(sim.pos(n)[:2] - placed[n][:2])) for n in placed
                                       if n != target), default=0.0), 1)

    sim.tool_cmd = 0.0
    sim.phase = "BT: to the bin"
    sim.run(park[0], 2.0)  # BT: to 25 cm in front of the bin (away from the shelf), then straight in, fingers closed
    shift("to_far")
    sim.stream(park[1:])
    sim.settle(0.2)
    shift("park")
    sim.phase = "BT: skill (baseline)" if BASELINE else "EXPERT: skill"
    if record:
        sim.rec = {"state": [], "action": [], "front": [], "wrist": []}
    sim.tool_cmd = open_w
    p_start = sim.pos(target)
    sim.stream([q for q, tag in path if tag == "reach"], dart=sim.dart_gen)
    p_reach, gap_open = sim.pos(target), sim.gap()
    shift("reach")
    sim.tool_cmd = 0.0
    sim.target(sim.last_target)
    sim.settle(0.5)  # squeeze
    held = sim.held_item(list(placed))
    shift("squeeze")
    diag = {"tcp_err_mm": np.round(1000 * (sim.tip_world()[0] - grasp), 1).tolist(),
            "item_rel_tcp_mm": np.round(1000 * (sim.pos(target) - sim.tip_world()[0]), 1).tolist(),
            "pushed_in_reach_mm": round(1000 * float(np.linalg.norm(p_reach - p_start)), 1),
            "moved_in_squeeze_mm": round(1000 * float(np.linalg.norm(sim.pos(target) - p_reach)), 1),
            "gap_open_mm": round(1000 * gap_open, 1), "open_cmd_mm": round(1000 * open_w, 1), "shape": shape}
    if (sim.gap() <= GRASP_MIN_GAP) if sense else (held != target):
        sim.rec = None
        sim.release_tool()
        sim.settle(0.3)
        sim.run(path[0][0], 1.0)
        sim.tool_cmd = 0.0
        return "handoff", {"reason": "grasp missed", "held": held, "gap_m": round(sim.gap(), 4), **diag}, None
    sim.stream([q for q, tag in path if tag == "extract"], dart=sim.dart_gen)
    sim.handover_t = round(sim.t / PHYSICS_HZ, 3)  # spec 009: expert handover = end of extract
    sim.settle(0.1)
    shift("extract")
    rec, sim.rec = sim.rec, None
    lost = (sim.gap() <= GRASP_MIN_GAP) if sense else (sim.held_item([target]) != target or sim.pos(target)[0] > FACE_X)
    if lost:  # slipped out on the way out of the bin
        sim.release_tool()
        sim.settle(0.3)
        sim.tool_cmd = 0.0
        sim.run(HOME, 1.5)
        return "handoff", {"reason": "lost the item on the way out", "gap_m": round(sim.gap(), 4),
                           "item_rel_tcp_mm": np.round(1000 * (sim.pos(target) - sim.tip_world()[0]), 1).tolist(),
                           **{k: v for k, v in diag.items() if k != "item_rel_tcp_mm"}}, None
    sim.phase = "BT: carry to the tote"
    sim.stream([q for q, tag in path if tag == "carry"])
    shift("carry")
    stage, detail = release(sim, above)
    shift("release")
    sim.tool_cmd = 0.0
    return stage, {**detail, "neighbour_shift_cm": phase}, rec


def policy_skill(sim, r, c, placed, sock, task, target=None, watch=None):
    """BT parks the tool in front of the bin, the policy does the skill (joint targets + suction command at 30 Hz),
    the BT takes over once an item is held outside the shelf. Whatever the cup holds is carried: a wrong item ends in
    the tote and is scored as such.

    Grasp telemetry for the failure classes (FC02 missed grasp, FC03 extraction failure), checked every control step:
    `closed_in_shelf` the tool was closed (gripper commanded under CLOSE_CMD, or suction on) with the tip at the shelf;
    `held_target_in_shelf` the target was held there at least once; `extracted_target` the target was the item held
    when the BT took over outside the shelf."""
    grasp = {"closed_in_shelf": False, "held_target_in_shelf": False, "extracted_target": False}
    sim.phase = "BT: to the bin"
    if GRIPPER:
        if not bt_park(sim, r, c, target, placed):  # the expert's park for this target, as in the demos
            return "refused", {"reason": "bin front unreachable"}
    else:
        q, ok = sim.solve(bin_front(r, c), APPROACH, HOME)
        if not ok:
            return "refused", {"reason": "bin front unreachable"}
        sim.run(q, 2.0)
    sim.settle(0.2, render_last=True)  # on-demand: the step before the first observation renders
    # did the BT's move to the bin front disturb the scene before the policy ran (kept on video, see shelf_local_video)
    sim.park_shift_cm = (round(100 * max((float(np.linalg.norm(sim.pos(n) - p)) for n, p in placed.items()), default=0.0), 2)
                         if isinstance(placed, dict) else None)
    sim.phase = "MODEL" + (f": {args.media_label}" if args.media_label else "")
    if args.agent_url:  # Jetson Check: one robot-agent command per skill (ended in run_skill)
        sock.begin(task)
    else:
        send_msg(sock, {"cmd": "reset", "seed": int(sim.t)})
        recv_msg(sock)
    sim.skill_t0 = round(sim.t / PHYSICS_HZ, 3)  # spec 009: the policy's own budget starts here
    deadline, infer_ms, held = sim.t + int(args.skill_seconds * PHYSICS_HZ), [], None
    sim.infer_ms = infer_ms
    executed, chunk_starts = [], []  # arm targets as executed, for the shake metrics (motion_jitter.py)
    smooth = "none" if args.agent_url else args.smooth  # Jetson Check: the robot-agent shapes its own targets
    prev_tail, ens = None, Ensemble(args.ensemble_k)  # --smooth blend: old chunk's unexecuted actions

    def motion() -> dict:
        return {**motion_jitter(executed, chunk_starts, PHYSICS_HZ / REC_EVERY),
                **({"smooth": smooth} if smooth != "none" else {})}

    while sim.t < deadline and simulation_app.is_running():
        imgs = [im[::2, ::2] for im in sim.grab()]
        if args.obs_log:  # parity check: the exact bytes the policy receives
            import hashlib

            with open(args.obs_log, "a", encoding="utf-8") as f:
                f.write(json.dumps({"t": sim.t, "sha256": [hashlib.sha256(im.tobytes()).hexdigest() for im in imgs]})
                        + "\n")
        t0 = time.perf_counter()
        if args.agent_url:  # the robot-agent's targets (motion-shaped, already exec_steps long); see infer_ms below
            chunk = np.asarray(sock.chunk(sim.state(), imgs, args.exec_steps), np.float64)
        else:
            send_msg(sock, {"cmd": "infer", "state": sim.state(), "images": imgs, "cam_names": ["front", "wrist"],
                            "task": task, "exec_steps": args.exec_steps})
            chunk = np.asarray(recv_msg(sock)["actions"], np.float64)
        # with --agent-url this is the round trip (inference + the robot-agent's paced publishing of the chunk); the
        # Jetson Check's inference latency comes from the robot-agent's own log (gate2_report.py)
        infer_ms.append(1000 * (time.perf_counter() - t0))
        if smooth == "ensemble":  # one action per inference: the weighted mean of every chunk covering this step
            todo = ens.step(len(executed), chunk)[None]
        elif smooth == "blend":
            todo, prev_tail = blend(chunk[: args.exec_steps], prev_tail, args.blend_steps), chunk[args.exec_steps:]
        else:
            todo = chunk[: args.exec_steps]
        for j, a in enumerate(todo):
            executed.append(np.array(a[:7], np.float64))
            chunk_starts.append(j == 0)
            if GRIPPER:
                sim.tool_cmd = float(np.clip(a[7], 0.0, GRIP_MAX))
                sim.target(a[:7])
            else:
                sim.target(a[:7])
                sim.tool_cmd = float(a[7])
                if a[7] > 0.5 and sim.suction is None:
                    held, _ = sim.suction_on(list(placed))
                elif a[7] <= 0.5 and sim.suction is not None:
                    sim.suction_off()
                    held = None
            for s in range(REC_EVERY):  # on-demand: render only the step before the next observation
                sim.step(render=j == len(todo) - 1 and s == REC_EVERY - 1)
            tip = sim.tip_world()[0]
            out_of_shelf = tip[0] < FACE_X - 0.06
            if GRIPPER:
                held = sim.held_item(list(placed))
            if watch is not None and watch():  # dagger: the expert takes over from here
                return "takeover", {"n_infer": len(infer_ms), **grasp}
            if not out_of_shelf:
                grasp["closed_in_shelf"] |= (sim.tool_cmd < CLOSE_CMD) if GRIPPER else sim.suction is not None
                grasp["held_target_in_shelf"] |= target is not None and held == target
            if (held if GRIPPER else sim.suction) is not None and out_of_shelf:  # held, out of the shelf: BT takes over
                grasp["extracted_target"] = target is not None and held == target
                sim.handover_t = round(sim.t / PHYSICS_HZ, 3)  # held and tip 6 cm out of the shelf
                if GRIPPER:
                    sim.tool_cmd = 0.0  # keep squeezing through the carry
                info = {"held": held, "infer_ms_mean": round(float(np.mean(infer_ms)), 1),
                        "infer_ms_p95": round(float(np.percentile(infer_ms, 95)), 1), "n_infer": len(infer_ms),
                        **grasp, **motion()}
                if args.end_at_handover:  # pre-screening: the controller's carry and release are not run
                    return "handover", info
                sim.phase = "BT: carry to the tote"
                carry, above = transfer_segments(tip)
                path = sim.plan((tip, APPROACH), carry, seed_q=sim.arm_q())
                if path is None:
                    sim.release_tool()
                    return "handoff", {"reason": "carry to the tote unreachable", **info}
                sim.stream([q for q, _ in path])
                stage, detail = release(sim, above)
                return stage, {**detail, **info}
            if sim.t >= deadline:
                break
    sim.release_tool()
    sim.tool_cmd = 0.0
    return "handoff", {"reason": "skill timed out", "infer_ms_mean": round(float(np.mean(infer_ms)), 1) if infer_ms
                       else None, "infer_ms_p95": round(float(np.percentile(infer_ms, 95)), 1) if infer_ms else None,
                       "n_infer": len(infer_ms), **grasp, **motion()}


def takeover_watch(sim, target, placed, front, t_random):
    """dagger: when the expert takes over from the policy. While the gripper is open: as soon as the tip is at the bin
    and nearer another front item's lane than the target's (07/12: every wrong pick went for the taller neighbour), or
    at `t_random` s into the skill, so the demos also start from the small drifts of a policy on the right item. A
    policy that closes first keeps the skill (no demo). Returns (watch for policy_skill, record of why)."""
    y_t = placed[target][1]
    ys = [placed[n][1] for n in front if n != target and n in placed]
    why = {}

    def watch():
        if sim.tool_cmd < CLOSE_CMD:
            return False
        tip = sim.tip_world()[0]
        t = sim.t / PHYSICS_HZ - sim.skill_t0
        if tip[0] > FACE_X - 0.03 and any(abs(tip[1] - y) < abs(tip[1] - y_t) for y in ys):
            why.update(trigger="wrong_lane", t_s=round(t, 2))
            return True
        if t >= t_random:
            why.update(trigger="random", t_s=round(t, 2))
            return True
        return False

    return watch, why


def takeover_path(sim, plan):
    """The expert's way from wherever the policy left the tool to its grasp, then the same extract and carry as
    grip_plan: straight back out first when the tip is in the bin in another lane (no sideways sweep through the
    items), else to the pre-grasp point (or straight to the grasp when already past it). [(q, tag)] or None."""
    grasp = plan["grasp"]
    tip = sim.tip_world()[0]
    pre = np.array([FACE_X - 0.06, grasp[1], grasp[2] + 0.01])
    segs = []
    if tip[0] > pre[0] and abs(tip[1] - grasp[1]) > 0.01:
        segs.append((np.array([pre[0], tip[1], pre[2]]), APPROACH, 0.10, "reach"))
        segs.append((pre, APPROACH, 0.12, "reach"))
    elif tip[0] < pre[0] - 0.005:
        segs.append((pre, APPROACH, 0.12, "reach"))
    lift = grasp + np.array([0, 0, LIP + 0.015])
    out = np.array([FACE_X - 0.10, lift[1], lift[2]])
    carry, _ = transfer_segments(out)
    segs += [(grasp, APPROACH, 0.10, "reach"), (lift, APPROACH, 0.05, "extract"), (out, APPROACH, 0.10, "extract")]
    return sim.plan((tip, APPROACH), segs + carry, seed_q=sim.arm_q())


def dagger_skill(sim, r, c, placed, sock, task, target, rng):
    """One DAgger episode (expert takeover, as HG-DAgger): BT park -> the policy runs the skill -> on the takeover rule
    the expert re-plans from that state and finishes (open to the item's width, in, squeeze, lift, out, carry). Only the
    expert's part is recorded, so an episode starts in a state the policy led to and every action is the expert's own,
    consecutive along one path (action chunks stay coherent; per-step relabelling of the policy's states would not).
    The policy finishing on its own (it closed first) records nothing. Returns (stage, detail, rec)."""
    refusal, plan = grip_plan(sim, r, c, target, placed)
    if refusal is not None:
        return "refused", refusal, None
    lo, hi = (float(v) for v in args.takeover_window.split(","))
    watch, why = takeover_watch(sim, target, placed, getattr(sim, "last_front", []), float(rng.uniform(lo, hi)))
    stage, detail = policy_skill(sim, r, c, placed, sock, task, target, watch=watch)
    if stage != "takeover":
        return stage, {**detail, "dagger": {"trigger": None}}, None
    tip = sim.tip_world()[0]
    info = {"dagger": {**why, "tip_mm_from_grasp": np.round(1000 * (tip - plan["grasp"]), 1).tolist()}, **detail}
    path = takeover_path(sim, plan)
    if path is None:
        sim.release_tool()
        return "handoff", {"reason": "expert cannot take over from here", **info}, None
    jump = float(np.abs(path[0][0] - sim.arm_q()).max())
    info["dagger"]["start_jump_rad"] = round(jump, 3)
    if jump > 0.1:  # the tool was turned away from the approach: the expert's first target would snap the arm
        sim.release_tool()
        return "handoff", {"reason": "expert cannot take over from here", **info}, None
    open_w, above = plan["open_w"], plan["above"]
    sim.rec = {"state": [], "action": [], "front": [], "wrist": []}
    sim.tool_cmd = open_w
    sim.stream([q for q, tag in path if tag == "reach"])
    sim.tool_cmd = 0.0
    sim.target(sim.last_target)
    sim.settle(0.5)  # squeeze
    if sim.held_item(list(placed)) != target:
        sim.rec = None
        sim.release_tool()
        return "handoff", {"reason": "grasp missed", "held": sim.held_item(list(placed)), **info}, None
    sim.stream([q for q, tag in path if tag == "extract"])
    sim.handover_t = round(sim.t / PHYSICS_HZ, 3)
    sim.settle(0.1)
    rec, sim.rec = sim.rec, None
    if sim.held_item([target]) != target or sim.pos(target)[0] > FACE_X:
        sim.release_tool()
        return "handoff", {"reason": "lost the item on the way out", **info}, None
    sim.stream([q for q, tag in path if tag == "carry"])
    stage, rel = release(sim, above)
    sim.tool_cmd = 0.0
    return stage, {**rel, **info}, rec


def grounding_capture(sim, r, c, placed, target, seed, out_dir):
    """--mode grounding: park where the expert parks for `target` (as a recorded demo starts), grab the frame a demo
    records first (front + wrist, 320 x 240) and write every item's name, centre relative to the bin and dims, with the
    front row marked. No skill runs: labels for teaching a policy which item an instruction names."""
    line = {"seed": seed, "bin": [r, c], "target": target}
    refusal, plan = "no front item", None
    for t in ([target] if target is not None else []) + [n for n in sim.last_front if n != target]:
        refusal, plan = grip_plan(sim, r, c, t, placed)  # the drawn target first; another front item if refused
        if refusal is None:
            line["target"] = target = t
            break
    if refusal is not None:
        line["skipped"] = str(refusal)
    else:
        park = plan["park"]
        sim.run(park[0], 2.0)
        sim.stream(park[1:])
        sim.settle(0.2, render_last=True)
        for _ in range(GROUNDING_RENDER_STEPS):  # on-demand: let the renderer converge (exposure, denoiser) as when every step renders
            sim.step(render=True)
        front, wrist = (im[::2, ::2] for im in sim.grab())
        o = bin_origin(r, c)
        names = list(placed)
        np.savez_compressed(out_dir / f"scene_{seed:06d}.npz", front=front, wrist=wrist,
                            state=np.asarray(sim.state(), np.float32), bin=np.array([r, c]), target=str(target),
                            names=np.array(names), front_row=np.array([n in sim.last_front for n in names]),
                            rel_pos=np.array([sim.pos(n) - o for n in names], np.float32),
                            dims=np.array([sim.items[n]["dims"] for n in names], np.float32),
                            tasks=np.array([task_text(n, r, c) for n in names]))
        line["front"] = list(sim.last_front)
    with open(out_dir / "scenes.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")
    print(f"[grounding] seed {seed} bin {[r, c]} front {line.get('front')} {line.get('skipped', 'saved')}", flush=True)


def save_episode(rec, path, task, meta):
    tmp = path.with_name("tmp_" + path.name)  # write + rename: a killed run never leaves a truncated episode_*.npz
    depth = {"depth_mm": np.asarray(rec["depth_mm"], np.uint16)} if "depth_mm" in rec else {}
    np.savez_compressed(tmp, state=np.asarray(rec["state"], np.float32), action=np.asarray(rec["action"], np.float32),
                        front=np.asarray(rec["front"], np.uint8), wrist=np.asarray(rec["wrist"], np.uint8),
                        task=task, fps=PHYSICS_HZ / REC_EVERY, names=np.array(JOINT_NAMES), meta=json.dumps(meta),
                        **depth)
    os.replace(tmp, path)  # tmp already ends in .npz, so numpy does not add another


def tilt_deg(q0, q1):
    """Angle in degrees between an item's up axis (local +Z) before and after: a topple, whatever the spin about Z.
    Quaternions are wxyz, as Isaac returns them."""
    def up(q):
        w, x, y, z = q
        return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
    u0, u1 = up(q0), up(q1)
    cos = float(u0 @ u1) / max(float(np.linalg.norm(u0) * np.linalg.norm(u1)), 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def tote_box():
    (cx, cy, cz), (sx, sy, sz), _ = TOTE["center"], TOTE["size"], TOTE["wall"]
    return ((cx - sx / 2, cy - sy / 2, cz - 0.02), (cx + sx / 2, cy + sy / 2, cz + sz + 0.1))


def bin_box(r, c):
    o = bin_origin(r, c)
    return ((o[0] - 0.01, o[1] - BIN_W, o[2] - 0.02), (o[0] + BIN_D, o[1] + 0.01, o[2] + BIN_H))


def score(sim, r, c, placed, target, stage, t_cmd, t_place, detail=None, poses0=None, tel=None):
    """Old per-episode measures (first_attempt_success, dragged, wrong_item, ...) plus the failure classes of spec 008.
    `poses0`: every placed item's (pos, quat) after settling, before the skill; `tel`: the telemetry of the trial."""
    detail = detail or {}
    drift = None
    if stage == "placed" and target is not None:  # FC07: does the target come to rest?
        p0 = sim.pos(target)
        sim.settle(lfc.Thresholds().settle_s)
        drift = round(100 * float(np.linalg.norm(sim.pos(target) - p0)), 2)
    others = [n for n in placed if n != target]
    moved = {n: float(np.linalg.norm(sim.pos(n)[:2] - placed[n][:2])) for n in others}
    dragged = [n for n in others if moved[n] >= 0.03 or not sim.in_bin(n, r, c)]
    wrong = [n for n in others if sim.in_tote(n)]
    dropped = [n for n in placed if not sim.in_tote(n) and not sim.in_bin(n, r, c)]
    ok = stage == "placed" and sim.in_tote(target) and not dragged and not wrong
    elapsed = round((sim.t - t_cmd) / PHYSICS_HZ, 2)
    limit = args.skill_seconds if args.mode == "policy" else lfc.Thresholds().expert_limit_s
    res = {"first_attempt_success": bool(ok), "stage": stage, "target_in_tote": bool(sim.in_tote(target)),
           "dragged": dragged, "wrong_item": wrong, "dropped": dropped, "handoff": stage in ("refused", "handoff"),
           "time_to_place_s": round((t_place - t_cmd) / PHYSICS_HZ, 2) if t_place else None,
           "max_neighbor_shift_cm": round(100 * max(moved.values(), default=0.0), 1),
           "target_final_pos": np.round(sim.pos(target), 3).tolist() if target else None}
    if stage == "refused" or target is None or tel is None:
        return {**res, "success": False, "fc": {k: None for k in lfc.FC_KEYS}, "fc_detail": {}}
    poses1 = {n: tuple(np.round(v, 5).tolist() for v in sim.pose(n)) for n in placed}
    t = lfc.TrialTelemetry(
        target=target, stage=stage, t=tel["t"], grip_cmd=tel["grip_cmd"], grip_width=tel["grip_width"],
        held=tel["held"] if GRIPPER else None, tip_in_shelf=tel["tip_in_shelf"], target_pos=tel["target_pos"],
        poses0=poses0, poses1=poses1, shelf_front_x=FACE_X - 0.02, tote=tote_box(), bin_box=bin_box(r, c),
        contacts=list(tel["contacts"].values()) if sim.contacts_ok else None,
        timed_out=detail.get("reason") == "skill timed out" or elapsed > limit, elapsed_s=elapsed, limit_s=limit,
        settle_drift_cm=drift, tip_pos=tel.get("tip_pos"), tip_quat=tel.get("tip_quat"), skill_t0=sim.skill_t0,
        handover_t=sim.handover_t,
        skill_timed_out=(detail.get("reason") == "skill timed out") if args.mode == "policy" else None)
    out = lfc.classify(t, version=lfc.FC_VERSION_V2, expert_range=EXPERT_RANGE)
    telemetry = {k: tel[k] for k in ("t", "grip_cmd", "grip_width", "held", "tip_in_shelf", "target_pos", "tip_pos",
                                     "tip_quat")}
    return {**res, **out, "final_poses": {n: {"pos": list(p), "quat": list(q)} for n, (p, q) in poses1.items()},
            "telemetry": telemetry, "elapsed_s": elapsed}


CATALOG = {name: (shape, sp.catalog_dims(shape, size)) for name, shape, size, _, _ in ITEMS}


def baseline_skill(sim, r, c, placed, target):
    """PRD v1.3 baselines, both `Policy`-shaped like the VLA's run: BT parks the hand in front of the bin, the wrist
    RGB-D camera looks in, the target is found, and the expert's hand-written skill picks it with what the camera saw.

    classic_bt (no AI): segments the depth image and takes the segment whose width / height fit the target's catalog
    size. hybrid_bt: a VLM answers "can it be picked" and boxes it (vlm_client.py); "no" or "unsure" hands the pick to a
    person, "yes" picks the depth segment inside the box. Neither reads the sim's item poses: the ground truth is only
    logged (`perception.target_err_mm`) to show how far the camera's estimate was. A refusal by the skill's own
    geometry checks is a handoff here (the scene is feasible for the expert), so it counts against the baseline."""
    sim.skill_t0 = round(sim.t / PHYSICS_HZ, 3)
    sim.phase = "BT: look into the bin (baseline)"
    # Look from the start of the BT's approach, 25 cm in front of the bin: at the bin front (10 cm) the wrist camera,
    # rolled 90 degrees, sees only +-10 cm across the bin and cuts the two item lanes (+-11 cm) in half. From here it
    # sees +-19 cm; the skill then goes in along the BT's usual approach.
    park = park_path(sim, r, c)
    if park is None:
        return "handoff", {"reason": "bt: bin front unreachable"}, None
    sim.run(park[0], 2.0)
    sim.settle(0.3)
    rgb, depth, cam_p, cam_R = sim.wrist_rgbd()
    o = bin_origin(r, c)
    floor = float(o[2])
    inside = (o[0], o[0] + BIN_D, o[1] - (BIN_W - BOARD), o[1], floor, floor + BIN_H - BOARD)
    pts = sp.backproject(depth, sp.intrinsics(depth.shape[1], depth.shape[0], WRIST_FOCAL, APERTURE), cam_p, cam_R)
    segs = sp.segment(pts, sp.bin_mask(pts, inside, lip=LIP), floor)
    if os.environ.get("SHELF_BT_DEBUG"):  # offline check of the camera model: the view and the true item poses
        dbg = Path(os.environ["SHELF_BT_DEBUG"])
        dbg.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dbg / f"view_{sim.t:06d}_{target.replace(' ', '_')}.npz", rgb=rgb, depth=depth, cam_p=cam_p,
                            cam_R=cam_R, inside=np.array(inside), target=target,
                            names=np.array(list(placed)), pos=np.array([sim.pos(n) for n in placed]),
                            dims=np.array([sim.items[n]["dims"] for n in placed]))
    shape, dims = CATALOG[target]
    info = {"baseline": args.mode, "perception": {"segments": len(segs),
                                                  "finite_depth": int(np.isfinite(depth).sum())}}
    if args.mode == "hybrid_bt":
        import vlm_client

        ans = vlm_client.ask(rgb, target, rot90=-1)  # the wrist camera is rolled 90 degrees: upright for the VLM
        info["vlm"] = {k: v for k, v in ans.to_dict().items() if k != "raw"} | {"raw": (ans.raw or "")[:300]}
        if ans.decision != "yes":
            return "handoff", {"reason": f"vlm: {ans.decision}", **info}, None
        idx = sp.match_by_box(segs, ans.box_px)
        if idx is None:
            return "handoff", {"reason": "vlm box matches no depth segment", **info}, None
    else:
        idx, err = sp.match_by_size(segs, dims, floor)
        info["perception"]["size_err"] = None if err is None else round(float(err), 3)
        if idx is None:
            return "handoff", {"reason": "perception: target not found by size", **info}, None
    world = sp.world_model(segs, idx, target, shape, dims, floor)
    info["perception"]["target_err_mm"] = np.round(1000 * (world[target][0] - sim.pos(target)), 1).tolist()
    stage, detail, _ = expert_grip(sim, r, c, target, placed, world=world, sense=True)
    if stage == "refused":
        stage, detail = "handoff", {**detail, "reason": f"bt refused: {detail.get('reason')}"}
    return stage, {**detail, **info}, None


POSE_TRIES = 6  # draws per scene before the trial is given up ("pose stress not reached")


def _put(sim, name, pos, quat):
    sim.items[name]["rigid"].set_world_poses(positions=np.array([pos]), orientations=np.array([quat]))
    sim.items[name]["rigid"].set_velocities(np.zeros((1, 3)), np.zeros((1, 3)))


def _half_width(sim, name):
    return float(sim.items[name]["dims"][1]) / 2


def apply_pose_stress(sim, sc, r, c, target, names):
    """P01 / P02 (shelf_local_pose.py) on a placed scene: change the pose of the target (P01) or of other items (P02),
    settle, and keep the draw only when the settled pose is the one asked for, every item is still in the bin and at
    rest, and the items not posed did not move; otherwise put the scene back and draw again (POSE_TRIES). The label is
    the measured pose. Returns the trial's `pose_stress` record; ok False = not reached (the trial is not run)."""
    suite, split = args.pose_stress, args.split
    rng = lpose.stress_rng(suite, str(sc.get("id")))
    o = bin_origin(r, c)
    floor, inner, front_x = o[2], BIN_W - BOARD, o[0] + 0.005
    it = sim.items[target]
    shape, dims = it["shape"], it["dims"]
    start = {n: sim.pose(n) for n in names}
    tp = start[target][0]
    # the front item of the other lane (a real support, or the item that leans onto the target in P02)
    neighbours = [n for n in names if n != target and abs(start[n][0][1] - tp[1]) > 0.05
                  and abs(start[n][0][0] - tp[0]) < 0.06]
    kinds = lpose.kinds(suite, split, shape, dims, bool(neighbours))
    if not kinds:
        return {"suite": suite, "ok": False, "reason": f"{suite} has no level on {split}", "attempts": 0}
    info = {}
    for attempt in range(1, POSE_TRIES + 1):
        for n, (p, q) in start.items():
            _put(sim, n, p, q)
        kind = str(kinds[int(rng.integers(len(kinds)))])
        want_yaw = lpose.yaw_for(kind, shape, dims, rng)
        posed, support, lean_item = [target], None, target
        if kind == "lean":
            # a side wall only when no item stands between it and the target
            options = [("wall", s, y) for s, y in ((1.0, o[1]), (-1.0, o[1] - inner))
                       if not any(np.sign(start[n][0][1] - tp[1]) == s for n in neighbours)]
            options += [(n, float(np.sign(start[n][0][1] - tp[1])),
                         float(start[n][0][1] - np.sign(start[n][0][1] - tp[1]) * _half_width(sim, n)))
                        for n in neighbours]
            support, side, face = options[int(rng.integers(len(options)))]
            pos, q = lpose.lean_pose(shape, dims, tp, float(rng.uniform(12.0, 28.0)), want_yaw, side, face, floor,
                                     front_x)
            _put(sim, target, pos, q)
        elif kind in ("yaw", "yaw_wide"):
            _put(sim, target, tp, lpose.quat_axis_angle((0.0, 0.0, 1.0), want_yaw))
        elif kind in ("lying", "upside_down", "tumbled"):
            if kind == "lying":  # across the bin (about x) or along the approach (about y)
                axis = (1.0, 0.0, 0.0) if rng.random() < 0.5 else (0.0, 1.0, 0.0)
                q = lpose.quat_axis_angle(axis, 90.0 if rng.random() < 0.5 else -90.0)
            elif kind == "upside_down":
                q = lpose.quat_axis_angle((1.0, 0.0, 0.0), 180.0)
            else:
                q = lpose.random_quat(rng)
            q = lpose.quat_mul(lpose.quat_axis_angle((0.0, 0.0, 1.0), float(rng.uniform(-30.0, 30.0))), q)
            pts = lpose.body_points(shape, dims) @ lpose.quat_matrix(q).T
            lift = 0.03 if kind == "tumbled" else 0.001
            x = min(max(tp[0], front_x - pts[:, 0].min()), o[0] + BIN_D - 0.005 - pts[:, 0].max())
            _put(sim, target, np.array([x, tp[1], floor + lift - pts[:, 2].min()]), q)
        elif kind == "neighbour_lean":
            lean_item = support = neighbours[int(rng.integers(len(neighbours)))]
            side = float(np.sign(tp[1] - start[lean_item][0][1]))
            n_it = sim.items[lean_item]
            pos, q = lpose.lean_pose(n_it["shape"], n_it["dims"], start[lean_item][0], float(rng.uniform(12.0, 28.0)),
                                     0.0, side, float(tp[1] - side * _half_width(sim, target)), floor, front_x)
            _put(sim, lean_item, pos, q)
            posed = [lean_item]
        elif kind == "jumbled":
            for n in names:
                n_it = sim.items[n]
                q = lpose.random_quat(rng)
                pts = lpose.body_points(n_it["shape"], n_it["dims"]) @ lpose.quat_matrix(q).T
                p = start[n][0] + np.r_[rng.uniform(-0.01, 0.01, 2), 0.0]
                _put(sim, n, np.array([max(p[0], front_x - pts[:, 0].min()), p[1], floor + 0.03 - pts[:, 2].min()]), q)
            posed = list(names)
        sim.settle(1.0)
        before = {n: sim.pos(n) for n in names}
        sim.settle(0.3)
        at_rest = all(np.linalg.norm(sim.pos(n) - before[n]) < 0.003 for n in names)
        in_bin = all(sim.in_bin(n, r, c) for n in names)
        untouched = all(np.linalg.norm(sim.pos(n) - start[n][0]) < 0.01 for n in names if n not in posed)
        tq = sim.pose(target)[1]
        tilt, yaw = lpose.tilt_deg(tq), lpose.yaw_deg(tq)
        lean_tilt = lpose.tilt_deg(sim.pose(lean_item)[1])
        reached = lpose.reached(kind, lean_tilt if kind == "neighbour_lean" else tilt, yaw, want_yaw, shape, dims)
        info = {"suite": suite, "split": split, "kind": kind, "attempts": attempt, "tilt_deg": round(tilt, 1),
                "yaw_deg": round(yaw, 1), "class": lpose.measured_class(tilt), "commanded_yaw_deg": round(want_yaw, 1),
                "yaw_limit_deg": lpose.yaw_limit_deg(shape, dims), "support": support, "posed": posed,
                **({"lean_item": lean_item, "lean_tilt_deg": round(lean_tilt, 1)} if kind == "neighbour_lean" else {}),
                **lpose.graspable(shape, dims, sim.pos(target), tq, floor + GRIP_Z),
                "ok": bool(reached and at_rest and in_bin and untouched)}
        if info["ok"]:
            break
        info["why"] = [w for w, bad in (("pose", not reached), ("moving", not at_rest), ("left the bin", not in_bin),
                                        ("moved others", not untouched)) if bad]
    print(f"[sim] pose stress {suite} {info.get('kind')}: {'ok' if info['ok'] else 'NOT reached'} tilt "
          f"{info.get('tilt_deg')} yaw {info.get('yaw_deg')} feasible {info.get('feasible')} "
          f"after {info.get('attempts')} draw(s)", flush=True)
    return info


def run_skill(sim, r, c, placed, target, task, sock):
    """The skill part of one episode (expert, recorded expert, policy or a BT baseline). Returns (stage, detail,
    recorded episode)."""
    if target is None:
        return "refused", {"reason": "no front item"}, None
    if args.hard_target and not any(sim.items[n]["dims"][2] > sim.items[target]["dims"][2] + 0.005
                                     for n in getattr(sim, "last_front", []) if n != target):
        return "refused", {"reason": "no taller front neighbour (--hard-target)"}, None
    if args.mode == "dagger":
        return dagger_skill(sim, r, c, placed, sock, task, target, sim.ep_rng)
    if args.mode == "policy":
        try:
            stage, detail = policy_skill(sim, r, c, placed, sock, task, target)
        finally:
            if args.agent_url:  # the skill ended (handover, time limit, refusal, error): stop the Jetson's command
                sock.end()
        return stage, detail, None
    if BASELINE:
        if not GRIPPER:
            raise SystemExit("--mode classic_bt / hybrid_bt are built for the gripper (--tool gripper)")
        return baseline_skill(sim, r, c, placed, target)
    if args.min_target_height and sim.items[target]["dims"][2] < args.min_target_height:
        return "refused", {"reason": "target shorter than --min-target-height"}, None
    if GRIPPER:
        return expert_grip(sim, r, c, target, placed, record=args.mode == "record")
    return expert(sim, r, c, target, record=args.mode == "record")


def task_text(target, r, c):
    return f"pick the {target} from the bin in row {r + 1}, column {c + 1}" if target else ""


SUITE_ORDER = ("E01", "E02", "E03", "E04", "E05", "E06", "E07", "E08", "E09", "C1", "C2", "C3")
SLOT_CAP = 2000


def seed_base(split, version):
    """Same rule as src/services/shelf_local.seed_base (data-model.md)."""
    n = int(str(version).lstrip("v"))
    return (1_000_000 if split == "dev" else 2_000_000) + 30_000 * (n - 1)


def slot_seed(split, version, suite, k):
    return seed_base(split, version) + 2000 * SUITE_ORDER.index(suite) + k


def read_scenes(bench, suite):
    f = bench / "scenes" / f"{suite}.jsonl"
    if not f.is_file():
        return []
    out = []
    for line in f.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def generate_scenarios(sim):
    """--mode scenarios: for each suite, examine the next unexamined slots with the expert until the suite has
    --until-feasible feasible scenes (or SLOT_CAP slots). Each slot is appended to scenes/<suite>.jsonl as soon as it is
    examined, with its settled item poses, so a replay is the same scene whatever the layout code becomes."""
    suites = [x for x in (args.suites.split(",") if args.suites else SUITE_VARY) if x]
    for x in suites:
        if x not in SUITE_VARY:
            raise SystemExit(f"--suites: {x} is not built (supported: {', '.join(SUITE_VARY)})")
    bench = Path(args.bench_dir)
    (bench / "scenes").mkdir(parents=True, exist_ok=True)
    man = bench / "manifest.json"
    if not man.is_file():
        man.write_text(json.dumps({
            "task": "shelfpicking_local_data", "version": args.version, "split": args.split, "shelves": 1,
            "map": MAP_VERSION, "fc_version": lfc.FC_VERSION, "seed_base": seed_base(args.split, args.version),
            "suites": list(SUITE_VARY), "unsupported": list(UNSUPPORTED_SUITES), "slot_cap": SLOT_CAP}, indent=1),
            encoding="utf-8")
    for suite in suites:
        scenes = read_scenes(bench, suite)
        feasible = sum(1 for x in scenes if x.get("feasible"))
        k = max((x["slot"] for x in scenes), default=-1) + 1
        while feasible < args.until_feasible and k < SLOT_CAP:
            seed = slot_seed(args.split, args.version, suite, k)
            rng = np.random.default_rng(seed)
            scope = suite_scope(suite, args.split, np.random.default_rng([seed, 11]))
            sim.t, sim.frames, sim.tool_cmd = 0, None, 0.0
            sim.apply_scope(scope)
            sim.set_arm(HOME)
            r, c, placed, target = sim.layout(rng, NOMINAL, scope.get("spatial_jitter"), scope.get("spatial_behind"))
            front = sim.last_front
            rec = {"id": f"{suite}-{args.split}-{k}", "suite": suite, "split": args.split, "slot": k, "seed": seed,
                   "scope": scope, "bin": [r + 1, c + 1], "shelf": 1, "target": target, "front": front}
            if suite == "E09" and len(front) < 2:  # instruction following: the scene must offer another front item
                rec.update(feasible=False, refusal="needs two front items", items={}, task="")
            else:
                sim.settle(0.6)
                poses = {n: sim.pose(n) for n in placed}
                placed = {n: poses[n][0] for n in placed}
                task = task_text(target, r, c)
                t_cmd = sim.t
                stage, detail, _ = run_skill(sim, r, c, placed, target, task, None)
                ok = stage != "refused"
                rec.update(task=task, feasible=ok, refusal=None if ok else detail.get("reason"),
                           items={n: {"pos": np.round(p, 5).tolist(), "quat": np.round(q, 6).tolist()}
                                  for n, (p, q) in poses.items()},
                           expert={"stage": stage, "reason": detail.get("reason"),
                                   "time_s": round((sim.t - t_cmd) / PHYSICS_HZ, 2)})
            with (bench / "scenes" / f"{suite}.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            feasible += bool(rec["feasible"])
            k += 1
            print(f"[scenarios] {suite} slot {k - 1} seed {seed}: {'feasible' if rec['feasible'] else 'refused'} "
                  f"[{feasible}/{args.until_feasible} feasible]", flush=True)
    print("[scenarios] done", flush=True)


def episodes(ranges):
    """(seed, scope, varied, scenario or None) per episode: manifest scenes (--scenarios, feasible ones of --split), or
    seeds from --seed with values drawn from --ranges."""
    if args.trial_plan:
        for sc in json.loads(Path(args.trial_plan).read_text(encoding="utf-8")):
            yield sc["seed"], sc["scope"], list(SUITE_VARY.get(sc["suite"], ())), sc
        return
    if args.bench_dir and args.trials_per_suite:
        bench = Path(args.bench_dir)
        used = set(json.loads(Path(args.skip_used).read_text(encoding="utf-8"))) if args.skip_used else set()
        for part in args.trials_per_suite.split(","):
            suite, m = part.split(":")
            todo = [sc for sc in read_scenes(bench, suite) if sc.get("feasible") and sc["id"] not in used][:int(m)]
            if len(todo) < int(m):
                print(f"[sim] {suite}: only {len(todo)} unused feasible scenes for {m} trials", flush=True)
            for sc in todo:
                sc = {**sc, "items": sc["items"]}
                yield sc["seed"], sc["scope"], list(SUITE_VARY.get(sc["suite"], ())), sc
        return
    if args.scenarios:
        man = json.loads(Path(args.scenarios).read_text(encoding="utf-8"))
        wanted = set(args.suites.split(",")) if args.suites else None
        for sc in man["scenarios"]:
            if sc["split"] == args.split and sc["feasible"] and (wanted is None or sc["suite"] in wanted):
                yield sc["seed"], sc["scope"], list(SUITE_VARY.get(sc["suite"], ())), sc
        return
    for ep in range(args.episodes):
        seed = args.seed + ep
        scope, varied = sample_scope(seed, ranges)
        yield seed, scope, varied, None


def main():
    sim = Sim()
    if args.mode == "scenarios":
        generate_scenarios(sim)
        sim.tl.stop()
        simulation_app.close()
        return
    results = open(args.results_json, "a", encoding="utf-8") if args.results_json else None
    sock = None
    if args.mode in ("policy", "dagger"):
        if args.agent_url:
            from jetson_eval_transport import JetsonAgent

            sock = JetsonAgent(args.agent_url, args.agent_profile, args.agent_version, JOINT_NAMES, ["front", "wrist"],
                               namespace=args.agent_namespace)
            print(f"[eval] Jetson robot-agent {args.agent_url}: {args.agent_profile}/{args.agent_version}", flush=True)
        else:
            import socket

            sock = socket.create_connection((HOST, args.port), timeout=300)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            send_msg(sock, {"cmd": "info"})
            print(f"[eval] policy server: {recv_msg(sock)}", flush=True)
    out_dir = Path(args.record) if args.mode in ("record", "dagger", "grounding") else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    wins, saved, attempts = 0, 0, 0
    tag = "eval" if args.mode == "policy" else args.mode if BASELINE or args.mode == "dagger" else "expert"
    media = Path(args.media_dir) if args.media_dir and args.mode not in ("record", "dagger") else None
    quota = lvid.MediaQuota.load(args.media_quota, media) if media is not None else None
    ranges = parse_ranges(args.ranges)
    print(f"[sim] scene variation {MAP_VERSION}: {json.dumps(ranges)}", flush=True)
    suite_kn, stopped = {}, set()  # spec 009 rounds: per suite (successes, trials) and suites stopped early
    for ep, (seed, scope, varied, sc) in enumerate(episodes(ranges)):
        if args.target_demos and saved >= args.target_demos:
            break
        if sc and sc["suite"] in stopped:
            continue
        t0 = time.time()
        sim.t, sim.frames, sim.tool_cmd = 0, None, 0.0
        sim.skill_t0, sim.handover_t, sim.infer_ms = None, None, []
        sim.apply_scope(scope)
        sim.set_arm(HOME)
        if sc:
            r, c, placed = sim.place_scenario(sc)
            target = sc["target"]
            sim.settle(0.3)
            pose_info = apply_pose_stress(sim, sc, r, c, target, placed) if args.pose_stress and target else None
        else:
            r, c, placed, target = sim.layout(np.random.default_rng(seed), scope["spatial"])
            if args.front_target >= 0:  # same layout (the rng draws are unchanged), the chosen front item as target
                target = sim.last_front[args.front_target] if args.front_target < len(sim.last_front) else None
            sim.settle(0.6)
            pose_info = None
        poses0 = {n: tuple(np.round(v, 5).tolist() for v in sim.pose(n)) for n in placed}  # after settling
        placed = {n: sim.pos(n) for n in placed}  # after settling
        if args.save_frames and ep == 0:
            sim.frames = Path(args.save_frames)
            sim.frames.mkdir(parents=True, exist_ok=True)
        task = sc["task"] if sc else task_text(target, r, c)
        if args.mode == "grounding":  # stage-1 labels: the first recorded frame of a demo + where every item is
            grounding_capture(sim, r, c, placed, target, seed, out_dir)
            continue
        t_cmd = sim.t
        if target is not None:
            sim.start_telemetry(target, list(placed))
        sim.ep_rng = np.random.default_rng([seed, 37])  # dagger: takeover time; own stream, layouts unchanged
        sim.dart_gen = (Dart(np.random.default_rng([seed, 31]), args.dart_noise, args.dart_tau, args.dart_taper)
                        if args.dart_noise > 0 and args.mode == "record" and GRIPPER else None)
        not_reached = pose_info is not None and not pose_info["ok"]  # the asked pose could not be reached on this scene
        m_suite = args.media_suite or (sc["suite"] if sc else "-")
        # a replayed E01 scene gets the suite as prefix; a planned F0x / P0x trial's id carries it already
        m_id = ((f"{args.media_suite}:{sc['id']}" if args.media_suite and sc.get("suite") != args.media_suite
                 else sc["id"]) if sc else f"seed-{seed}")
        sim.park_shift_cm, sim.phase = None, "start"
        if media is not None and target is not None and not not_reached:
            sim.video = lvid.TrialVideo(media / m_id.replace(":", "_"),
                                        [task, f"{m_suite}  {m_id}  |  {args.media_label or tag}"])
        if not_reached:
            stage, detail, ep_rec = "refused", {"reason": "pose stress not reached"}, None
        else:
            stage, detail, ep_rec = run_skill(sim, r, c, placed, target, task, sock)
        dart = ({"noise": args.dart_noise, "tau_s": args.dart_tau, "taper_s": args.dart_taper,
                 "peak_rad": round(sim.dart_gen.peak, 4)} if sim.dart_gen is not None else None)
        sim.phase = "scoring: settle"
        tel = sim.stop_telemetry()
        t_place = sim.t if stage == "placed" else None
        vram_peak = None  # chỉ số nghiệp vụ (ADR-017): VRAM đỉnh của policy server sau trial
        if sock is not None:
            try:
                send_msg(sock, {"cmd": "info"})
                vram_peak = recv_msg(sock).get("vram_peak_gib")
            except Exception:
                vram_peak = None
        rec = {"episode": ep, "seed": seed, "bin": [r + 1, c + 1], "items": list(placed), "target": target,
               "task": task, "scope": scope, "varied": varied, "map": MAP_VERSION,
               **({"scenario": sc["id"], "suite": sc["suite"], "split": sc["split"],
                   **{k: sc[k] for k in ("part", "layout") if sc.get(k)}} if sc else {}),
               **({"vram_peak_gib": vram_peak} if vram_peak is not None else {}),
               **({"dart": dart} if dart else {}),
               **({"pose_stress": pose_info} if pose_info is not None else {}),
               **({"park_shift_cm": sim.park_shift_cm} if sim.park_shift_cm is not None else {}),
               **detail, **score(sim, r, c, placed, target, stage, t_cmd, t_place, detail, poses0, tel),
               "skill_t0": sim.skill_t0, "handover_t": sim.handover_t,
               "tote": "not run" if args.end_at_handover else "run",
               "run_id": args.run_id, "mode": args.mode, "sim_version": SIM_VERSION, "wall_s": round(time.time() - t0, 1),
               "sim_s": round(sim.t / PHYSICS_HZ, 2), "infer_s": round(sum(sim.infer_ms) / 1000.0, 2)}
        if sim.video is not None:  # sampled: keep the video only when the quota asks for it, the contact sheet always
            keep, why = quota.decide(m_suite, rec) if stage != "refused" else (False, "refused")
            files = sim.video.close(keep)
            sim.video = None
            if files["video"]:
                quota.kept(m_suite, rec)
            with (media / "index.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"run_id": args.run_id, "scenario": m_id, "suite": m_suite, "target": target,
                                    "success": bool(rec.get("success")), "class": lvid.primary_class(rec),
                                    "stage": stage, "reason": why, **files}) + "\n")
            rec["media"] = {k: files[k] for k in ("video", "thumb")}
        wins += rec["first_attempt_success"]
        attempts += 1
        # DART / DAgger demos must not teach the hand to rub the shelf: the noise pushed it into a bin wall (07/12, 71 N
        # for 1.4 s) on a trial the v2 rule still counts as a success; a dagger policy may have hit it before takeover
        noisy = dart or args.mode == "dagger"
        if out_dir and ep_rec and rec["first_attempt_success"] and not (noisy and rec["fc"].get("FC04")):
            save_episode(ep_rec, out_dir / f"episode_{seed:06d}.npz", task,
                         {"seed": seed, "bin": rec["bin"], "target": target, "items": list(placed), "scope": scope,
                          "varied": varied, "map": MAP_VERSION, **({"dart": dart} if dart else {}),
                          **({"dagger": detail.get("dagger"), "run_id": args.run_id} if args.mode == "dagger" else {})})
            saved += 1
        n_frames = len(ep_rec["state"]) if ep_rec else 0
        print(f"[{tag}] episode {ep} {('scenario ' + sc['id']) if sc else ('seed ' + str(seed))} bin {rec['bin']} "
              f"target {target!r}: {stage} {'SUCCESS' if rec['first_attempt_success'] else 'fail'} "
              f"fc {json.dumps({k: v for k, v in rec['fc'].items() if v})} "
              f"{json.dumps(detail) if detail else ''} scope {json.dumps(scope)} [{wins}/{attempts}]"
              + (f" saved {saved} ({n_frames} frames)" if out_dir else ""), flush=True)
        if results:
            results.write(json.dumps(rec) + "\n")
            results.flush()
        # rounds count success only (with --end-at-handover: handover), never shelf contact; only the in-range part counts
        # (out-of-range trials only warn), and they are skipped once their suite has stopped
        if sc and args.round and sc.get("part", "id") == "id":
            ok = (rec.get("handover") or {}).get("ok") if args.end_at_handover else rec.get("success")
            k, n = suite_kn.get(sc["suite"], (0, 0))
            k, n = k + bool(ok), n + 1
            suite_kn[sc["suite"]] = (k, n)
            if lfc.should_stop(k, n, args.round, args.stop_below):
                stopped.add(sc["suite"])
                stop = {"suite_stop": sc["suite"], "k": k, "n": n, "upper": round(lfc.wilson_upper(k, n), 3),
                        "threshold": args.stop_below, "run_id": args.run_id, "sim_version": SIM_VERSION}
                print(f"[{tag}] suite {sc['suite']} stopped after {n} trials: {k}/{n}, Wilson upper "
                      f"{stop['upper']} < {args.stop_below}", flush=True)
                if results:
                    results.write(json.dumps(stop) + "\n")
                    results.flush()
    print(f"[{tag}] done: {wins}/{attempts} successful" + (f", {saved} episodes saved" if out_dir else ""), flush=True)
    if sock:
        sock.close()
    if args.mode == "hybrid_bt":
        import vlm_client

        vlm_client.unload()  # the VLM would otherwise hold its GPU memory past the run
    sim.tl.stop()
    simulation_app.close()


if __name__ == "__main__":
    main()
