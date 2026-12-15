"""Shelf-picking test bench in Isaac Sim 6: Franka FR3 with its parallel gripper (or, with --tool suction, a suction
rod) picks one named item from a shelf bin into a tote, without dragging the neighbours out; when it cannot, it hands
the request to a human.

v0: scene + scripted expert (the BT + hand-written skill baseline of drafts/spec-shelf-picking.md) + the per-episode
check of drafts/eval-shelf-scenarios.md. Policy mode (wire protocol) and dataset recording come next.

Scene (drafts/spec-shelf-picking.md, section 4): pod-width shelf, 1 m wide, 3 columns x 4 rows of 0.33 x 0.30 x 0.35 m
bins, bin floors at 0.45 / 0.75 / 1.05 / 1.35 m, a 2.5 cm lip at the front of each floor (Vulcan's "bin lip"); the
robot base 0.7 m high, the shelf face 0.62 m in front of it (+x; with the suction tool every face distance
from 0.55 to 0.70 m reaches all 12 bins). Items are boxes and cylinders with exact sizes and
colours, so scenarios (narrow front, tight to the bin height, touching neighbours) are set by numbers.

Gripper (default): the Franka hand's fingers close sideways (world y) on the item's front, pads 1.5 cm over it; the
grasp is friction only. An item wider than the 8 cm opening, or without room beside it for the fingers, is refused.
The BT parks the hand with the fingers closed; the skill opens them (action 8 = commanded finger gap, metres).

Suction (--tool suction): a 15 cm rod beyond the hand's fingertips (Vulcan picks with suction on a 200 mm extension; the Franka hand is
~0.2 m wide and would hit the side walls of a 0.31 m bin). The cup attaches (a fixed joint) only when its tip is on an
item face at least as large as the cup and facing it; releasing removes the joint.

    F:\\Isaac\\isaacsim\\python.bat shelf_pick_sim.py --headless --episodes 5 --seed 100000 --results-json out.jsonl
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
parser.add_argument("--episodes", type=int, default=5)
parser.add_argument("--seed", type=int, default=100000, help="episode i uses seed + i (training 0-39999, test >= 100000)")
parser.add_argument("--results-json", default="")
parser.add_argument("--save-frames", default="", help="debug: save camera frames of the first episode here")
parser.add_argument("--warehouse", action="store_true", help="load Isaac's warehouse around the cell (slower)")
parser.add_argument("--mode", choices=["expert", "record", "policy", "scenarios"], default="expert",
                    help="expert: scripted skill, scored; record: expert, successful skills saved to --record as "
                         "episode_*.npz (npz_to_lerobot.py); policy: the in-bin skill comes from a policy server")
parser.add_argument("--record", default="", help="record mode: directory for episode_*.npz")
parser.add_argument("--port", type=int, default=0, help="policy mode: policy server port (wire.py)")
parser.add_argument("--exec-steps", type=int, default=10, help="policy mode: actions executed per chunk")
parser.add_argument("--skill-seconds", type=float, default=15.0, help="policy mode: time limit of the in-bin skill")
parser.add_argument("--tool", choices=["gripper", "suction"], default="gripper",
                    help="end effector: the Franka hand's parallel fingers, or a suction rod (Vulcan-style)")
parser.add_argument("--ranges", default="",
                    help='scene variation (map-v1): JSON (or @file with it) {"visual": [lo, hi], "spatial": [...], "geometry": [...], '
                         '"physical": [...]} on a 0-100 axis; each episode draws its values from these ranges (20%% '
                         'nominal, 50%% one group, 30%% two groups). Empty: every group at 50 (the fixed scene)')
parser.add_argument("--target-demos", type=int, default=0,
                    help="record mode: stop once this many demos are saved (--episodes is then the attempt cap)")
parser.add_argument("--scenarios", default="",
                    help="expert / policy: replay the scenes of this manifest (from --mode scenarios) instead of seeds")
parser.add_argument("--split", choices=["dev", "test"], default="dev",
                    help="scenarios: which split to generate / replay (dev: values 10-90; test: 0-10 and 90-100)")
parser.add_argument("--suites", default="", help="scenarios: comma-separated suite ids (default: every supported suite)")
parser.add_argument("--per-suite", type=int, default=20, help="scenarios: feasible scenes per suite to generate")
parser.add_argument("--out", default="", help="scenarios: manifest file to write (rewritten after every scene)")
parser.add_argument("--trace-dir", default="", help="optional directory to save per-episode state traces for Dataroom")
parser.add_argument("--asset-root", default=os.environ.get(
    "ISAAC_ASSET_ROOT", "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0"))
args = parser.parse_args()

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
from shelf_reach_scan import Chain  # noqa: E402
from shelf_reach_scan import ik as _ik  # noqa: E402
from wire import HOST, recv_msg, send_msg  # noqa: E402

PHYSICS_HZ = 60.0
REC_EVERY = 2  # record / control at 30 Hz
W, H = 640, 480

URDF = Path("F:/Isaac/isaacsim/exts/isaacsim.robot_motion.cumotion/robot_configurations/franka/robot.urdf")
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

# name, shape, size (depth x, width y, height z) or (diameter, height), colour (rgb), mass kg
ITEMS = [
    ("red box", "box", (0.10, 0.07, 0.12), (0.85, 0.10, 0.10), 0.30),
    ("blue box", "box", (0.08, 0.065, 0.16), (0.10, 0.25, 0.85), 0.40),  # white box: the one too wide to grip
    ("green box", "box", (0.12, 0.06, 0.10), (0.10, 0.65, 0.20), 0.25),
    ("yellow box", "box", (0.09, 0.065, 0.20), (0.90, 0.80, 0.10), 0.45),
    ("white box", "box", (0.07, 0.10, 0.08), (0.92, 0.92, 0.92), 0.20),
    ("orange can", "cyl", (0.07, 0.11), (0.95, 0.50, 0.05), 0.35),
    ("purple can", "cyl", (0.06, 0.14), (0.55, 0.15, 0.70), 0.30),
    ("black bottle", "cyl", (0.06, 0.19), (0.08, 0.08, 0.08), 0.50),
]


# ------------------------------------------------------------------------------------------------ scene variation
# Đạt's four groups on a 0-100 axis (map-v1). 50 is the fixed scene used before 30/11, so old seeds and results hold.
MAP_VERSION = "map-v1"
GROUPS = ("visual", "spatial", "geometry", "physical")
APPLIED = ("visual", "spatial", "physical")  # geometry: recorded as None until the shelf / item sizes can vary
NOMINAL = 50.0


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
    varied = [] if k < 0.2 else list(rng.choice(APPLIED, size=1 if k < 0.7 else 2, replace=False))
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
        self.set_arm(HOME)
        for _ in range(30):
            simulation_app.update()
        self._check_fk()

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
        return {"path": path, "rigid": RigidPrim(path), "shape": shape, "dims": np.array(dims), "mass": mass,
                "mass_attr": UsdPhysics.MassAPI(prim).GetMassAttr(), "friction": pm}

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
        eye, target = np.array([-0.45, 0.30, 1.55]), np.array([0.62, 0.0, 0.95])
        cams["front"] = self._camera("/World/front_camera", eye, look_at_quat(eye, target), 18.0)
        # wrist camera on the hand, looking along the suction rod (hand +z); USD cameras look along -Z
        cams["wrist"] = self._camera(f"{self.hand_path}/wrist_camera", np.array([-0.065 if GRIPPER else 0.065, 0.0, 0.06]),
                                     np.array([0.0, 1.0, 0.0, 0.0]), 12.0)
        return cams

    def _camera(self, path, pos, q, focal):
        cam = RtxCamera(path, translations=np.array([pos], float), orientations=np.array([q]))
        c = UsdGeom.Camera(self.stage.GetPrimAtPath(path))
        c.GetFocalLengthAttr().Set(float(focal))
        c.GetHorizontalApertureAttr().Set(20.955)
        c.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 50.0))
        return CameraSensor(cam, resolution=(H, W), annotators=["rgb"])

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

    def target(self, q):
        self.last_target = np.asarray(q, np.float64)
        full = self.art.get_dof_positions().numpy()[0].copy()
        full[self.arm] = q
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

    def step(self):
        if self.rec is not None and self.t % REC_EVERY == 0:  # observation, then the action commanded for it
            imgs = [im[::2, ::2] for im in self.grab()]  # 320 x 240
            self.rec["state"].append(self.state())
            self.rec["action"].append(np.r_[self.last_target, self.tool_cmd].astype(np.float32))
            self.rec["front"].append(imgs[0])
            self.rec["wrist"].append(imgs[1])
        simulation_app.update()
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

    def stream(self, qs):
        for q in qs:
            self.target(q)
            self.step()

    def settle(self, seconds=0.5):
        for _ in range(int(seconds * PHYSICS_HZ)):
            self.step()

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
    """Gripper BT: a fixed Cartesian approach to the bin front (straight in from 25 cm in front of the shelf), the same
    for the expert and the policy, so the skill always starts from the same arm configuration. A joint-space move
    straight to the bin front snagged the hand on the board above low bins. [q per physics step] or None."""
    if (r, c) not in _PARK:
        end = bin_front(r, c)
        far = end - np.array([0.15, 0.0, 0.0])
        path = sim.plan((far, APPROACH), [(end, APPROACH, 0.15, "park")])
        _PARK[(r, c)] = [q for q, _ in path] if path else None
    return _PARK[(r, c)]


def bt_park(sim, r, c):
    path = park_path(sim, r, c)
    if path is None:
        return False
    sim.run(path[0], 2.0)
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


def expert_grip(sim, r, c, target, placed, record=False):
    """Scripted gripper skill (the baseline), same structure as `expert`: BT parks the closed hand in front of the bin
    -> skill: open to the item's width + 2 cm, in to the pads over its front, close, lift over the lip, out of the
    bin -> BT carries it to the tote and opens. Refuses an item too wide for the fingers or without room for them."""
    it = sim.items[target]
    p, d = sim.pos(target), it["dims"]
    if d[1] > GRIP_MAX - 0.01:
        return "refused", {"reason": "too wide for the gripper", "width_m": round(float(d[1]), 3)}, None
    open_w = min(GRIP_MAX, d[1] + 0.02)
    need = open_w / 2 + FINGER_T  # from the item's axis to each finger's outer side
    front = p[0] - d[0] / 2
    o = bin_origin(r, c)
    if p[1] + need > o[1] or p[1] - need < o[1] - (BIN_W - BOARD):
        return "refused", {"reason": "no room for the fingers", "blocked_by": "bin wall"}, None
    for n in placed:
        if n == target:
            continue
        q, dn = sim.pos(n), sim.items[n]["dims"]
        if q[0] - dn[0] / 2 > front + PAD + 0.01:  # behind the pads
            continue
        if abs(q[1] - p[1]) - dn[1] / 2 < need:
            return "refused", {"reason": "no room for the fingers", "blocked_by": n}, None
    grip_z = o[2] + GRIP_Z
    if p[2] + d[2] / 2 < grip_z + 0.005:
        return "refused", {"reason": "too short for the pads above the lip", "height_m": round(float(d[2]), 3)}, None
    # pads over a box's front; a can's pads must pass its axis (60-seed check: pad tips at the axis squeezed every can
    # backwards out of the fingers). The hand body (20 cm wide, front 2.5 cm behind the TCP) must stop before the side
    # walls and the neighbours' fronts it would cross.
    cyl = it["shape"] == "cyl"
    tcp_x, blocked = (p[0] + 0.005 if cyl else front + PAD), None
    span = (p[1] - HAND_HALF_W, p[1] + HAND_HALF_W)
    if span[1] > o[1] or span[0] < o[1] - (BIN_W - BOARD):
        if FACE_X - 0.002 + HAND_FRONT < tcp_x:
            tcp_x, blocked = FACE_X - 0.002 + HAND_FRONT, "bin wall"
    for n in placed:
        if n == target:
            continue
        q, dn = sim.pos(n), sim.items[n]["dims"]
        if q[1] + dn[1] / 2 > span[0] and q[1] - dn[1] / 2 < span[1] and q[2] + dn[2] / 2 > grip_z - HAND_HALF_H:
            lim = q[0] - dn[0] / 2 - 0.004 + HAND_FRONT
            if lim < tcp_x:
                tcp_x, blocked = lim, n
    if tcp_x + PAD_TIP - front < (d[0] / 2 + 0.015 if cyl else 0.02):
        return "refused", {"reason": "hand would hit the neighbours or the bin", "blocked_by": blocked}, None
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
            return "refused", {"reason": "no continuous path for this item"}, None
        k = max(i for i, (_, tag) in enumerate(full) if tag in ("start", "park"))
        park, path = [q for q, _ in full[: k + 1]], full[k:]
    phase = {}

    def shift(name):  # largest move of any other item so far (cm), per phase: which phase pushes the neighbours
        phase[name] = round(100 * max((float(np.linalg.norm(sim.pos(n)[:2] - placed[n][:2])) for n in placed
                                       if n != target), default=0.0), 1)

    sim.tool_cmd = 0.0
    sim.run(park[0], 2.0)  # BT: to 25 cm in front of the bin (away from the shelf), then straight in, fingers closed
    shift("to_far")
    sim.stream(park[1:])
    sim.settle(0.2)
    shift("park")
    if record:
        sim.rec = {"state": [], "action": [], "front": [], "wrist": []}
    sim.tool_cmd = open_w
    p_start = sim.pos(target)
    sim.stream([q for q, tag in path if tag == "reach"])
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
            "gap_open_mm": round(1000 * gap_open, 1), "open_cmd_mm": round(1000 * open_w, 1), "shape": it["shape"]}
    if held != target:
        sim.rec = None
        sim.release_tool()
        sim.settle(0.3)
        sim.run(path[0][0], 1.0)
        sim.tool_cmd = 0.0
        return "handoff", {"reason": "grasp missed", "held": held, "gap_m": round(sim.gap(), 4), **diag}, None
    sim.stream([q for q, tag in path if tag == "extract"])
    sim.settle(0.1)
    shift("extract")
    rec, sim.rec = sim.rec, None
    if sim.held_item([target]) != target or sim.pos(target)[0] > FACE_X:  # slipped out on the way out of the bin
        sim.release_tool()
        sim.settle(0.3)
        sim.tool_cmd = 0.0
        sim.run(HOME, 1.5)
        return "handoff", {"reason": "lost the item on the way out", "gap_m": round(sim.gap(), 4),
                           "item_rel_tcp_mm": np.round(1000 * (sim.pos(target) - sim.tip_world()[0]), 1).tolist(),
                           **{k: v for k, v in diag.items() if k != "item_rel_tcp_mm"}}, None
    sim.stream([q for q, tag in path if tag == "carry"])
    shift("carry")
    stage, detail = release(sim, above)
    shift("release")
    sim.tool_cmd = 0.0
    return stage, {**detail, "neighbour_shift_cm": phase}, rec


def policy_skill(sim, r, c, placed, sock, task, target=None):
    """BT parks the tool in front of the bin, the policy does the skill (joint targets + suction command at 30 Hz),
    the BT takes over once an item is held outside the shelf. Whatever the cup holds is carried: a wrong item ends in
    the tote and is scored as such.

    Grasp telemetry for the failure classes (FC02 missed grasp, FC03 extraction failure), checked every control step:
    `closed_in_shelf` the tool was closed (gripper commanded under CLOSE_CMD, or suction on) with the tip at the shelf;
    `held_target_in_shelf` the target was held there at least once; `extracted_target` the target was the item held
    when the BT took over outside the shelf."""
    grasp = {"closed_in_shelf": False, "held_target_in_shelf": False, "extracted_target": False}
    if GRIPPER:
        if not bt_park(sim, r, c):
            return "refused", {"reason": "bin front unreachable"}
    else:
        q, ok = sim.solve(bin_front(r, c), APPROACH, HOME)
        if not ok:
            return "refused", {"reason": "bin front unreachable"}
        sim.run(q, 2.0)
    sim.settle(0.2)
    send_msg(sock, {"cmd": "reset", "seed": int(sim.t)})
    recv_msg(sock)
    deadline, infer_ms, held, trace = sim.t + int(args.skill_seconds * PHYSICS_HZ), [], None, []
    while sim.t < deadline and simulation_app.is_running():
        imgs = [im[::2, ::2] for im in sim.grab()]
        t0 = time.perf_counter()
        send_msg(sock, {"cmd": "infer", "state": sim.state(), "images": imgs, "cam_names": ["front", "wrist"],
                        "task": task, "exec_steps": args.exec_steps})
        chunk = np.asarray(recv_msg(sock)["actions"], np.float64)
        infer_ms.append(1000 * (time.perf_counter() - t0))
        for a in chunk[: args.exec_steps]:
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
            for _ in range(REC_EVERY):
                sim.step()
            tip = sim.tip_world()[0]
            out_of_shelf = tip[0] < FACE_X - 0.06
            if GRIPPER:
                held = sim.held_item(list(placed))
            if not out_of_shelf:
                grasp["closed_in_shelf"] |= (sim.tool_cmd < CLOSE_CMD) if GRIPPER else sim.suction is not None
                grasp["held_target_in_shelf"] |= target is not None and held == target
            if args.trace_dir:
                trace.append({
                    "t": int(sim.t),
                    "gap": round(float(sim.gap() if GRIPPER else float(sim.suction is not None)), 4),
                    "tool_cmd": round(float(sim.tool_cmd), 4),
                    "tip_x": round(float(tip[0]), 4),
                    "held": held,
                })
            if (held if GRIPPER else sim.suction) is not None and out_of_shelf:  # held, out of the shelf: BT takes over
                grasp["extracted_target"] = target is not None and held == target
                if GRIPPER:
                    sim.tool_cmd = 0.0  # keep squeezing through the carry
                carry, above = transfer_segments(tip)
                path = sim.plan((tip, APPROACH), carry, seed_q=sim.arm_q())
                info = {"held": held, "infer_ms_mean": round(float(np.mean(infer_ms)), 1),
                        "infer_ms_p95": round(float(np.percentile(infer_ms, 95)), 1), "n_infer": len(infer_ms),
                        "_trace": trace, **grasp}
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
                       "n_infer": len(infer_ms), "_trace": trace, **grasp}


def save_episode(rec, path, task, meta):
    tmp = path.with_name("tmp_" + path.name)  # write + rename: a killed run never leaves a truncated episode_*.npz
    np.savez_compressed(tmp, state=np.asarray(rec["state"], np.float32), action=np.asarray(rec["action"], np.float32),
                        front=np.asarray(rec["front"], np.uint8), wrist=np.asarray(rec["wrist"], np.uint8),
                        task=task, fps=PHYSICS_HZ / REC_EVERY, names=np.array(JOINT_NAMES), meta=json.dumps(meta))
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


def failure_classes(sim, r, c, placed, target, stage, detail, quats0, wrong):
    """Failure classes FC02, FC03, FC06 (tilt part), FC07 of one episode, measured in the same run as success.

    Not exclusive: an episode can carry several (a missed grasp that ends in a timeout, a wrong item that also drags a
    neighbour). Picking one primary cause per episode is left to the report. FC06 position stays `dragged`; the tilt part
    is `tilted` here, and `first_attempt_success` does not use it yet (that would change the success definition)."""
    detail = detail or {}
    reason = detail.get("reason")
    # FC02: the expert says so; the policy closed the tool at the shelf but never held the target there or outside.
    missed = reason in ("grasp missed", "suction did not seal") or (
        bool(detail.get("closed_in_shelf")) and not detail.get("held_target_in_shelf")
        and not detail.get("extracted_target"))
    # FC03: the target was held in the bin but never came out held (slipped, stuck, or the skill ran out of time).
    extraction = reason == "lost the item on the way out" or (
        bool(detail.get("held_target_in_shelf")) and not detail.get("extracted_target"))
    # FC06 tilt: other items whose up axis turned more than TILT_MAX_DEG.
    tilts = {}
    if quats0:
        tilts = {n: tilt_deg(quats0[n], sim.pose(n)[1]) for n in placed if n != target and n in quats0}
    tilted = [n for n, t in tilts.items() if t > TILT_MAX_DEG]
    # FC07: the target was carried and released over the tote (stage "placed", not a wrong item), but did not come to
    # rest inside it: outside the tote, or still moving more than SETTLE_DRIFT_M over a further SETTLE_CHECK_S.
    placement, drift = False, None
    carried = detail.get("held", target) == target and not wrong
    if stage == "placed" and target is not None and carried:
        p0 = sim.pos(target)
        sim.settle(SETTLE_CHECK_S)
        drift = float(np.linalg.norm(sim.pos(target) - p0))
        placement = not sim.in_tote(target) or drift > SETTLE_DRIFT_M
    return {"missed_grasp": bool(missed), "extraction_failure": bool(extraction), "tilted": tilted,
            "max_neighbor_tilt_deg": round(max(tilts.values(), default=0.0), 1),
            "placement_failure": bool(placement),
            "target_settle_drift_cm": round(100 * drift, 2) if drift is not None else None}


def score(sim, r, c, placed, target, stage, t_cmd, t_place, detail=None, quats0=None):
    """Per-episode measures of drafts/eval-shelf-scenarios.md section 3, plus the failure classes (`failure_classes`).
    `detail` is what the skill returned; `quats0` the items' orientations after settling, before the skill."""
    others = [n for n in placed if n != target]
    wrong0 = [n for n in others if sim.in_tote(n)]
    fc = failure_classes(sim, r, c, placed, target, stage, detail, quats0, wrong0)  # FC07 settles first
    moved = {n: float(np.linalg.norm(sim.pos(n)[:2] - placed[n][:2])) for n in others}
    dragged = [n for n in others if moved[n] >= 0.03 or not sim.in_bin(n, r, c)]
    wrong = [n for n in others if sim.in_tote(n)]
    dropped = [n for n in placed if not sim.in_tote(n) and not sim.in_bin(n, r, c)]
    ok = stage == "placed" and sim.in_tote(target) and not dragged and not wrong
    return {"first_attempt_success": bool(ok), "stage": stage, "target_in_tote": bool(sim.in_tote(target)),
            "dragged": dragged, "wrong_item": wrong, "dropped": dropped,
            "handoff": stage in ("refused", "handoff"),
            "time_to_place_s": round((t_place - t_cmd) / PHYSICS_HZ, 2) if t_place else None,
            "max_neighbor_shift_cm": round(100 * max(moved.values(), default=0.0), 1),
            "target_final_pos": np.round(sim.pos(target), 3).tolist() if target else None, **fc}


def run_skill(sim, r, c, placed, target, task, sock):
    """The skill part of one episode (expert, recorded expert or policy). Returns (stage, detail, recorded episode)."""
    if target is None:
        return "refused", {"reason": "no front item"}, None
    if args.mode == "policy":
        stage, detail = policy_skill(sim, r, c, placed, sock, task, target)
        return stage, detail, None
    if GRIPPER:
        return expert_grip(sim, r, c, target, placed, record=args.mode == "record")
    return expert(sim, r, c, target, record=args.mode == "record")


def task_text(target, r, c):
    return f"pick the {target} from the bin in row {r + 1}, column {c + 1}" if target else ""


def generate_scenarios(sim):
    """--mode scenarios: per suite, scenes with the suite's values drawn from the split's band, until --per-suite of them
    are feasible (the expert did not refuse) or 3x that many were tried. Each scene keeps its settled item poses, so a
    replay is the same scene whatever the layout code becomes. The expert's result is the feasibility label and baseline."""
    suites = [x for x in (args.suites.split(",") if args.suites else SUITE_VARY) if x]
    for x in suites:
        if x not in SUITE_VARY:
            raise SystemExit(f"--suites: {x} is not built (supported: {', '.join(SUITE_VARY)})")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"task": "franka_shelf_pick", "tool": args.tool, "map": MAP_VERSION, "split": args.split,
                "seed_start": args.seed, "per_suite": args.per_suite, "unsupported": list(UNSUPPORTED_SUITES),
                "scenarios": []}
    seed = args.seed
    for suite in suites:
        feasible = tried = 0
        while feasible < args.per_suite and tried < 3 * args.per_suite:
            rng = np.random.default_rng(seed)
            scope = suite_scope(suite, args.split, np.random.default_rng([seed, 11]))
            sim.t, sim.frames, sim.tool_cmd = 0, None, 0.0
            sim.apply_scope(scope)
            sim.set_arm(HOME)
            r, c, placed, target = sim.layout(rng, NOMINAL, scope.get("spatial_jitter"), scope.get("spatial_behind"))
            front = sim.last_front
            seed += 1
            if suite == "E09" and len(front) < 2:  # instruction following: the scene must offer another front item
                continue
            sim.settle(0.6)
            poses = {n: sim.pose(n) for n in placed}
            placed = {n: poses[n][0] for n in placed}
            task = task_text(target, r, c)
            t_cmd = sim.t
            stage, detail, _ = run_skill(sim, r, c, placed, target, task, None)
            res = score(sim, r, c, placed, target, stage, t_cmd, sim.t if stage == "placed" else None, detail,
                        {n: q for n, (_, q) in poses.items()})
            tried += 1
            ok = stage != "refused"
            feasible += ok
            manifest["scenarios"].append({
                "id": f"{suite}-{args.split}-{seed - 1}", "suite": suite, "split": args.split, "seed": seed - 1,
                "scope": scope, "bin": [r + 1, c + 1], "target": target, "task": task, "front": front,
                "items": {n: {"pos": np.round(p, 5).tolist(), "quat": np.round(q, 6).tolist()} for n, (p, q) in poses.items()},
                "feasible": ok, "expert": {"stage": stage, "reason": detail.get("reason"),
                                           "success": res["first_attempt_success"],
                                           "time_to_place_s": res["time_to_place_s"]}})
            out.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
            print(f"[scenarios] {suite} seed {seed - 1}: {'feasible' if ok else 'refused'} expert {stage} "
                  f"{'SUCCESS' if res['first_attempt_success'] else 'fail'} scope {json.dumps(scope)} "
                  f"[{feasible}/{args.per_suite} feasible, {tried} tried]", flush=True)
    print(f"[scenarios] done: {len(manifest['scenarios'])} scenes -> {out}", flush=True)


def episodes(ranges):
    """(seed, scope, varied, scenario or None) per episode: manifest scenes (--scenarios, feasible ones of --split), or
    seeds from --seed with values drawn from --ranges."""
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
    if args.mode == "policy":
        import socket

        sock = socket.create_connection((HOST, args.port), timeout=300)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        send_msg(sock, {"cmd": "info"})
        print(f"[eval] policy server: {recv_msg(sock)}", flush=True)
    out_dir = Path(args.record) if args.mode == "record" else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    wins, saved, attempts = 0, 0, 0
    tag = "eval" if args.mode == "policy" else "expert"
    ranges = parse_ranges(args.ranges)
    print(f"[sim] scene variation {MAP_VERSION}: {json.dumps(ranges)}", flush=True)
    for ep, (seed, scope, varied, sc) in enumerate(episodes(ranges)):
        if args.target_demos and saved >= args.target_demos:
            break
        t0 = time.time()
        sim.t, sim.frames, sim.tool_cmd = 0, None, 0.0
        sim.apply_scope(scope)
        sim.set_arm(HOME)
        if sc:
            r, c, placed = sim.place_scenario(sc)
            target = sc["target"]
            sim.settle(0.3)
        else:
            r, c, placed, target = sim.layout(np.random.default_rng(seed), scope["spatial"])
            sim.settle(0.6)
        quats0 = {n: sim.pose(n)[1] for n in placed}  # FC06 tilt: orientations after settling
        placed = {n: sim.pos(n) for n in placed}  # after settling
        if args.save_frames and ep == 0:
            sim.frames = Path(args.save_frames)
            sim.frames.mkdir(parents=True, exist_ok=True)
        task = sc["task"] if sc else task_text(target, r, c)
        t_cmd = sim.t
        stage, detail, ep_rec = run_skill(sim, r, c, placed, target, task, sock)
        trace_steps = detail.pop("_trace", None)
        t_place = sim.t if stage == "placed" else None
        vram_peak = None
        if sock is not None:
            try:
                send_msg(sock, {"cmd": "info"})
                vram_peak = recv_msg(sock).get("vram_peak_gib")
            except Exception:
                vram_peak = None
        rec = {"episode": ep, "seed": seed, "bin": [r + 1, c + 1], "items": list(placed), "target": target,
               "task": task, "scope": scope, "varied": varied, "map": MAP_VERSION,
               **({"scenario": sc["id"], "suite": sc["suite"], "split": sc["split"]} if sc else {}),
               **({"vram_peak_gib": vram_peak} if vram_peak is not None else {}),
               **score(sim, r, c, placed, target, stage, t_cmd, t_place, detail, quats0), **detail,
               "wall_s": round(time.time() - t0, 1)}
        if args.trace_dir and trace_steps is not None and sc:
            tdir = Path(args.trace_dir)
            tdir.mkdir(parents=True, exist_ok=True)
            (tdir / f"{sc['id']}.json").write_text(json.dumps({"scenario": sc["id"], "steps": trace_steps}), encoding="utf-8")
        wins += rec["first_attempt_success"]
        attempts += 1
        if out_dir and ep_rec and rec["first_attempt_success"]:
            save_episode(ep_rec, out_dir / f"episode_{seed:06d}.npz", task,
                         {"seed": seed, "bin": rec["bin"], "target": target, "items": list(placed), "scope": scope,
                          "varied": varied, "map": MAP_VERSION})
            saved += 1
        n_frames = len(ep_rec["state"]) if ep_rec else 0
        print(f"[{tag}] episode {ep} {('scenario ' + sc['id']) if sc else ('seed ' + str(seed))} bin {rec['bin']} "
              f"target {target!r}: {stage} {'SUCCESS' if rec['first_attempt_success'] else 'fail'} "
              f"{json.dumps({k: rec[k] for k in ('dragged', 'wrong_item', 'dropped', 'time_to_place_s')})} "
              f"{json.dumps(detail) if detail else ''} scope {json.dumps(scope)} [{wins}/{attempts}]"
              + (f" saved {saved} ({n_frames} frames)" if out_dir else ""), flush=True)
        if results:
            results.write(json.dumps(rec) + "\n")
            results.flush()
    print(f"[{tag}] done: {wins}/{attempts} successful" + (f", {saved} episodes saved" if out_dir else ""), flush=True)
    if sock:
        sock.close()
    sim.tl.stop()
    simulation_app.close()


if __name__ == "__main__":
    main()
