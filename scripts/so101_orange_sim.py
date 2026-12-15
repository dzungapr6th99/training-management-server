"""SO-101 "pick the oranges" policy test in Isaac Sim 6, mirroring LeIsaac's LeIsaac-SO101-PickOrange-v0 task.

The training data (LightwheelAI/leisaac-pick-orange, -mimic-v0) was recorded in that task, so this test rebuilds the
same scene from LeIsaac's own files and settings (LeIsaac, Apache-2.0, github.com/LightwheelAI/leisaac):
  - scene: kitchen_with_orange/scene.usd (release v0.1.0), robot: so101_follower.usd (release v0.1.0)
  - robot base at (2.2, -0.61, 0.89), yawed 180 deg, fixed root, self-collision on, solver iterations 4/4
  - joint drives: stiffness 17.8 N*m/rad, damping 0.6, effort 10 N*m, velocity 10 rad/s; gripper effort limit set
    from the nearest object's mass (mass / 0.15), as LeIsaac does while recording
  - physics 60 Hz, one policy action per physics step (decimation 1), cameras 640x480 (front on the base, wrist on
    the gripper; LeIsaac offsets, ROS convention), dome light 3000
  - per episode (--profile current, default): oranges and plate shifted uniformly by +-3 cm in x/y, front camera
    (0.6 m above the base) by +-2.5 cm / +-2.5 deg; (--profile v0.1): camera 0.5 m and fixed, objects +-5 cm
  - arm starts at the teleop dataset's first-frame pose (mean over its 60 episodes, plus noise); --start zero uses
    LeIsaac's all-zero init instead, where the -mimic episodes start
  The current-source camera was checked against the dataset: matching each episode's first frame to rendered camera
  poses puts the camera near 0.6 m and varying per episode, as the current source does; v0.1.0's fixed 0.5 m does not fit
  - success (LeIsaac task_done): all three oranges within +-10 cm (x, y) and +-7 cm (z) of the plate, and the arm
    back in its rest pose (within 30 deg of pan 0, lift -100, elbow 90, wrist flex 50, roll 0, gripper -10)
  - episode length 25 s
State and actions use LeRobot's SO-101 units (-100..100, gripper 0..100), converted to and from joint radians with
LeIsaac's joint/motor limits.

Policy over wire.py (policy_server.py, run with the training python):
  python.bat so101_orange_sim.py --headless --port 5555 --episodes 10 --seed 100000 --results-json out.jsonl \
      --assets F:/hfdl/leisaac_assets
One JSON line per episode in --results-json.
"""
import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--port", type=int, default=0)
parser.add_argument("--episodes", type=int, default=10)
parser.add_argument("--seed", type=int, default=100000, help="episode i uses seed + i")
parser.add_argument("--results-json", default="")
parser.add_argument("--assets", default=os.environ.get("LEISAAC_ASSETS", ""),
                    help="folder with robots/so101_follower.usd and scenes/kitchen_with_orange/scene.usd")
parser.add_argument("--episode-seconds", type=float, default=25.0)
parser.add_argument("--exec-steps", type=int, default=16, help="actions executed per policy chunk (LeIsaac: 16)")
parser.add_argument("--no-randomize", action="store_true", help="debug: LeIsaac's default layout, no shifts")
parser.add_argument("--profile", choices=["v0.1", "current"], default="current",
                    help="LeIsaac task settings: current = later source, which the LightwheelAI pick-orange data matches "
                         "(front camera 0.6 m, objects +-3 cm, camera +-2.5 cm / +-2.5 deg); v0.1 = release v0.1.0 "
                         "(camera 0.5 m above the base and fixed, objects +-5 cm)")
parser.add_argument(
    "--start",
    choices=["teleop", "zero"],
    default="teleop",
    help="arm pose at episode start: teleop = first-frame pose of the LightwheelAI teleop episodes (arm raised); "
    "zero = LeIsaac's all-zero init, where the -mimic episodes start",
)
parser.add_argument("--save-frames", default="", help="debug: save camera frames of the first episode here")
parser.add_argument("--replay", nargs="*", default=[],
                    help="debug: .npz files (action, state from a recorded episode) replayed open loop, no policy")
parser.add_argument("--task", default="Pick three oranges and put them into the plate, then reset the arm to rest state.")
args, _ = parser.parse_known_args()
sys.stdout.reconfigure(line_buffering=True)

ASSETS = Path(args.assets)
ROBOT_USD = ASSETS / "robots" / "so101_follower.usd"
SCENE_USD = ASSETS / "scenes" / "kitchen_with_orange" / "scene.usd"
for f in (ROBOT_USD, SCENE_USD):
    if not f.is_file():
        sys.exit(f"missing {f}: download LeIsaac release v0.1.0 assets (so101_follower.usd, kitchen_with_orange.zip)")

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": args.headless, "width": 1280, "height": 720})

import carb  # noqa: E402
import isaacsim.core.experimental.utils.stage as stage_utils  # noqa: E402
import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.experimental.prims import Articulation, RigidPrim, XformPrim  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera  # noqa: E402
from pxr import Gf, PhysxSchema, UsdGeom, UsdLux, UsdPhysics  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from wire import HOST, recv_msg, send_msg  # noqa: E402

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
JOINT_LIMITS_DEG = {"shoulder_pan": (-110.0, 110.0), "shoulder_lift": (-100.0, 100.0), "elbow_flex": (-100.0, 90.0),
                    "wrist_flex": (-95.0, 95.0), "wrist_roll": (-160.0, 160.0), "gripper": (-10.0, 100.0)}
MOTOR_LIMITS = {n: (-100.0, 100.0) for n in JOINTS} | {"gripper": (0.0, 100.0)}
REST_DEG = {"shoulder_pan": 0.0, "shoulder_lift": -100.0, "elbow_flex": 90.0, "wrist_flex": 50.0, "wrist_roll": 0.0,
            "gripper": -10.0}
REST_TOL_DEG = 30.0
# Arm pose at the first recorded frame of the LightwheelAI pick-orange episodes (LeRobot units, mean and std over 60
# episodes): teleop starts with the arm raised, not at LeIsaac's all-zero init, so episodes start from this pose.
START_MOTOR = np.array([-11.8, -45.6, 53.2, 49.7, 1.8, 9.1])
START_STD = np.array([5.9, 11.6, 11.5, 1.1, 4.9, 6.4])
ROBOT_POS, ROBOT_QUAT = (2.2, -0.61, 0.89), (0.0, 0.0, 0.0, 1.0)  # wxyz
KP, KD, EFFORT, VEL = 17.8, 0.60, 10.0, 10.0
PHYSICS_HZ = 60.0
W, H = 640, 480
OBJECTS = ["Orange001", "Orange002", "Orange003", "Plate"]
ORANGES = OBJECTS[:3]
# LeIsaac TiledCameraCfg offsets (ROS convention, wxyz), parent link, focal length, horizontal aperture
OBJ_RANGE = 0.05 if args.profile == "v0.1" else 0.03  # metres, uniform in x and y per object
CAMERAS = {
    "front": ("base", (0.0, -0.5, 0.5 if args.profile == "v0.1" else 0.6), (0.1650476, -0.9862856, 0.0, 0.0), 28.7, 38.11),
    "wrist": ("gripper", (-0.001, 0.1, -0.04), (-0.404379, -0.912179, -0.0451242, 0.0486914), 36.5, 36.83),
}
SUCCESS_XY, SUCCESS_Z = 0.10, 0.07


def to_motor(rad):
    """Joint radians (JOINTS order) -> LeRobot SO-101 units."""
    out = np.zeros(len(JOINTS), np.float32)
    for i, n in enumerate(JOINTS):
        (j0, j1), (m0, m1) = JOINT_LIMITS_DEG[n], MOTOR_LIMITS[n]
        out[i] = (np.degrees(rad[i]) - j0) / (j1 - j0) * (m1 - m0) + m0
    return out


def to_rad(motor):
    out = np.zeros(len(JOINTS))
    for i, n in enumerate(JOINTS):
        (j0, j1), (m0, m1) = JOINT_LIMITS_DEG[n], MOTOR_LIMITS[n]
        out[i] = np.radians((motor[i] - m0) / (m1 - m0) * (j1 - j0) + j0)
    return out


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def euler_xyz_quat(r, p, y):
    """Isaac Lab quat_from_euler_xyz (intrinsic... applied as Rz*Ry*Rx), wxyz."""
    cr, sr, cp, sp, cy, sy = np.cos(r / 2), np.sin(r / 2), np.cos(p / 2), np.sin(p / 2), np.cos(y / 2), np.sin(y / 2)
    return np.array([cy * cr * cp + sy * sr * sp, cy * sr * cp - sy * cr * sp, cy * cr * sp + sy * sr * cp,
                     sy * cr * cp - cy * sr * sp])


ROS_TO_USD_CAM = np.array([0.0, 1.0, 0.0, 0.0])  # rotate 180 deg about x: ROS optical (+z fwd, +y down) -> USD camera
# The base link is welded to the world, so the front camera lives in the world at base pose * LeIsaac offset (a camera
# parented to the fixed base rendered black in Isaac Sim 6); the wrist camera rides on the gripper link.
WORLD_CAMS = {"front"}


def qrot(q, v):
    """Rotate vector v by quaternion q (wxyz)."""
    return qmul(qmul(q, np.r_[0.0, v]), q * np.array([1, -1, -1, -1]))[1:]


def cam_pose(name, pos, q_ros):
    """Camera prim path and its pose (local to the parent prim; /World for world cameras), USD camera convention."""
    link = CAMERAS[name][0]
    q = qmul(np.asarray(q_ros, float), ROS_TO_USD_CAM)
    if name in WORLD_CAMS:
        base_q = np.asarray(ROBOT_QUAT, float)
        return f"/World/{name}_camera", np.asarray(ROBOT_POS) + qrot(base_q, np.asarray(pos, float)), qmul(base_q, q)
    return f"/World/Robot/{link}/{name}_camera", np.asarray(pos, float), q


class Sim:
    def __init__(self):
        stage_utils.create_new_stage()
        SimulationManager.set_physics_dt(1.0 / PHYSICS_HZ)
        s = carb.settings.get_settings()
        s.set("/rtx/translucency/enabled", True)
        self.stage = stage = omni.usd.get_context().get_stage()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        stage_utils.add_reference_to_stage(usd_path=SCENE_USD.as_posix(), path="/World/Scene")
        stage_utils.add_reference_to_stage(usd_path=ROBOT_USD.as_posix(), path="/World/Robot")
        dome = UsdLux.DomeLight.Define(stage, "/World/Light")
        dome.CreateIntensityAttr(3000.0)
        dome.CreateColorAttr(Gf.Vec3f(0.75, 0.75, 0.75))
        XformPrim("/World/Robot").set_world_poses(positions=np.array([ROBOT_POS]), orientations=np.array([ROBOT_QUAT]))
        self._fix_root(stage)
        self._physx(stage)
        self.cams, self.front_local, self.missing = {}, None, {}
        for name, (_link, pos, q_ros, focal, hap) in CAMERAS.items():
            self.cams[name] = self._camera(*cam_pose(name, pos, q_ros), focal, hap)
        self.objs = {k: RigidPrim(f"/World/Scene/{k}/{k}") for k in OBJECTS}
        self.masses = {}
        for k in OBJECTS:
            m = UsdPhysics.MassAPI(stage.GetPrimAtPath(f"/World/Scene/{k}/{k}")).GetMassAttr().Get()
            self.masses[k] = float(m or 0.15)
        self.tl = omni.timeline.get_timeline_interface()
        self.tl.play()
        simulation_app.update()
        self.art = Articulation("/World/Robot")
        dof = list(self.art.dof_names)
        self.order = [dof.index(n) for n in JOINTS]
        self.ndof = len(dof)
        self.grip_i = dof.index("gripper")
        n = self.ndof
        self.art.set_dof_gains(np.full((1, n), KP, np.float32), np.full((1, n), KD, np.float32))
        self.art.set_dof_max_efforts(np.full((1, n), EFFORT, np.float32))
        self.art.set_dof_max_velocities(np.full((1, n), VEL, np.float32))
        self.effort = np.full((1, n), EFFORT, np.float32)
        self.home = {k: tuple(a.numpy()[0].astype(np.float64) for a in self.objs[k].get_world_poses()) for k in OBJECTS}
        self.link_gripper = XformPrim("/World/Robot/gripper")
        print(f"[sim] dofs {dof} -> order {self.order}; objects {self.masses}")
        for path, xf in self.cam_xf.items():
            p, q = (v.numpy()[0].round(3).tolist() for v in xf.get_world_poses())
            print(f"[sim] camera {path} world pos {p} quat {q}")
        p = XformPrim("/World/Robot/base").get_world_poses()[0].numpy()[0].round(3).tolist()
        print(f"[sim] base link world pos {p}")

    @staticmethod
    def _fix_root(stage):
        """Isaac Lab fix_root_link: a fixed joint from the world to the base link (PhysX's createJoint, frames from the
        current poses), and the articulation root moved from the base to the robot prim so PhysX treats it as a fixed
        base. A hand-built FixedJoint under /World/Robot did not hold: the base slid and tipped over at reset."""
        from omni.physx.scripts import utils as physx_utils

        base = stage.GetPrimAtPath("/World/Robot/base")
        physx_utils.createJoint(stage=stage, joint_type="Fixed", from_prim=None, to_prim=base)
        root = stage.GetPrimAtPath("/World/Robot")
        UsdPhysics.ArticulationRootAPI.Apply(root)
        PhysxSchema.PhysxArticulationAPI.Apply(root)
        base.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        if base.HasAPI(PhysxSchema.PhysxArticulationAPI):
            base.RemoveAPI(PhysxSchema.PhysxArticulationAPI)

    @staticmethod
    def _physx(stage):
        root = stage.GetPrimAtPath("/World/Robot")
        pa = PhysxSchema.PhysxArticulationAPI.Apply(root)
        pa.CreateEnabledSelfCollisionsAttr(True)
        pa.CreateSolverPositionIterationCountAttr(4)
        pa.CreateSolverVelocityIterationCountAttr(4)
        scene = next((p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)), None)
        if scene is None:
            scene = UsdPhysics.Scene.Define(stage, "/World/physicsScene").GetPrim()
        ps = PhysxSchema.PhysxSceneAPI.Apply(scene)
        ps.CreateBounceThresholdAttr(0.01)
        ps.CreateFrictionCorrelationDistanceAttr(0.00625)
        UsdPhysics.Scene(scene).CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
        UsdPhysics.Scene(scene).CreateGravityMagnitudeAttr(9.81)

    def _camera(self, path, pos, q, focal, hap):
        cam = RtxCamera(path, translations=np.array([pos], float), orientations=np.array([q]))  # local to the parent
        c = UsdGeom.Camera(self.stage.GetPrimAtPath(path))
        c.GetFocalLengthAttr().Set(float(focal))
        c.GetHorizontalApertureAttr().Set(float(hap))  # vertical: square pixels (CameraSensor), as Isaac Lab
        c.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 50.0))
        self.cam_xf = getattr(self, "cam_xf", {}) | {path: XformPrim(path)}
        return CameraSensor(cam, resolution=(H, W), annotators=["rgb"])  # (height, width)

    def _place_cam(self, name, pos, q_ros):
        path, pos, q = cam_pose(name, pos, q_ros)
        self.cam_xf[path].set_local_poses(translations=np.array([pos], float), orientations=np.array([q]))

    # ---------------------------------------------------------------------------------------------- episode
    def reset(self, rng):
        start = START_MOTOR if args.no_randomize else START_MOTOR + np.clip(rng.normal(0, 1, 6), -1, 1) * START_STD * 0.5
        full = np.zeros(self.ndof)
        if args.start == "teleop":
            full[self.order] = to_rad(start)
        self.art.set_dof_positions(full)
        self.art.set_dof_velocities(np.zeros_like(full))
        self.art.set_dof_position_targets(full)
        for k in OBJECTS:
            p, q = self.home[k]
            r = OBJ_RANGE
            d = np.zeros(3) if args.no_randomize else np.array([rng.uniform(-r, r), rng.uniform(-r, r), 0])
            self.objs[k].set_world_poses(positions=np.array([p + d]), orientations=np.array([q]))
            self.objs[k].set_velocities(np.zeros((1, 3)), np.zeros((1, 3)))
        _link, pos, q_ros, _, _ = CAMERAS["front"]
        if not args.no_randomize and args.profile == "current":
            dp = rng.uniform(-0.025, 0.025, 3)
            r, p_, y = rng.uniform(-2.5, 2.5, 3) * np.pi / 180
            pos, q_ros = tuple(np.asarray(pos) + dp), qmul(np.asarray(q_ros), euler_xyz_quat(r, p_, y))
            self._place_cam("front", pos, q_ros)
        self.effort[:] = EFFORT
        self.art.set_dof_max_efforts(self.effort)
        for _ in range(2):  # renderer catches up with the new layout (physics barely moves in 2 steps)
            simulation_app.update()

    def set_joints(self, motor):
        full = np.zeros(self.ndof)
        full[self.order] = to_rad(motor)
        self.art.set_dof_positions(full)
        self.art.set_dof_position_targets(full)
        for _ in range(2):
            simulation_app.update()

    def joints(self):
        return self.art.get_dof_positions().numpy()[0][self.order].astype(np.float64)

    def state(self):
        return to_motor(self.joints())

    def grab(self):
        out = []
        for n in ("front", "wrist"):
            d, _ = self.cams[n].get_data("rgb")
            if d is None:
                self.missing[n] = self.missing.get(n, 0) + 1
                if self.missing[n] in (1, 10, 100, 1000):
                    print(f"[sim] warning: camera {n} returned no image ({self.missing[n]}x); sending black")
            img = np.zeros((H, W, 3), np.uint8) if d is None else d.numpy()[..., :3]
            out.append(np.ascontiguousarray(img.astype(np.uint8)))
        return out

    def obj_pos(self, k):
        return self.objs[k].get_world_poses()[0].numpy()[0].astype(np.float64)

    def gripper_effort(self):
        """LeIsaac write_gripper_effort_limit_sim: gripper effort = mass of the nearest object / 0.15."""
        g = self.link_gripper.get_world_poses()[0].numpy()[0]
        k = min(OBJECTS, key=lambda o: np.linalg.norm(self.obj_pos(o) - g))
        target = self.masses[k] / 0.15
        if abs(target - self.effort[0, self.grip_i]) > 0.1:
            self.effort[0, self.grip_i] = target
            self.art.set_dof_max_efforts(self.effort)

    def step(self, motor_action):
        full = np.zeros(self.ndof)
        full[self.order] = to_rad(motor_action)
        self.gripper_effort()
        self.art.set_dof_position_targets(full)
        simulation_app.update()

    def check(self):
        plate = self.obj_pos("Plate")
        in_plate = {}
        for k in ORANGES:
            d = self.obj_pos(k) - plate
            in_plate[k] = bool(abs(d[0]) < SUCCESS_XY and abs(d[1]) < SUCCESS_XY and abs(d[2]) < SUCCESS_Z)
        deg = np.degrees(self.joints())
        rest = bool(all(abs(deg[i] - REST_DEG[n]) < REST_TOL_DEG for i, n in enumerate(JOINTS)))
        return all(in_plate.values()) and rest, {"oranges_in_plate": int(sum(in_plate.values())), "rest_pose": rest}


def replay(sim):
    """Open-loop replay of recorded actions: checks units, drives and grasping without any policy."""
    for i, f in enumerate(args.replay):
        rec = np.load(f)
        acts, states = rec["action"].astype(np.float64), rec["state"].astype(np.float64)
        sim.reset(np.random.default_rng(args.seed + i))
        sim.set_joints(states[0])
        got, best = [], 0
        z0 = {k: sim.obj_pos(k)[2] for k in ORANGES}
        lift = dict.fromkeys(ORANGES, 0.0)
        for a in acts:
            got.append(sim.state())
            for k in ORANGES:
                lift[k] = max(lift[k], sim.obj_pos(k)[2] - z0[k])
            sim.step(a)
            ok, chk = sim.check()
            best = max(best, chk["oranges_in_plate"])
        err = np.abs(np.array(got) - states).mean(0).round(1).tolist()
        lag = np.abs(np.array(got) - acts).mean(0).round(1).tolist()
        print(f"[replay] {Path(f).name}: {len(acts)} steps, best {best}/3 oranges, final {json.dumps(chk)}; "
              f"max lift (cm) {[round(100 * v, 1) for v in lift.values()]}; "
              f"mean |sim state - recorded state| {err}; mean |sim state - action| {lag}")


def main():
    sim = Sim()
    if args.replay:
        replay(sim)
        sim.tl.stop()
        simulation_app.close()
        return
    sock = socket.create_connection((HOST, args.port), timeout=300)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    send_msg(sock, {"cmd": "info"})
    print(f"[eval] policy server: {recv_msg(sock)}")
    results = open(args.results_json, "a", encoding="utf-8") if args.results_json else None
    steps = int(round(args.episode_seconds * PHYSICS_HZ))
    wins = 0
    for ep in range(args.episodes):
        seed = args.seed + ep
        rng = np.random.default_rng(seed)
        t0 = time.time()
        sim.reset(rng)
        send_msg(sock, {"cmd": "reset", "seed": seed})
        recv_msg(sock)
        step, ok, chk, infer_ms, best = 0, False, {}, [], 0
        frames = Path(args.save_frames) if args.save_frames and ep == 0 else None
        if frames:
            frames.mkdir(parents=True, exist_ok=True)
        while step < steps and not ok and simulation_app.is_running():
            t = time.perf_counter()
            send_msg(sock, {"cmd": "infer", "state": sim.state(), "images": sim.grab(), "cam_names": ["front", "wrist"],
                            "task": args.task, "exec_steps": args.exec_steps})
            chunk = np.asarray(recv_msg(sock)["actions"], np.float64)
            infer_ms.append(1000 * (time.perf_counter() - t))
            for a in chunk[: args.exec_steps]:
                sim.step(a)
                step += 1
                if frames and step % 30 == 0:
                    from PIL import Image
                    Image.fromarray(np.concatenate(sim.grab(), 1)).save(frames / f"f{step:04d}.jpg")
                ok, chk = sim.check()  # LeIsaac ends the episode as soon as task_done is true
                best = max(best, chk["oranges_in_plate"])
                if ok or step >= steps:
                    break
        wins += ok
        rec = {"episode": ep, "seed": seed, "success": bool(ok), "steps": step, "seconds": round(time.time() - t0, 1),
               "max_oranges_in_plate": best, **chk, "exec_steps": args.exec_steps,
               "episode_seconds": args.episode_seconds, "n_infer": len(infer_ms),
               "infer_ms_mean": round(float(np.mean(infer_ms)), 1) if infer_ms else None}
        print(f"[eval] episode {ep} seed {seed}: {'SUCCESS' if ok else 'fail'} {json.dumps(chk)} best {best}/3 "
              f"({rec['seconds']}s) [{wins}/{ep + 1}]")
        if results:
            results.write(json.dumps(rec) + "\n")
            results.flush()
    print(f"[eval] done: {wins}/{args.episodes} successful")
    sock.close()
    sim.tl.stop()
    simulation_app.close()


if __name__ == "__main__":
    main()
