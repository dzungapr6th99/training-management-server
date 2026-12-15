"""Fast MuJoCo copy of the shop for trying the TwinBelt expert (twinbelt_expert.py) before Isaac Sim. No cameras, no data recording.

  .venv-mujoco\\Scripts\\python.exe twinbelt_mujoco.py --seeds 100-119              run seeds, print a table
  ... --seeds 101 --frames DIR                                                    also save pictures
  ... --seeds 101 --view                                                          watch in the MuJoCo window
Same URDF, drives, layout, item sizes and success limits as twinbelt_shop_sim.py (the layout functions are read from shop2_sim.py).
Items are plain cylinders / boxes. A pass here is not a pass in Isaac Sim: confirm there.
"""
import argparse
import ast
import hashlib
import itertools
import json
import os
import sys
import tempfile
import time
import types
import xml.etree.ElementTree as ET
from pathlib import Path

import twinbelt_plan as TP  # sets STUDIO_DUAL_EMBODIMENT / STUDIO_HAND_SYNERGY

for k_, v_ in {"SHOP2_YAKULT_TRIPOD": "1", "SHOP2_TRIPOD_KEYS": "yakult,brown_coffee", "SHOP2_SNACK_GRASP": "4m", "SHOP2_PROMPT": "loc"}.items():
    os.environ.setdefault(k_, v_)

import dual_orca_kin as K  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import twinbelt_expert as X  # noqa: E402
from embodiment import Embodiment  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", default="100-104")
ap.add_argument("--target", default="")
ap.add_argument("--bay", default="bay150", help="layout file tag (cabinet150: two open cabinets); empty: the old 1.30 m shop")
ap.add_argument("--counter-top", type=float, default=1.10)
ap.add_argument("--frames", default="")
ap.add_argument("--view", action="store_true")
ap.add_argument("--results-json", default="")
args = ap.parse_args()
args.layout, args.record, args.depth_memory, args.scene_labels = "half", "", False, False
sys.stdout.reconfigure(line_buffering=True)

HERE = Path(__file__).resolve().parent
PROPS = TP.ROOT / "robot-resource/grocery_props"
LAYOUT = json.loads((PROPS / f"grocery_shop_layout{'_' + args.bay if args.bay else ''}.json").read_text(encoding="utf-8"))
TOP, HZ = args.counter_top, 25
BAY_HALF = LAYOUT["bay_m"] / 2
SIDES, NCH = K.SIDES, K.N_CHAIN
BLK = NCH + 1
E, KIN = Embodiment(), K.Kin()
K.DOWN_PITCH = np.radians(20.0)          # as shop2_sim
NAMES = E.action_space("joint_full")
PAN, TILT = "head_camera_pan_joint", "head_camera_tilt_joint"
ALL = NAMES + [PAN, TILT]
idx = {n: i for i, n in enumerate(ALL)}
HOME = dict(zip(NAMES, E.home(NAMES)))
lo_all, hi_all = E.lower_upper(NAMES)
KEEP_FAILS = ""
PARK_X, PARK_Z = 3.0, -2.0
P = types.SimpleNamespace(V_ARM=np.array([1.0] * K.N_ARM + [1.5]))   # rad/s, as dual_orca_pick_plan for a U8 arm

# ---- layout, item table, hand shapes and limits straight from shop2_sim.py, so both simulators use the same ones ----
WANT = {"TYPES", "BUILD_CENTERS", "SLOT_NAMES", "SLOT_C", "SLOT_WING", "ROW_SLOTS", "ROW_Y", "HALF_GAP", "ITEM_KEY", "STAND",
        "RAND_PAD", "RAND_GAP", "RAND_REACH", "RAND_REACH_X", "SNACK_THUMB", "SNACK_MCP", "SNACK_W_HEADING", "TRIPOD_SPREAD", "TRIPOD_THUMB_ABD",
        "TRIPOD_SHIFT", "TRIPOD_KEYS", "YAKULT_TRIPOD", "PLACE_OK_M", "OTHERS_OK_M", "PROMPT_STYLE", "PLAN_MEASURED_TILT_MAX", "OFF_BASE", "REACH_SIDES",
        "REACH_TARGETS", "item_radius", "shuffle_layout", "rand_zones", "item_state", "a14", "syn_to_full", "_rot2", "quat_yaw", "tilt_deg", "zone_task",
        "aim_item", "stage_mark"}
tree_ = ast.parse((HERE / "shop2_sim.py").read_text(encoding="utf-8"))
ITEM_PATHS = [0] * 48
for node in tree_.body:
    name = node.name if isinstance(node, ast.FunctionDef) else node.targets[0].id if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) else None
    if name in WANT or (isinstance(node, ast.Assign) and "SNACK_THUMB[" in ast.unparse(node.targets[0])):
        exec(compile(ast.Module([node], []), "shop2_sim.py", "exec"), globals())
        WANT.discard(name)
assert not WANT, f"not found in shop2_sim.py: {WANT}"


BOTTLE = ((0.0, 0.032), (0.111, 0.032), (0.138, 0.030), (0.156, 0.023), (0.178, 0.0152), (0.194, 0.0152))   # z, radius (m) of water_bottle.usdc


def build_model():
    """MJCF of the URDF (collision meshes as hulls) + counter + 48 items."""
    urdf = ET.parse(str(K.DUAL_URDF)).getroot()
    base = Path(K.DUAL_URDF).parent
    links = {ln.get("name"): ln for ln in urdf.findall("link")}
    kids = {}
    for j in urdf.findall("joint"):
        kids.setdefault(j.find("parent").get("link"), []).append(j)
    root = (set(links) - {j.find("child").get("link") for j in urdf.findall("joint")}).pop()
    mj = ET.Element("mujoco")
    ET.SubElement(mj, "compiler", angle="radian", inertiafromgeom="false", balanceinertia="true", boundmass="0.001", boundinertia="1e-6")
    opt = ET.SubElement(mj, "option", timestep="0.002", integrator="implicitfast", cone="elliptic", impratio="10", iterations="50")
    ET.SubElement(opt, "flag", multiccd="enable")          # several contact points under an item; with one the cans crept 3 mm/s over the counter
    ET.SubElement(mj, "size", memory="200M")
    vis = ET.SubElement(mj, "visual")
    ET.SubElement(vis, "global", offwidth="960", offheight="720")
    ET.SubElement(vis, "headlight", ambient="0.4 0.4 0.4", diffuse="0.6 0.6 0.6")
    asset, world, act = ET.SubElement(mj, "asset"), ET.SubElement(mj, "worldbody"), ET.SubElement(mj, "actuator")
    meshes = {}
    fmt = lambda a: " ".join(f"{v:.8g}" for v in np.ravel(a))  # noqa: E731

    def quat(R):
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
        return q

    def add_link(parent, name, T, joint):
        b = ET.SubElement(parent, "body", name=name, pos=fmt(T[:3, 3]), quat=fmt(quat(T[:3, :3])))
        if joint is not None and joint.get("type") in ("revolute", "continuous"):
            jn = joint.get("name")
            lim = E.limits[jn]
            arm, waist, wrist = "yellowarm_joint" in jn, jn == TP.WAIST, jn.endswith("_wrist")
            head = jn in (PAN, TILT)
            kp, kd, f = ((2000, 100, lim["effort"]) if arm else (X.WAIST_KP, X.WAIST_KD, lim["effort"]) if waist else (500, 30, 50) if head else
                         (X.WRIST_KP if wrist else 2.0, X.WRIST_KD if wrist else 0.1, E.overrides.get("hand_max_torque_nm", 1.0)))
            ET.SubElement(b, "joint", name=jn, axis=joint.find("axis").get("xyz"), range=f"{lim['lower']} {lim['upper']}", limited="true",
                          armature="0.001" if not (arm or waist) else "0.05")
            ET.SubElement(act, "general", name=jn, joint=jn, gaintype="fixed", biastype="affine", gainprm=f"{kp}", biasprm=f"0 {-kp} {-kd}",
                          forcerange=f"{-f} {f}", forcelimited="true")
        ln = links[name]
        ine = ln.find("inertial")
        if ine is not None:
            To = K._T(ine.find("origin"))
            i = {k: float(v) for k, v in ine.find("inertia").attrib.items()}
            R = To[:3, :3]
            M = R @ np.array([[i["ixx"], i["ixy"], i["ixz"]], [i["ixy"], i["iyy"], i["iyz"]], [i["ixz"], i["iyz"], i["izz"]]]) @ R.T
            w = np.linalg.eigvalsh(M)
            M = M if w[0] > 1e-9 else np.eye(3) * 1e-6
            ET.SubElement(b, "inertial", pos=fmt(To[:3, 3]), mass=ine.find("mass").get("value"),
                          fullinertia=fmt([M[0, 0], M[1, 1], M[2, 2], M[0, 1], M[0, 2], M[1, 2]]))
        is_arm = name.startswith(("left_", "right_")) and not name.endswith(("link0", "link1"))
        bits = dict(contype="1", conaffinity="0") if is_arm else dict(contype="0", conaffinity="1" if not name.startswith(("left_", "right_")) else "0")
        rgba = "0.95 0.75 0.1 1" if "link" in name and is_arm else "0.92 0.92 0.9 1" if is_arm else "0.4 0.45 0.5 1"
        for c in ln.findall("collision"):
            Tc, g = K._T(c.find("origin")), c.find("geometry")[0]
            at = dict(pos=fmt(Tc[:3, 3]), quat=fmt(quat(Tc[:3, :3])), rgba=rgba, friction="1 0.01 0.0005", condim="4", **bits)
            if g.tag == "mesh":
                key = (g.get("filename"), g.get("scale", "1 1 1"))
                if key not in meshes:
                    meshes[key] = f"m{len(meshes)}"
                    ET.SubElement(asset, "mesh", name=meshes[key], file=str(base / key[0]), scale=key[1])
                ET.SubElement(b, "geom", type="mesh", mesh=meshes[key], **at)
            elif g.tag == "box":
                ET.SubElement(b, "geom", type="box", size=fmt([float(v) / 2 for v in g.get("size").split()]), **at)
            elif g.tag == "cylinder":
                ET.SubElement(b, "geom", type="cylinder", size=f"{g.get('radius')} {float(g.get('length')) / 2}", **at)
            else:
                ET.SubElement(b, "geom", type="sphere", size=g.get("radius"), **at)
        for j in kids.get(name, []):
            add_link(b, j.find("child").get("link"), K._T(j.find("origin")), j)

    T0 = np.eye(4)
    T0[:2, 3] = STAND
    add_link(world, root, T0, None)
    ET.SubElement(world, "geom", type="plane", size="3 3 0.1", rgba="0.75 0.76 0.78 1", contype="0", conaffinity="3")
    slabs = [(*b, TOP - 0.12, TOP) for b in TP.shop_boxes((0, 0), BAY_HALF)]
    if LAYOUT.get("cabinet"):
        slabs = [slabs[2], *(b[1:] for b in X.CAB.boxes(BAY_HALF))]
    for x0, x1, y0, y1, z0, z1 in slabs:
        ET.SubElement(world, "geom", type="box", pos=fmt([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2]), size=fmt([(x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2]),
                      rgba="0.65 0.42 0.25 1", contype="0", conaffinity="3")
    col = {"coca_cola": "0.8 0.1 0.1 1", "pepsi": "0.1 0.2 0.7 1", "snack_box": "0.75 0.25 0.15 1", "milk_carton": "0.6 0.85 0.95 1", "water_bottle": "0.6 0.8 0.95 1",
           "brown_coffee": "0.3 0.15 0.08 1", "yakult": "0.95 0.8 0.75 1", "lime_soda": "0.1 0.6 0.2 1"}
    for n, key in enumerate(ITEM_KEY):
        _, fp, h, m = TYPES[key]
        b = ET.SubElement(world, "body", name=f"item{n}", pos=f"{3 + 0.12 * (n % 12)} {0.12 * (n // 12)} -2")
        ET.SubElement(b, "freejoint", name=f"item{n}")
        geo = dict(type="cylinder", size=f"{fp[0] / 2} {h / 2}") if fp[0] == fp[1] else dict(type="box", size=f"{fp[0] / 2} {fp[1] / 2} {h / 2}")
        ix = m * (fp[0] ** 2 / 12 + h * h / 12)
        ET.SubElement(b, "inertial", pos=f"0 0 {h / 2}", mass=str(m), diaginertia=f"{ix} {ix} {m * (fp[0] ** 2 + fp[1] ** 2) / 12}")
        at = dict(rgba=col[key], friction="1 0.01 0.0005", condim="4", contype="2", conaffinity="3")
        if key == "water_bottle":                      # body, shoulder cone, neck: its real profile matters, the hand holds it by the cap
            for i in range(len(BOTTLE) - 1):
                if f"bottle{i}" not in meshes.values():
                    meshes["bottle", i] = f"bottle{i}"
                    a_ = np.linspace(0, 2 * np.pi, 32, endpoint=False)
                    v = np.concatenate([np.c_[r * np.cos(a_), r * np.sin(a_), np.full(32, z)] for z, r in BOTTLE[i:i + 2]])
                    ET.SubElement(asset, "mesh", name=f"bottle{i}", vertex=fmt(v.ravel()))
                ET.SubElement(b, "geom", name=f"item{n}_{i}", type="mesh", mesh=f"bottle{i}", **at)
            continue
        ET.SubElement(b, "geom", name=f"item{n}", pos=f"0 0 {h / 2}", **at, **geo)
    ET.SubElement(world, "camera", name="front", pos="0 2.3 2.3", xyaxes="-1 0 0 0 -0.45 0.89")
    return mujoco.MjModel.from_xml_string(ET.tostring(mj, encoding="unicode"))


M = build_model()
D = mujoco.MjData(M)
aid = np.array([M.actuator(n).id for n in ALL])
qad = np.array([M.joint(n).qposadr[0] for n in ALL])
iqa = np.array([M.joint(f"item{n}").qposadr[0] for n in range(len(ITEM_KEY))])
iva = np.array([M.joint(f"item{n}").dofadr[0] for n in range(len(ITEM_KEY))])
ibody = np.array([M.body(f"item{n}").id for n in range(len(ITEM_KEY))])
igeom = [np.flatnonzero(M.geom_bodyid == b) for b in ibody]
SUB = int(round(1.0 / HZ / M.opt.timestep))
tgt = np.array([HOME.get(n, 0.0) for n in ALL])
YAW, YAW_WANT, REC = [0.0], [0.0], {"on": False}
tray_prim = types.SimpleNamespace(set_world_poses=lambda **k: None)
VIEW = REN = None
FR, NEXT = [0], [0.0]


def q_full():
    return D.qpos[qad].copy()


def read_xyz():
    q = D.qpos[iqa[:, None] + np.arange(7)]
    return q[:, :3].copy(), q[:, 3:].copy()


item_positions = read_xyz


def set_items(pos, yaw):
    for n in range(len(pos)):
        D.qpos[iqa[n]:iqa[n] + 7] = [*pos[n], np.cos(yaw[n] / 2), 0, 0, np.sin(yaw[n] / 2)]
        D.qvel[iva[n]:iva[n] + 6] = 0
        here = pos[n][2] > 0
        M.geom_contype[igeom[n]], M.geom_conaffinity[igeom[n]] = (2, 3) if here else (0, 0)
        M.body_contype[ibody[n]], M.body_conaffinity[ibody[n]] = (2, 3) if here else (0, 0)
        M.body_gravcomp[ibody[n]] = 0.0 if here else 1.0


def place_robot(xy):
    pass


def send(q, teleport=False):
    if teleport:
        D.qpos[qad] = q
        D.qvel[:] = 0
    D.ctrl[aid] = q


def update():
    mujoco.mj_step(M, D, 4)


simulation_app = types.SimpleNamespace(update=update)


def aim_angles(point):
    d = np.asarray(point, float) - np.r_[STAND, 1.60]
    d[:2] = _rot2(-float(tgt[idx[TP.WAIST]])) @ d[:2]
    return float(np.clip(np.arctan2(-d[0], d[1]), -1.745, 1.745)), float(np.clip(np.arctan2(-d[2], np.hypot(d[0], d[1])), -0.26, 1.13))


def control_step(arm14=None, pan=None, tilt=None, **_):
    global tgt
    if arm14 is not None:
        tgt = syn_to_full(np.asarray(arm14, float), tgt)
    for nm, want, vmax in ((PAN, pan, 0.55), (TILT, tilt, 0.55), (TP.WAIST, YAW_WANT[0], 0.57)):
        if want is not None:
            tgt[idx[nm]] += float(np.clip(want - tgt[idx[nm]], -vmax / HZ, vmax / HZ))
    send(tgt)
    mujoco.mj_step(M, D, SUB)
    FR[0] += 1
    if VIEW is not None:
        if not VIEW.is_running():
            raise SystemExit("window closed")
        VIEW.sync()
        NEXT[0] = max(NEXT[0] + 1.0 / HZ, time.time() - 0.1)      # real time
        time.sleep(max(0.0, NEXT[0] - time.time()))


def load(names):
    """share of the force limit the named joints use now."""
    return {n.split("_", 1)[1].replace("yellowarm_", ""): f"{D.actuator_force[M.actuator(n).id]:+.1f}/{M.actuator(n).forcerange[1]:.0f}" for n in names}


def picture(name, focus):
    """outside view + a close view of `focus` (world point)."""
    global REN
    if not args.frames:
        return
    from PIL import Image

    if REN is None:
        os.makedirs(args.frames, exist_ok=True)
        REN = mujoco.Renderer(M, 720, 960)
    out = []
    side = -np.sign(focus[0]) if abs(focus[0]) > 0.2 else 1.0
    for look, dist, az, el in ((np.array([0, 0, 1.2]), 2.6, -90, -25), (np.asarray(focus), 0.55, 90 if side > 0 else 90, -15), (np.asarray(focus), 0.55, 0 if side > 0 else 180, -15)):
        cam = mujoco.MjvCamera()
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = look, dist, az, el
        REN.update_scene(D, cam)
        out.append(REN.render())
    Image.fromarray(np.concatenate(out, 1)).save(os.path.join(args.frames, name + ".png"))


def main():
    global VIEW
    cache = Path(tempfile.gettempdir()) / f"twinbelt_raise_{hashlib.md5((HERE / 'twinbelt_plan.py').read_bytes() + (HERE / 'twinbelt_cabinet.py').read_bytes() + args.bay.encode()).hexdigest()[:10]}.json"
    paths = {k: [np.array(q) for q in v] for k, v in json.loads(cache.read_text()).items()} if cache.exists() else None
    X.bind(sys.modules[__name__], paths)
    cache.write_text(json.dumps({k: [q.tolist() for q in v] for k, v in X.PLAN._raise.items()}))
    a, _, b = args.seeds.partition("-")
    if args.view:
        from mujoco import viewer

        VIEW = viewer.launch_passive(M, D, show_left_ui=False, show_right_ui=False)
        VIEW.cam.lookat[:], VIEW.cam.distance, VIEW.cam.azimuth, VIEW.cam.elevation = (0, 0, 1.1), 3.0, -110, -25
    rows = []
    for seed in itertools.count(int(a)) if args.view else range(int(a), int(b or a) + 1):      # --view: until the window is closed
        t0, f0 = time.time(), FR[0]
        mujoco.mj_resetData(M, D)
        _, info = X.safe_episode(seed)
        info.setdefault("ok", False)
        rows.append(info)
        print(f"[ep {seed}] {'OK  ' if info['ok'] else 'FAIL'} {info.get('target')} {info.get('side', '')}: {info.get('fail_reason', '')[:140]}  "
              f"({time.time() - t0:.0f} s for {(FR[0] - f0) / HZ:.0f} s of motion)", flush=True)
        if args.results_json:
            open(args.results_json, "a", encoding="utf-8").write(json.dumps(info) + "\n")
    run = [r for r in rows if "lift_cm" in r]
    print(f"[done] {sum(r['ok'] for r in rows)} OK / {len(run)} played / {len(rows)} seeds")
    for k in TYPES:
        r = [x for x in run if x["target"] == k]
        if r:
            print(f"  {k:13s} {sum(x['ok'] for x in r)}/{len(r)}  " + "; ".join(sorted({x['fail_reason'][:60] for x in r if not x['ok']})))


if __name__ == "__main__":
    sys.modules.setdefault("twinbelt_mujoco", sys.modules[__name__])
    main()
