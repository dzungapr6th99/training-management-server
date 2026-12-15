"""Convert expert episodes recorded by openarm_bimanual_sim.py / yellowarm_sim.py --expert --record DIR (*.npz) into a LeRobot v3
dataset (videos + parquet) that lerobot-train can use directly.

Run with the SmolVLA env:
  env\\python.exe scripts\\npz_to_lerobot.py --raw datasets\\raw\\openarm_cube_in_box_isaac
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from PIL import Image

from shop2_depth import depth_rgb  # shared with shop2_sim.py evaluation (same encoding at train and test time)


def state_names(n):
    if n == 9:  # OpenArm left arm: 7 joints + 2 finger joints
        return [f"joint{i}" for i in range(1, 8)] + ["finger_joint1", "finger_joint2"]
    if n == 16:  # humanoid: left YellowArm (7 joints + gripper opening), then the right one
        return [f"{s}_{j}" for s in ("left", "right") for j in [f"joint{i}" for i in range(1, 8)] + ["gripper"]]
    if n == 8:  # 7 joints + gripper opening (YellowArm)
        return [f"joint{i}" for i in range(1, 8)] + ["gripper"]
    return [f"s{i}" for i in range(n)]


def action_names(n):
    if n == 16:
        return [f"{s}_{j}_target" for s in ("left", "right") for j in [f"joint{i}" for i in range(1, 8)] + ["gripper"]]
    return [f"joint{i}_target" for i in range(1, 8)] + ["gripper_target"] if n == 8 else [f"a{i}" for i in range(n)]


def hold_trimmed(action, state, keep, action_eps=1e-4, state_eps=2e-3):
    """Frame indices without the middle of the holds: runs where neither the command nor the joints move (frame t is
    still when t -> t+1 changes no action by action_eps and no joint by state_eps rad). Each run keeps its first `keep`
    frames; a run that reaches the last frame (resting at the end) is kept whole."""
    T = len(action)
    still = np.zeros(T, bool)
    still[1:] = ((np.abs(np.diff(action, axis=0)).max(1) < action_eps)
                 & (np.abs(np.diff(state, axis=0)).max(1) < state_eps))
    out, t = [], 0
    while t < T:
        if not still[t]:
            out.append(t)
            t += 1
            continue
        end = t
        while end < T and still[end]:
            end += 1
        out.extend(range(t, end) if end == T else range(t, min(end, t + keep)))
        t = end
    return out


HANDS = ("left_hand", "right_hand")   # hand Astras of twinbelt_shop_sim.py
EXTRAS = ("depth", "hand_depth", "counter_map", "objects", "boxes", "perception", "foundationpose")
FP_FIELDS = ("valid", "x", "y", "z", "r00", "r10", "r20", "r01", "r11", "r21", "score")
PERC_FIELDS = ("x", "y", "z", "top_z", "width", "valid")
MAP_COLORS = np.array([[16, 16, 16], [100, 100, 100], [255, 145, 32]], np.uint8)  # = shop2_depth.CounterMemory.image()


def map_rgb(cells, size):
    rows = cells.shape[0] - 1 - np.arange(size) * cells.shape[0] // size
    cols = np.arange(size) * cells.shape[1] // size
    return MAP_COLORS[cells[np.ix_(rows, cols)]]


def object_rows(pose, types, type_names, target):
    """(48, 8) per item slot: x, y, z (robot root frame, m), cos yaw, sin yaw, in scene, is target, type index / 8."""
    w, x, y, z = pose[:, 3], pose[:, 4], pose[:, 5], pose[:, 6]
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    in_scene = (pose[:, 2] > -1.0).astype(np.float32)  # parked items stand ~3 m below the counter
    xyz = np.where(in_scene[:, None] > 0, pose[:, :3], 0.0)
    tid = np.array([type_names.index(t) for t in types], np.float32) / max(1, len(type_names))
    tgt = np.zeros(len(pose), np.float32)
    tgt[target] = 1.0
    return np.column_stack([xyz, np.cos(yaw) * in_scene, np.sin(yaw) * in_scene, in_scene, tgt, tid]).astype(np.float32)


def perception_rows(p, t, lag):
    """(slots, 6 + types) from the sidecar of shop2_perception.py --batch: the latest sampled frame whose result is
    ready at frame t (sampled at s, ready at s + lag); all zeros before the first one."""
    ready = np.nonzero(p["t"] + lag <= t)[0]
    n_types = p["types"].shape[2]
    if not len(ready):
        return np.zeros((p["xyz"].shape[1], len(PERC_FIELDS) + n_types), np.float32)
    j = ready[-1]
    return np.column_stack([p["xyz"][j], p["top_z"][j], p["width"][j], p["valid"][j], p["types"][j]]).astype(np.float32)


def fp_rows(p, t, lag):
    """(slots, 11 + types): FoundationPose pose (position + first two rotation columns, robot frame), score and
    one-hot type of each perception slot, from the latest result ready at frame t; zeros before the first."""
    ready = np.nonzero(p["t"] + lag <= t)[0]
    n_types = len(p["type_names"])
    S = p["pose"].shape[1]
    out = np.zeros((S, len(FP_FIELDS) + n_types), np.float32)
    if not len(ready):
        return out
    j = ready[-1]
    ok = p["type_id"][j] >= 0
    P = p["pose"][j]
    out[:, 0] = ok
    out[:, 1:4] = P[:, :3, 3]
    out[:, 4:7] = P[:, :3, 0]
    out[:, 7:10] = P[:, :3, 1]
    out[:, 10] = p["score"][j]
    out[np.nonzero(ok)[0], len(FP_FIELDS) + p["type_id"][j][ok]] = 1.0
    out[~ok] = 0.0
    return out


def perception_file(f, perception_dir, raw_dirs, kind="perception"):
    if not perception_dir:
        return f.with_name(f"{f.stem}.{kind}.npz")
    raw = next(Path(r) for r in raw_dirs if f.parent == Path(r))
    return Path(perception_dir) / raw.name / f"{f.stem}.{kind}.npz"


SENSORS = {  # sensors of the shop2 recordings (U8: one Orbbec Astra on the pan/tilt head)
    "head_rgb": {"kind": "rgb_camera", "mount": "head", "device": "Orbbec Astra"},
    "head_depth": {"kind": "depth_camera", "mount": "head", "device": "Orbbec Astra", "units": "m"},
    "front_rgb": {"kind": "rgb_camera", "mount": "scene", "device": "Isaac Sim"},
    "wrist_rgb": {"kind": "rgb_camera", "mount": "wrist", "device": "Isaac Sim"},
    "wrist_depth": {"kind": "depth_camera", "mount": "wrist", "device": "Isaac Sim", "units": "m"},
    **{f"{s}_hand_{k}": {"kind": f"{k}_camera", "mount": f"{s} hand", "device": "Orbbec Astra", **({"units": "m"} if k == "depth" else {})}
       for s in ("left", "right") for k in ("rgb", "depth")},
    "joint_encoders": {"kind": "joint_state"},
    "sim_ground_truth": {"kind": "privileged", "note": "simulator state; no physical sensor provides it"},
}


def write_sources(out, cams, extras, args, type_names, depth_range, fps, h, perc=None, fp=None, *, w=None):
    """meta/sources.json: where every observation feature comes from. A feature names its sensors directly
    ("sensors") or the features it was computed from ("derived_from" + "generator"); following derived_from down to
    sensors tells which sensors a policy trained on it needs."""
    feats = {"observation.state": {"sensors": ["joint_encoders"]}}
    depth_camera = args.depth_camera or cams[0]
    for c in cams:
        sensor = f"{c}_rgb" if c in HANDS or (args.depth_camera == "wrist" and c in ("front", "wrist")) else "head_rgb"
        feats[f"observation.images.{c}"] = {"sensors": [sensor], "width": w or h, "height": h, "hz": fps}
    if "depth" in extras:
        feats[f"observation.images.{depth_camera}_depth"] = {
            "sensors": ["wrist_depth" if depth_camera == "wrist" and args.depth_camera else "head_depth"],
            "aligned_to": f"observation.images.{depth_camera}",
            "encoding": {"type": "grey_video", "near": "white", "range_m": list(depth_range),
                         "min_valid_m": args.depth_min_valid, "invalid": 0}}
    for c in [c for c in cams if c in HANDS and "hand_depth" in extras]:
        feats[f"observation.images.{c}_depth"] = {
            "sensors": [f"{c}_depth"], "aligned_to": f"observation.images.{c}",
            "encoding": {"type": "grey_video", "near": "white", "range_m": [float(v) for v in args.hand_depth_range.split(",")],
                         "min_valid_m": args.hand_depth_min_valid, "invalid": 0}}
    if "counter_map" in extras:
        feats["observation.images.counter_map"] = {
            "derived_from": [f"observation.images.{depth_camera}_depth", "observation.state"],
            "generator": "shop2_depth.CounterMemory (overhead map from the head scan, 2 cm cells)",
            "encoding": {"type": "rgb_video", "colors": {"unknown": [16, 16, 16], "table": [100, 100, 100],
                                                        "raised": [255, 145, 32]}}}
    if "objects" in extras:
        feats["observation.objects"] = {
            "sensors": ["sim_ground_truth"], "frame": "robot root",
            "layout": {"per_item": ["x", "y", "z", "cos_yaw", "sin_yaw", "in_scene", "target", "type"],
                       "items": 48, "type_names": type_names}}
    if "boxes" in extras:
        feats["observation.object_boxes"] = {
            "sensors": ["sim_ground_truth"], "projected_to": f"observation.images.{cams[0]}",
            "layout": {"per_item": ["u0", "v0", "u1", "v1"], "items": 48, "units": "pixels / image size, -1 = none"}}
    if "perception" in extras:
        feats["observation.perception"] = {
            "derived_from": [f"observation.images.{depth_camera}", f"observation.images.{depth_camera}_depth",
                             "observation.state"],
            "generator": perc["generator"], "frame": "robot root",
            "update": {"every_raw_frames": perc["every"], "lag_s": args.perception_lag, "hold": "last result"},
            "layout": {"per_object": list(PERC_FIELDS) + [f"may_be_{t}" for t in perc["type_names"]],
                       "objects": perc["slots"], "order": "nearest to the robot first",
                       "note": "type bits: every phrase whose box overlapped this object (the detector confuses "
                               "brands), not a single class"}}
    if "foundationpose" in extras:
        feats["observation.object_poses"] = {
            "derived_from": [f"observation.images.{depth_camera}", f"observation.images.{depth_camera}_depth",
                             "observation.state", "observation.perception"],
            "generator": fp["generator"], "frame": "robot root",
            "update": {"every_raw_frames": fp["every"], "lag_s": args.foundationpose_lag, "hold": "last result"},
            "layout": {"per_object": list(FP_FIELDS) + [f"is_{t}" for t in fp["type_names"]],
                       "objects": fp["slots"], "slots": "same as observation.perception",
                       "note": "rotation = first two columns of the item-to-robot rotation (cans: yaw is arbitrary); "
                               "type = the item mesh FoundationPose's scorer ranked best"}}
    used = {s for f in feats.values() for s in f.get("sensors", [])}
    (out / "meta" / "sources.json").write_text(json.dumps({
        "schema": "feature-sources/1", "sensors": {k: v for k, v in SENSORS.items() if k in used},
        "features": feats}, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="directory with episode_*.npz")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "datasets" / "lerobot" / "openarm_cube_in_box_isaac"))
    ap.add_argument("--repo-id", default="local/openarm_cube_in_box_isaac")
    ap.add_argument("--robot-type", default="openarm_bimanual_isaac")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--max-episodes", type=int, default=0, help="convert only the first N episodes (0 = all)")
    ap.add_argument("--cameras", default="", help="comma list of camera keys to keep (default: all image arrays). The U8 "
                    "has only the head Astra: --cameras camera1 drops the sim-only wrist cameras of older recordings")
    ap.add_argument("--vcodec", default="h264_nvenc",
                    help="video codec: h264_nvenc (NVIDIA GPU, fast), libsvtav1 (lerobot default, slow on CPU), auto")
    ap.add_argument("--command-fraction", type=float, default=0.0,
                    help="shop task (SmolVLA, plan 4j.1): this fraction of episodes, picked by a fixed RNG, is labelled "
                         "with the coordinator's standard command (shop_coordinator.COMMAND[meta.item]) instead of the "
                         "customer's request, so one VLA serves both 'SmolVLA alone' and 'coordinator + SmolVLA'")
    ap.add_argument("--prompts", default="", metavar="JSON",
                    help="{\"<folder>/episode_XXXX.npz\": request}: use these texts instead of the recorded task (twinbelt_prompts.py); "
                         "every episode must be listed")
    ap.add_argument("--label-seed", type=int, default=0, help="RNG seed for --command-fraction")
    ap.add_argument("--space", choices=["recorded", "joint_full"], default="recorded",
                    help="recorded: the episode's state/action (synergy space on the dual ORCA sims); joint_full: "
                         "state_full/action_full, every joint in embodiment order (dual_orca_shop_sim.py; GR00T)")
    ap.add_argument("--trim-holds", type=int, default=0, metavar="K",
                    help="drop the middle of every hold (action and state both still for more than K frames), keeping "
                         "its first K frames; a hold that runs to the end of the episode is kept whole. A policy that "
                         "sees only the current frame cannot learn when a timed pause ends and stalls there (shop2 "
                         "GR00T v1-20k stopped after releasing the item, 2026-12-07). 0 = off")
    ap.add_argument("--speed", type=int, default=1, metavar="N",
                    help="play the motion N times faster: keep every N-th frame (after --trim-holds) at the same fps; "
                         "a kept frame's action is the target N-1 frames later, the one the arm reaches at the next "
                         "kept frame (user 2026-12-08: shop2 motion looks better at 2x). 1 = off")
    ap.add_argument("--extras", default="",
                    help="comma list of optional inputs from shop2_sim.py --depth-memory / --scene-labels: "
                         "depth (head depth as a grey video, observation.images.<cam>_depth; the real Astra has it), "
                         "hand_depth (same for the left_hand / right_hand cameras of twinbelt_shop_sim.py), "
                         "counter_map (overhead map from the depth head scan, observation.images.counter_map), "
                         "objects (observation.objects: 48 item slots x 8 in the robot frame, SIM GROUND TRUTH), "
                         "boxes (observation.object_boxes: 48 x 4 head-image boxes / image size, SIM GROUND TRUTH), "
                         "perception (observation.perception: objects found by shop2_perception.py --batch from head "
                         "RGB + depth, read from episode_XXXX.perception.npz; robot-side, held between updates), "
                         "foundationpose (observation.object_poses: FoundationPose 6D pose + type per perception slot, "
                         "from episode_XXXX.foundationpose.npz; needs perception)")
    ap.add_argument("--perception-dir", default="",
                    help="perception: dir with <raw dir name>/episode_XXXX.perception.npz (default: next to each episode)")
    ap.add_argument("--foundationpose-lag", type=float, default=0.0,
                    help="foundationpose: seconds from a frame to its pose result being usable; 0 = at its own frame")
    ap.add_argument("--perception-lag", type=float, default=0.0,
                    help="perception: seconds from a frame to its result being usable (the detector's run time on the "
                         "robot); 0 = result available at its own frame")
    ap.add_argument("--depth-range", default="0.2,2.0", help="depth video: metres mapped to white..black")
    ap.add_argument("--depth-camera", choices=["wrist"], help="align the depth feature to the shelf wrist RGB camera")
    ap.add_argument("--depth-min-valid", type=float, default=0.0,
                    help="depth video: blank pixels nearer than this (m), e.g. 0.6 = Astra minimum range. 0 = off")
    ap.add_argument("--hand-depth-range", default="0.2,2.0", help="hand_depth: metres mapped to white..black")
    ap.add_argument("--hand-depth-min-valid", type=float, default=0.6, help="hand_depth: blank nearer than this (m), 0.6 = Astra")
    ap.add_argument("--map-size", type=int, default=224, help="counter_map video size (px)")
    ap.add_argument("--skip-stale-start", type=int, default=-1, metavar="N",
                    help="drop the first N frames of every episode. -1 (default) = auto: frame 0 always (shop2_sim's "
                         "first head image is rendered before the head camera is placed), and, when the episode has "
                         "depth, the empty-depth frames right after it (the depth annotator starts a few frames late; "
                         "pilot: frames 1-4). 0 = keep all")
    args = ap.parse_args()
    extras = [e.strip() for e in args.extras.split(",") if e.strip()]
    if set(extras) - set(EXTRAS):
        sys.exit(f"--extras: unknown {sorted(set(extras) - set(EXTRAS))}; known {EXTRAS}")
    d_lo, d_hi = (float(v) for v in args.depth_range.split(","))

    files = []
    for f in [f for raw in args.raw.split(",") for f in sorted(Path(raw).glob("episode_*.npz")) if f.name.count(".") == 1]:
        try:  # skip a file the generator is still writing
            with np.load(f) as z:
                z["action"]
            files.append(f)
        except Exception as e:
            print(f"[convert] skipping unreadable {f.name}: {e}")
    if args.max_episodes:
        files = files[: args.max_episodes]
    prompts = json.loads(Path(args.prompts).read_text(encoding="utf-8")) if args.prompts else None
    if prompts is not None:
        lacking = [f for f in files if f"{f.parent.name}/{f.name}" not in prompts]
        if lacking:
            sys.exit(f"--prompts: {len(lacking)} episodes not listed, e.g. {lacking[0]}")
    if not files:
        sys.exit(f"no readable episode_*.npz in {args.raw}")
    with np.load(files[0]) as first:
        cams = [k for k in first.files if first[k].ndim == 4]  # (T, H, W, 3) image arrays
        if args.cameras:
            keep = [c.strip() for c in args.cameras.split(",") if c.strip()]
            missing = [c for c in keep if c not in cams]
            if missing:
                sys.exit(f"--cameras {missing} not in the episodes ({cams})")
            cams = keep
        h, w = first[cams[0]].shape[1:3]
        depth_camera = args.depth_camera or cams[0]
        if "depth" in extras and depth_camera not in cams:
            sys.exit(f"Depth camera {depth_camera!r} must be among the exported RGB cameras {cams}")
        if args.space == "joint_full" and not {"state_full", "action_full", "names_full"} <= set(first.files):
            sys.exit(f"{files[0].name} has no state_full/action_full/names_full: record it again with dual_orca_shop_sim.py")
        skey, akey = ("state_full", "action_full") if args.space == "joint_full" else ("state", "action")
        ns, na = first[skey].shape[1], first[akey].shape[1]
        fps = int(round(float(first["fps"])))
        # episodes that carry their own joint names (dual_orca_pick_sim.py: embodiment order) use them
        nkey = "names_full" if args.space == "joint_full" else "names"
        names = [str(n) for n in first[nkey]] if nkey in first.files else None
        need = {"depth": "depth_mm", "counter_map": "memory_cells", "objects": "obj_pose_robot", "boxes": "obj_bbox_head"}
        missing = [e for e in extras if e in need and need[e] not in first.files]
        if missing:
            sys.exit(f"{files[0].name} has no data for --extras {missing}: record with shop2_sim.py --depth-memory "
                     "--scene-labels")
        n_obj = first["obj_pose_robot"].shape[1] if {"objects", "boxes"} & set(extras) else 0
        type_names = sorted(set(str(t) for t in first["obj_types"])) if n_obj else []
    perc = None
    if "perception" in extras:
        raw_dirs = args.raw.split(",")
        side = {f: perception_file(f, args.perception_dir, raw_dirs) for f in files}
        lacking = [str(p) for p in side.values() if not p.exists()]
        if lacking:
            sys.exit(f"--extras perception: {len(lacking)} episodes have no sidecar (shop2_perception.py --batch), "
                     f"e.g. {lacking[0]}")
        with np.load(side[files[0]]) as p0:
            perc = {"generator": str(p0["generator"]), "type_names": [str(t) for t in p0["type_names"]],
                    "slots": p0["xyz"].shape[1], "every": int(p0["t"][1] - p0["t"][0]) if len(p0["t"]) > 1 else 0}
    fp = None
    if "foundationpose" in extras:
        if "perception" not in extras:
            sys.exit("--extras foundationpose needs perception too (same object slots)")
        fside = {f: perception_file(f, args.perception_dir, raw_dirs, "foundationpose") for f in files}
        lacking = [str(p) for p in fside.values() if not p.exists()]
        if lacking:
            sys.exit(f"--extras foundationpose: {len(lacking)} episodes have no sidecar (shop2_foundationpose.py "
                     f"--batch), e.g. {lacking[0]}")
        with np.load(fside[files[0]]) as p0:
            fp = {"generator": str(p0["generator"]), "type_names": [str(t) for t in p0["type_names"]],
                  "slots": p0["pose"].shape[1], "every": perc["every"]}
    print(f"[convert] space {args.space}, cameras {cams}, state {ns}, action {na}, {h}x{w} @ {fps} fps, "
          f"extras {extras or 'none'}")
    out = Path(args.out)
    if out.exists():
        if not args.overwrite:
            sys.exit(f"{out} exists (use --overwrite)")
        shutil.rmtree(out)

    features = {
        "observation.state": {"dtype": "float32", "shape": (ns,),
                              "names": names if names and len(names) == ns else state_names(ns)},
        "action": {"dtype": "float32", "shape": (na,),
                   "names": [f"{n}_target" for n in names] if names and len(names) == na else action_names(na)},
        **{f"observation.images.{c}": {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"]}
           for c in cams},
    }
    if "depth" in extras:
        features[f"observation.images.{depth_camera}_depth"] = {"dtype": "video", "shape": (h, w, 3),
                                                           "names": ["height", "width", "channels"]}
    for c in [c for c in cams if c in HANDS and "hand_depth" in extras]:
        features[f"observation.images.{c}_depth"] = dict(features[f"observation.images.{c}"])
    if "counter_map" in extras:
        features["observation.images.counter_map"] = {"dtype": "video", "shape": (args.map_size, args.map_size, 3),
                                                      "names": ["height", "width", "channels"]}
    if "objects" in extras:
        features["observation.objects"] = {"dtype": "float32", "shape": (n_obj * 8,),
                                           "names": [f"item{n}_{f}" for n in range(n_obj) for f in
                                                     ("x", "y", "z", "cos_yaw", "sin_yaw", "in_scene", "target", "type")]}
    if "boxes" in extras:
        features["observation.object_boxes"] = {"dtype": "float32", "shape": (n_obj * 4,),
                                                "names": [f"item{n}_{f}" for n in range(n_obj) for f in
                                                          ("u0", "v0", "u1", "v1")]}
    if perc:
        features["observation.perception"] = {
            "dtype": "float32", "shape": (perc["slots"] * (len(PERC_FIELDS) + len(perc["type_names"])),),
            "names": [f"obj{n}_{f}" for n in range(perc["slots"])
                      for f in list(PERC_FIELDS) + [f"may_be_{t}" for t in perc["type_names"]]]}
    if fp:
        features["observation.object_poses"] = {
            "dtype": "float32", "shape": (fp["slots"] * (len(FP_FIELDS) + len(fp["type_names"])),),
            "names": [f"obj{n}_{f}" for n in range(fp["slots"])
                      for f in list(FP_FIELDS) + [f"is_{t}" for t in fp["type_names"]]]}
    ds = LeRobotDataset.create(repo_id=args.repo_id, fps=fps, features=features, root=out,
                               robot_type=args.robot_type, use_videos=True,
                               streaming_encoding=True,  # encode frames directly instead of writing PNGs first
                               # The streaming encoder DROPS a frame when its queue is full (default 30), which shifts
                               # the rest of that episode's video; buffer a whole episode so add_frame never drops.
                               encoder_queue_maxsize=4000,
                               rgb_encoder=RGBEncoderConfig(
                                   vcodec=args.vcodec,
                                   # NVENC rejects lerobot's GOP of 2 unless B-frames are off.
                                   extra_options={"bf": 0} if "nvenc" in args.vcodec else {}))
    total = 0
    for i, f in enumerate(files):
        with np.load(f) as z:  # decompress each array once (indexing an NpzFile re-reads the whole array)
            d = {k: z[k] for k in z.files}
        if perc:
            with np.load(side[f]) as z:
                pz = {k: z[k] for k in z.files}
            if int(pz["n_frames"]) != len(d[akey]):
                sys.exit(f"{side[f].name}: made from {int(pz['n_frames'])} frames, episode has {len(d[akey])}")
            lag = int(round(args.perception_lag * fps))
        if fp:
            with np.load(fside[f]) as z:
                fz = {k: z[k] for k in z.files}
            flag = int(round(args.foundationpose_lag * fps))
        task = str(d["task"]) if prompts is None else prompts[f"{f.parent.name}/{f.name}"]
        if args.command_fraction > 0:  # same draw per episode index for a given --label-seed (reproducible)
            from shop_coordinator import COMMAND
            if np.random.default_rng([args.label_seed, i]).random() < args.command_fraction:
                task = COMMAND[json.loads(str(d["meta"]))["item"]]
        if d[skey].shape[1] != ns or d[akey].shape[1] != na:
            sys.exit(f"{f.name}: state/action size differs from the first episode ({ns}/{na})")
        if args.depth_camera and "depth" in extras:
            depth = d.get("depth_mm")
            if depth is None or depth.shape != d[depth_camera].shape[:3] or not np.any(depth):
                sys.exit(f"{f.name}: missing, empty or misaligned depth_mm for {depth_camera}")
        frames = range(len(d[akey]))
        if args.trim_holds > 0:
            frames = hold_trimmed(d[akey], d[skey], args.trim_holds)
        frames = list(frames)
        skip = args.skip_stale_start
        if skip < 0:
            skip = 1
            if "depth_mm" in d:
                valid = (d["depth_mm"][:, ::8, ::8] > 0).mean(axis=(1, 2))
                good = np.nonzero(valid[1:] > 0.001)[0] + 1  # frame 0 is stale even when its depth looks valid
                skip = max(skip, int(good[0]) if len(good) else 0)
        frames = [t for t in frames if t >= skip]
        last = len(d[akey]) - 1
        act = {t: t for t in frames}
        if args.speed > 1:
            kept = frames[::args.speed]
            act = {t: frames[min(j * args.speed + args.speed - 1, len(frames) - 1)] for j, t in enumerate(kept)}
            frames = kept
        T = len(frames)
        for t in frames:
            frame = {"observation.state": d[skey][t], "action": d[akey][min(act[t], last)], "task": task}
            for c in cams:
                img = d[c][t]
                if img.shape[:2] != (h, w):     # hand cameras are recorded smaller: GR00T wants one size for all views
                    img = np.asarray(Image.fromarray(img).resize((w, h), Image.BILINEAR))
                frame[f"observation.images.{c}"] = img
                if c in HANDS and "hand_depth" in extras:
                    lo_, hi_ = (float(v) for v in args.hand_depth_range.split(","))
                    dimg = depth_rgb(d[f"{c}_depth_mm"][t], lo_, hi_, args.hand_depth_min_valid)
                    frame[f"observation.images.{c}_depth"] = dimg[np.arange(h) * dimg.shape[0] // h][:, np.arange(w) * dimg.shape[1] // w]
            if "depth" in extras:
                dimg = depth_rgb(d["depth_mm"][t], d_lo, d_hi, args.depth_min_valid)
                if dimg.shape[:2] != (h, w):  # strided depth (SHOP2_DEPTH_STRIDE): nearest back to the camera size
                    dimg = dimg[np.arange(h) * dimg.shape[0] // h][:, np.arange(w) * dimg.shape[1] // w]
                frame[f"observation.images.{depth_camera}_depth"] = dimg
            if "counter_map" in extras:
                frame["observation.images.counter_map"] = map_rgb(d["memory_cells"][t], args.map_size)
            if "objects" in extras:
                frame["observation.objects"] = object_rows(d["obj_pose_robot"][t], [str(x) for x in d["obj_types"]],
                                                           type_names, int(json.loads(str(d["meta"]))["item"])).ravel()
            if "boxes" in extras:
                b = d["obj_bbox_head"][t]
                frame["observation.object_boxes"] = np.where(b >= 0, b / np.float32(w), -1.0).astype(np.float32).ravel()
            if perc:
                frame["observation.perception"] = perception_rows(pz, t, lag).ravel()
            if fp:
                frame["observation.object_poses"] = fp_rows(fz, t, flag).ravel()
            ds.add_frame(frame)
        ds.save_episode()
        total += T
        print(f"[convert] {i + 1}/{len(files)} {f.name}: {T} frames", flush=True)
    ds.finalize()
    write_sources(out, cams, extras, args, type_names, (d_lo, d_hi), fps, h, perc, fp, w=w if args.depth_camera else None)
    print(f"[convert] done: {len(files)} episodes, {total} frames, {fps} fps -> {out}")


if __name__ == "__main__":
    main()
