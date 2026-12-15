"""Cut the set-down part out of shop2_sim episodes (e.g. SHOP2_KEEP_FAILS fail_<seed>.npz where the can tipped) for
replay / tuning in another simulator (MuJoCo).

    python shop2_place_clip.py E:/AI-20K/scratch/can_tip/*/fail_*.npz --out E:/AI-20K/scratch/can_tip/clips

Per episode writes <out>/<can>_<seed>.npz + .json + _frames.png:
  t                  (N,) s from the clip start (fps = control rate, 25 Hz)
  joint_names        (46,) names_full order (URDF joint names)
  qpos               (N, 46) measured joint positions (rad), state_full
  qpos_target        (N, 46) commanded joint targets (rad), action_full
  item_pose          (N, 7) the grasped item: xyz (m) + quat wxyz, robot root frame
  objects_pose       (N, 48, 7) every item, robot root frame (items parked off the counter have z < counter - 0.5)
  obj_types, obj_size_m (48,) / (48, 3) type key and footprint x, y + height (m) per item (origin at the item's base)
  robot_root_world   4x4, counter_top_world_z (when the episode has them)
  stage_marks        json [[frame in clip, label]], frame = END of that stage
The clip runs from 1 s before "carried" (end of the carry, hand closed) to 1 s after "backed_off".
"""
import argparse
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--out", required=True)
ap.add_argument("--start", default="carried", help="stage the clip starts at (minus --pad)")
ap.add_argument("--end", default="backed_off", help="stage the clip ends at (plus --pad)")
ap.add_argument("--pad", type=float, default=1.0, help="seconds before the start / after the end")
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

for f in args.files:
    z = np.load(f, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    marks = json.loads(str(z["stage_marks"])) if "stage_marks" in z.files else []
    fps = float(z["fps"])
    T = len(z["state_full"])
    at = {label: i for i, label in marks}
    if args.start not in at or args.end not in at:
        print(f"skip {f}: stages {[l for _, l in marks]}")
        continue
    a = max(0, at[args.start] - int(args.pad * fps))
    b = min(T, at[args.end] + int(args.pad * fps))
    n = int(meta["item"])
    poses = z["obj_pose_robot"][a:b]
    name = f"{meta['target']}_{meta['seed']}"
    fields = dict(
        t=np.arange(b - a, dtype=np.float32) / fps, fps=np.float32(fps), joint_names=z["names_full"],
        qpos=z["state_full"][a:b], qpos_target=z["action_full"][a:b], item_pose=poses[:, n], objects_pose=poses,
        item_index=np.int32(n), obj_types=z["obj_types"], obj_size_m=z["obj_size_m"],
        stage_marks=json.dumps([[i - a, l] for i, l in marks if a <= i < b]), source=str(f),
        source_frames=np.array([a, b], np.int32))
    for k in ("robot_root_world", "counter_top_world_z", "head_camera_to_robot"):
        if k in z.files:
            fields[k] = z[k][a:b] if k == "head_camera_to_robot" else z[k]
    np.savez_compressed(out / f"{name}.npz", **fields)
    q = poses[:, n, 3:]
    up = 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)  # item z axis . world-ish z (robot root frame is upright)
    tilt = np.degrees(np.arccos(np.clip(up, -1, 1)))
    summary = {k: meta.get(k) for k in ("seed", "target", "side", "grasp", "fail_reason", "tilt_deg", "place_dist_m",
                                        "others_moved_m", "task")}
    summary.update(frames=int(b - a), fps=fps, source=str(f), source_frames=[a, b],
                   stages={l: i - a for i, l in marks if a <= i < b},
                   item_tilt_deg_at_stage={l: round(float(tilt[i - a]), 1) for i, l in marks if a <= i < b},
                   item_size_m=z["obj_size_m"][n].tolist(), item_type=str(z["obj_types"][n]))
    (out / f"{name}.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    try:  # contact sheet: 8 head-camera frames over the clip
        from PIL import Image
        idx = np.linspace(a, b - 1, 8).astype(int)
        ims = [Image.fromarray(z["camera1"][i]).resize((320, 320)) for i in idx]
        sheet = Image.new("RGB", (320 * 4, 320 * 2))
        for k, im in enumerate(ims):
            sheet.paste(im, ((k % 4) * 320, (k // 4) * 320))
        sheet.save(out / f"{name}_frames.png")
    except Exception as e:
        print(f"{name}: no contact sheet ({e})")
    print(f"{name}: frames {a}-{b} ({(b - a) / fps:.1f} s), tilt at stages {summary['item_tilt_deg_at_stage']}")
