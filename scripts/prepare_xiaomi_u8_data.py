"""Prepare XR-0 annotations for a Yellowarm + ORCA (xr0_u8.py layout) Studio LeRobot dataset, reusing its video shards."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path, PurePosixPath
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np
from xr0_u8 import CAMERA, DIM, HORIZON, JOINTS, parse_cameras, prompt


def get_json(url):
    with urlopen(url, timeout=30) as response:
        return json.load(response)


def episode_data(endpoint, root, number, cameras=(CAMERA,)):
    detail = get_json(f"{endpoint}/{number}")
    series = get_json(f"{endpoint}/{number}/series")
    count = detail["length"]
    state = np.asarray(series["state"], dtype=np.float64)
    action = np.asarray(series["action"], dtype=np.float64)
    if (state.shape != (count, DIM) or action.shape != state.shape or series["frames"] != list(range(count))
            or not np.isfinite(state).all() or not np.isfinite(action).all() or not detail["task"]):
        raise ValueError(f"Invalid state/action or task in episode {number}")
    if count < HORIZON:
        return number, None, None
    fps = detail["fps"]
    observations = {}
    for camera in cameras:
        video = detail["videos"][camera]
        start, end = round(video["from"] * fps), round(video["to"] * fps)
        if not video["available"] or start < 0 or end - start != count:
            raise ValueError(f"Video {camera} does not align in episode {number}")
        path = root / "videos" / f"observation.images.{camera}" / f"chunk-{video['chunk']:03d}"
        observations[camera] = [{"path": str(path / f"file-{video['file']:03d}.mp4"),
                                 "start": start, "end": end, "fps": fps, "crop_bbox": None}]
    annotation = {
        "trajectory_type": "success", "time": f"u8_{number:06d}", "num_frames": count,
        "instruction": {"general": [prompt(detail["task"], cameras)]},
        "observations": observations,
        "proprios": {"u8_joints": state.tolist()},
        "actions": {"u8_joints": action.tolist()},
    }
    starts = np.arange(count - HORIZON + 1)
    delta = action[starts[:, None] + np.arange(HORIZON)] - state[starts, None]
    return number, annotation, delta


def check_dataset(dataset):
    names = dataset["feature_names"]
    if (dataset["split"] != "train" or names["state"] != JOINTS
            or names["action"] != [f"{name}_target" for name in JOINTS]):
        raise ValueError(f"Expected a Yellowarm + ORCA (U8) training split with the {DIM} ordered joints")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studio", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--server-root", default="/data")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--cameras", default=CAMERA, help="image views in prompt order: camera1[,camera1_depth]")
    parser.add_argument("--holdout-every", type=int, default=0,
                        help="keep the last of every N episodes out of training (data/json_holdout), as the Studio does")
    args = parser.parse_args()
    cameras = parse_cameras(args.cameras)
    url = f"{args.studio.rstrip('/')}/api/datasets/{quote(args.dataset, safe='')}"
    dataset = get_json(url)
    check_dataset(dataset)
    root = PurePosixPath(args.server_root) / dataset["path"]
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    annotations = output / "data" / "json"
    annotations.mkdir(parents=True)
    held = output / "data" / "json_holdout"
    if args.holdout_every:
        held.mkdir()
    held_out = []
    totals = np.zeros((HORIZON, DIM), dtype=np.float64)
    squares = np.zeros_like(totals)
    windows = frames = written = 0
    skipped = []
    convert = partial(episode_data, f"{url}/episodes", root, cameras=cameras)
    episode_count = min(dataset["episodes"], args.max_episodes or dataset["episodes"])
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for number, annotation, delta in pool.map(convert, range(episode_count)):
            if annotation is None:
                skipped.append(number)
                continue
            hold = bool(args.holdout_every) and number % args.holdout_every == args.holdout_every - 1
            ((held if hold else annotations) / f"episode_{number:06d}.json").write_text(
                json.dumps(annotation, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            if hold:
                held_out.append(number)
                continue
            totals += delta.sum(axis=0)
            squares += np.square(delta).sum(axis=0)
            windows += delta.shape[0]
            frames += annotation["num_frames"]
            written += 1
            if written % 50 == 0:
                print(f"{written}/{episode_count} episodes", flush=True)
    if not windows:
        raise ValueError("No complete action windows")
    mean = totals / windows
    std = np.maximum(np.sqrt(np.maximum(squares / windows - mean**2, 0)), 1e-6)
    report = {"dataset": args.dataset, "episodes": written, "frames": frames, "windows": windows,
              "skipped_short": skipped, "held_out": held_out, "cameras": cameras, "joint_order": JOINTS,
              "mean": mean.tolist(), "std": std.tolist()}
    (output / "u8_stats.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{written} episodes, {frames} frames, {windows} windows written to {output}", flush=True)


if __name__ == "__main__":
    main()
