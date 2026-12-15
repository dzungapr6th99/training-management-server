"""Prepare XR-0 Franka annotations from a Studio LeRobot dataset, reusing its video shards."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path, PurePosixPath
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np

CAMERAS = ("front", "wrist")
HORIZON = 30
JOINTS = [f"fr3_joint{i}" for i in range(1, 8)]
STATE_NAMES = [*JOINTS, "gripper_width"]


def get_json(url):
    with urlopen(url, timeout=30) as response:
        return json.load(response)


def episode_data(endpoint, root, number):
    detail = get_json(f"{endpoint}/{number}")
    series = get_json(f"{endpoint}/{number}/series")
    count = detail["length"]
    state = np.asarray(series["state"], dtype=np.float64)
    action = np.asarray(series["action"], dtype=np.float64)
    if (state.shape != (count, 8) or action.shape != state.shape or series["frames"] != list(range(count))
            or not np.isfinite(state).all() or not np.isfinite(action).all() or not detail["task"]):
        raise ValueError(f"Invalid state/action or task in episode {number}")
    if count < HORIZON:
        return number, None, None
    fps = detail["fps"]
    observations = {}
    for camera in CAMERAS:
        video = detail["videos"][camera]
        start, end = round(video["from"] * fps), round(video["to"] * fps)
        if not video["available"] or start < 0 or end - start != count:
            raise ValueError(f"Video {camera} does not align in episode {number}")
        path = root / "videos" / f"observation.images.{camera}" / f"chunk-{video['chunk']:03d}"
        observations[camera] = [{"path": str(path / f"file-{video['file']:03d}.mp4"),
                                 "start": start, "end": end, "fps": fps, "crop_bbox": None}]
    annotation = {
        "trajectory_type": "success", "time": f"franka_{number:06d}", "num_frames": count,
        "instruction": {"general": [{
            "images": [f"observations.{camera}" for camera in CAMERAS],
            "conversations": [
                {"from": "human", "value": f"# Front View\n<image>\n# Wrist View\n<image>\n"
                                            f"Generate robot actions for the task:\n{detail['task']}"},
                {"from": "gpt", "value": "<bot></bot>"},
            ],
        }]},
        "observations": observations,
        "proprios": {"franka_joint_gripper": state.tolist()},
        "actions": {"franka_joint_gripper": action.tolist()},
    }
    starts = np.arange(count - HORIZON + 1)
    delta = action[starts[:, None] + np.arange(HORIZON)] - state[starts, None]
    return number, annotation, delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studio", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--server-root", default="/data")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-episodes", type=int)
    args = parser.parse_args()
    url = f"{args.studio.rstrip('/')}/api/datasets/{quote(args.dataset, safe='')}"
    dataset = get_json(url)
    if (dataset["robot_id"] != "franka_fr3" or dataset["split"] != "train"
            or dataset["feature_names"]["state"] != STATE_NAMES
            or dataset["feature_names"]["action"] != [f"{name}_target" for name in STATE_NAMES]):
        raise ValueError("Expected a Franka FR3 training split with seven ordered joints and gripper width")
    root = PurePosixPath(args.server_root) / dataset["path"]
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    annotations = output / "data" / "json"
    annotations.mkdir(parents=True)
    totals = np.zeros((HORIZON, 8), dtype=np.float64)
    squares = np.zeros_like(totals)
    windows = frames = written = 0
    skipped = []
    convert = partial(episode_data, f"{url}/episodes", root)
    episode_count = min(dataset["episodes"], args.max_episodes or dataset["episodes"])
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for number, annotation, delta in pool.map(convert, range(episode_count)):
            if annotation is None:
                skipped.append(number)
                continue
            (annotations / f"episode_{number:06d}.json").write_text(
                json.dumps(annotation, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            totals += delta.sum(axis=0)
            squares += np.square(delta).sum(axis=0)
            windows += delta.shape[0]
            frames += annotation["num_frames"]
            written += 1
            if written % 200 == 0:
                print(f"{written}/{episode_count} episodes", flush=True)
    if not windows:
        raise ValueError("No complete action windows")
    # Keep the native left gripper and joint slots. Slot 13, unused upstream,
    # carries the seventh Franka joint. Both training and inference need this map.
    slots = [7, 8, 9, 10, 11, 12, 13, 6]
    mean = np.zeros((HORIZON, 32))
    std = np.ones_like(mean)
    average = totals / windows
    mean[:, slots] = average
    std[:, slots] = np.maximum(np.sqrt(np.maximum(squares / windows - average**2, 0)), 1e-6)
    report = {"dataset": args.dataset, "episodes": written, "frames": frames, "windows": windows,
              "skipped_short": skipped, "camera_order": CAMERAS, "joint_order": STATE_NAMES,
              "slots": slots, "mean": mean.tolist(), "std": std.tolist()}
    (output / "franka_stats.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{written} episodes, {frames} frames, {windows} windows written to {output}", flush=True)


if __name__ == "__main__":
    main()
