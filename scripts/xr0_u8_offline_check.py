"""Send dataset frames through a running xr0_u8_policy_server and compare its chunks with the recorded actions.

Checks the server end to end before a sim eval and gives an offline error per checkpoint (radians, per joint group).
Run with the XR-0 runtime python (decord), next to the prepared annotations of the run.
"""

import argparse
import json
import random
import socket
from pathlib import Path

import numpy as np
from decord import VideoReader
from wire import HOST, recv_msg, send_msg
from xr0_u8 import ARM, DIM, FINGERS, HORIZON

_A, _S = len(ARM), len(ARM) + len(FINGERS)  # joints per arm, per side
GROUPS = {"left arm": slice(0, _A), "left hand": slice(_A, _S), "right arm": slice(_S, _S + _A),
          "right hand": slice(_S + _A, 2 * _S), "head": slice(DIM - 2, DIM)}
if DIM - 2 > 2 * _S:
    GROUPS["waist"] = slice(2 * _S, DIM - 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True, help="<run>_xr0_data with data/json and u8_stats.json")
    parser.add_argument("--host", default=HOST)
    parser.add_argument("--port", type=int, default=5560)
    parser.add_argument("--samples", type=int, default=40)
    parser.add_argument("--episodes", default="", help="comma-separated episode numbers (default: every 10th)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    stats = json.loads((args.prepared / "u8_stats.json").read_text(encoding="utf-8"))
    cameras = stats.get("cameras") or ["camera1"]
    held_out = args.prepared / "data" / "json_holdout"  # prepare_xiaomi_u8_data.py --holdout-every
    files = sorted((held_out if held_out.is_dir() else args.prepared / "data" / "json").glob("episode_*.json"))
    wanted = ({int(e) for e in args.episodes.split(",")} if args.episodes
              else {int(f.stem.split("_")[1]) for f in files if held_out.is_dir() or int(f.stem.split("_")[1]) % 10 == 0})
    files = [f for f in files if int(f.stem.split("_")[1]) in wanted]
    rng = random.Random(args.seed)
    errors, timings = [], []
    with socket.create_connection((args.host, args.port), timeout=300) as conn:
        send_msg(conn, {"cmd": "reset", "seed": args.seed})
        assert recv_msg(conn).get("ok")
        for _ in range(args.samples):
            path = rng.choice(files)
            episode = json.loads(path.read_text(encoding="utf-8"))
            state = np.asarray(episode["proprios"]["u8_joints"], dtype=np.float32)
            action = np.asarray(episode["actions"]["u8_joints"], dtype=np.float32)
            frame = rng.randrange(0, len(state) - HORIZON + 1)
            images = []
            for camera in cameras:
                video, = episode["observations"][camera]
                images.append(VideoReader(video["path"], num_threads=2)[video["start"] + frame].asnumpy())
            task = episode["instruction"]["general"][0]["conversations"][0]["value"].rsplit("\n", 1)[-1]
            send_msg(conn, {"state": state[frame], "images": images, "cam_names": cameras, "task": task,
                            "exec_steps": HORIZON})
            reply = recv_msg(conn)
            if "error" in reply:
                raise RuntimeError(reply["error"])
            predicted = np.asarray(reply["actions"], dtype=np.float32)
            errors.append(np.abs(predicted - action[frame:frame + HORIZON]).mean(axis=0))
            timings.append(reply.get("infer_ms", float("nan")))
    error = np.mean(errors, axis=0)
    report = {"samples": len(errors), "episodes": sorted(wanted), "infer_ms_median": float(np.median(timings)),
              "mae_rad": float(error.mean()),
              "mae_rad_by_group": {name: float(error[part].mean()) for name, part in GROUPS.items()}}
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
