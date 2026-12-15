"""Run with Isaac Sim python.bat. Default: GUI preview. After review: --record."""
import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from mhh_paths import ROOT as STUDIO_ROOT
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="record the reviewed seeds headlessly")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=2, help="number of consecutive seeds to try")
    parser.add_argument("--grasp", choices=("alternate", "side", "top"), default="alternate")
    options = parser.parse_args()
    if options.episodes < 1 or options.seed < 0:
        parser.error("use a nonnegative seed and at least one episode")

    scripts = Path(__file__).resolve().parent
    # app.config resolves the robot path at import time.
    robot = STUDIO_ROOT / "robot-resource" / "yellowarm_orca_dual_u8_pantilt"
    os.environ["STUDIO_DUAL_EMBODIMENT"] = str(robot / "embodiment_pan_tilt.yaml")
    sys.path.insert(0, str(scripts.parent / "backend"))
    from app.config import RAW

    output = RAW.resolve() / ("codex_shop2_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    if options.record and (output.drive.lower() == "d:" or output.is_relative_to(STUDIO_ROOT)):
        parser.error("configure STUDIO_RAW_DIR on the data drive")
    print(f"Raw destination: {output}" if options.record else "GUI preview, no recording", flush=True)
    # shop2 parses argv on import. Keep the camera and control settings identical in both modes.
    sys.argv = [sys.argv[0], "--img-size", "320"]
    if options.record:
        output.mkdir(parents=True)
        sys.argv.extend(["--headless", "--record", str(output)])
    import numpy as np
    import shop2_sim as sim
    from codex_shop2_reach import ReachBlocked, configure
    configure(sim, options.grasp)

    saved = 0
    try:
        while sim.simulation_app.is_running():
            for seed in range(options.seed, options.seed + options.episodes):
                try:
                    rec, info = sim.run_episode(seed)
                except ReachBlocked as exc:
                    rec, info = None, str(exc)
                print(f"[codex seed {seed}] {json.dumps(info, ensure_ascii=False)}", flush=True)
                if not options.record or rec is None:
                    continue
                frames = rec["camera1"]
                count = len(frames)
                for key in ("state", "action", "state_full", "action_full"):
                    values = np.asarray(rec[key])
                    if values.ndim != 2 or len(values) != count or not np.isfinite(values).all():
                        raise ValueError(f"Invalid {key} for seed {seed}")
                    if key.endswith("_full") and values.shape[1] != len(sim.ALL):
                        raise ValueError(f"Joint names mismatch for {key}")
                if not count or any(f.shape != (320, 320, 3) or f.dtype != np.uint8 or not f.any() for f in frames):
                    raise ValueError(f"Missing Astra RGB for seed {seed}")
                side = info["side"]
                target = info["target"]
                label = sim.TYPES[target][0][0]
                wing = info["zones"][side]
                if target not in wing:
                    raise ValueError(f"Target and wing disagree for seed {seed}")
                contents = ", ".join(sim.TYPES[item][0][0] for item in wing)
                info["reasoning"] = {
                    "request": info["task"].rsplit(". ", 1)[-1],
                    "target": label,
                    "evidence": f"The {side} wing contains {contents}.",
                    "arm_choice": f"Use the {side} arm because the {label} is on that wing.",
                    "grasp": "Open the V toward the item before moving in from the side."
                    if info["grasp_mode"] == "side" else "Open the hand palm-down above the item before descending.",
                    "placement": "Set the requested item upright on the tray.",
                }
                sim.save_episode(rec, str(output / f"episode_{saved:04d}.npz"), info)
                saved += 1
            if options.record:
                break
    finally:
        if saved:
            print(f"Saved {saved}/{options.episodes} episodes in {output}", flush=True)
            endpoint = "http://127.0.0.1:" + os.getenv("STUDIO_PORT", "8700") + "/api/reindex"
            with urlopen(Request(endpoint, method="POST"), timeout=60) as response:
                print(f"Studio reindex: HTTP {response.status}", flush=True)
        sim.simulation_app.close()
    if options.record and not saved:
        raise SystemExit("No successful episode")


if __name__ == "__main__":
    main()
