"""Render parity check for `shelf_local_sim.py --render on-demand` (spec 009 US4, contracts/sim-and-train-scripts.md).

    python render_parity_check.py --isaac <isaac>/python.bat --checkpoint <pretrained_model> \\
        --scenarios <manifest.json | bench dir> --n 5 --seed 0 [--split dev]

Runs the same n scenes twice with the same checkpoint (policy server with fixed noise): once `--render always`, once
`--render on-demand`. Passes (exit 0) only when
  - every observation the policy received has the same bytes (sha256 per camera image, `--obs-log` of the sim), and
  - every trial record is equal, ignoring `wall_s` (and `run_id`).
Prints the wall-clock ratio always / on-demand. Exit 1 on a difference, 4 when a run fails. Needs Isaac and a GPU:
only after this passes may `STUDIO_SIM_RENDER=on-demand` be set for the backend.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
IGNORED = {"wall_s", "run_id"}


def pick_scenes(source: Path, split: str, n: int, seed: int) -> list[dict[str, Any]]:
    """n feasible scenes of `split`, chosen by `seed`, from a manifest file or a scenario-set folder (scenes/*.jsonl)."""
    if source.is_dir():
        scenes = [json.loads(line) for f in sorted((source / "scenes").glob("*.jsonl"))
                  for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        scenes = json.loads(source.read_text(encoding="utf-8"))["scenarios"]
    ok = [s for s in scenes if s.get("feasible") and s.get("split", split) == split]
    random.Random(seed).shuffle(ok)
    return [{**s, "split": split} for s in ok[:n]]


def strip(rec: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in rec.items() if k not in IGNORED}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] \
        if path.is_file() else []


def compare(a_obs: list, b_obs: list, a_rec: list, b_rec: list) -> list[str]:
    """Differences between the two runs (empty = parity)."""
    diffs = []
    if len(a_obs) != len(b_obs):
        diffs.append(f"observation count {len(a_obs)} vs {len(b_obs)}")
    for i, (x, y) in enumerate(zip(a_obs, b_obs)):
        if x != y:
            diffs.append(f"observation {i} (t={x.get('t')}) differs")
            break
    if len(a_rec) != len(b_rec):
        diffs.append(f"trial count {len(a_rec)} vs {len(b_rec)}")
    for x, y in zip(a_rec, b_rec):
        sx, sy = strip(x), strip(y)
        if sx != sy:
            keys = sorted(k for k in set(sx) | set(sy) if sx.get(k) != sy.get(k))
            diffs.append(f"trial {x.get('scenario', x.get('episode'))}: {', '.join(keys[:8])}")
    return diffs


def run_once(isaac: str, port: int, manifest: Path, split: str, render: str, out: Path) -> tuple[int, float]:
    from shelf_local_eval import isaac_env, stream

    cmd = ["cmd", "/c", isaac, "shelf_local_sim.py", "--headless", "--mode", "policy", "--port", str(port),
           "--scenarios", str(manifest), "--split", split, "--render", render,
           "--results-json", str(out / f"{render}.jsonl"), "--obs-log", str(out / f"{render}.obs.jsonl")]
    t0 = time.time()
    code = stream(subprocess.Popen(cmd, cwd=str(HERE), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   env=isaac_env()))
    return code, time.time() - t0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--isaac", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--scenarios", required=True, help="scenario manifest (json) or scenario-set folder")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    from shelf_local_eval import free_port, kill_tree

    scenes = pick_scenes(Path(a.scenarios), a.split, a.n, a.seed)
    if not scenes:
        print("[parity] no feasible scenes", file=sys.stderr)
        return 4
    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        manifest = out / "scenes.json"
        manifest.write_text(json.dumps({"scenarios": scenes}), encoding="utf-8")
        port = free_port()
        log = out / "server.log"
        server = subprocess.Popen([sys.executable, "-u", "policy_server.py", "--checkpoint", a.checkpoint, "--port",
                                   str(port), "--noise", "fixed"], cwd=str(HERE), stdout=open(log, "wb"),
                                  stderr=subprocess.STDOUT)
        try:
            for _ in range(300):
                if b"listening" in log.read_bytes() or server.poll() is not None:
                    break
                time.sleep(1)
            if b"listening" not in log.read_bytes():
                print(f"[parity] policy server did not start:\n{log.read_text(errors='replace')[-1500:]}")
                return 4
            times = {}
            for render in ("always", "on-demand"):
                code, times[render] = run_once(a.isaac, port, manifest, a.split, render, out)
                if code != 0:
                    print(f"[parity] --render {render} failed (exit {code})")
                    return 4
            diffs = compare(read_jsonl(out / "always.obs.jsonl"), read_jsonl(out / "on-demand.obs.jsonl"),
                            read_jsonl(out / "always.jsonl"), read_jsonl(out / "on-demand.jsonl"))
        finally:
            kill_tree(server)
    ratio = times["always"] / max(times["on-demand"], 1e-9)
    print(json.dumps({"scenes": len(scenes), "parity": not diffs, "differences": diffs,
                      "wall_s": {k: round(v, 1) for k, v in times.items()}, "speedup": round(ratio, 2)}))
    return 0 if not diffs else 1


if __name__ == "__main__":
    sys.exit(main())
