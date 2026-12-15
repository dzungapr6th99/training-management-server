"""Shelf-picking dataset job (Chuẩn bị → "Sinh dataset"): record expert demos in Isaac, convert to LeRobot, write coverage.

Runs with the training Python (like the other job scripts); starts Isaac Sim for the recording through `--isaac`.

1. `shelf_pick_sim.py --mode record --target-demos N --ranges <json>`: the scripted expert on seeds from `--seed-base`,
   each episode with its own scene-variation values drawn from the train ranges; only successful picks are saved
   (`<raw>/episode_*.npz`), every attempt is logged (`<raw>/attempts.jsonl`, refusals included).
2. `npz_to_lerobot.py`: the LeRobot dataset under `--out`.
3. `<out>/meta/scope.json`: the ranges asked for, the scene-variation version, and each saved episode's values, so the
   app can show the coverage actually reached (the expert may fail in hard regions and leave them thin).

    python shelf_pipeline.py --isaac F:/Isaac/isaacsim/python.bat --raw <root>/datasets/raw/X --out <root>/datasets/lerobot/X
        --repo-id local/X --demos 300 --seed-base 0 --ranges '{"visual": [25, 75], ...}'
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GROUPS = ("visual", "spatial", "geometry", "physical")
RESTARTS = 3


def attempted_seeds(path: Path) -> list[int]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(int(json.loads(line)["seed"]))
        except (ValueError, KeyError):
            continue
    return out


def run(cmd: list[str], cwd: Path) -> int:
    print("[pipeline] $ " + " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert p.stdout is not None
    for line in iter(p.stdout.readline, b""):
        text = line.decode("utf-8", errors="replace")
        # Isaac prints thousands of [Warning] lines; the job log keeps ours and errors
        if text.startswith(("[expert]", "[sim]", "[pipeline]", "Traceback", "[convert]")) or "Error" in text:
            sys.stdout.write(text)
            sys.stdout.flush()
    return p.wait()


def coverage(raw: Path, ranges: dict, map_version: str) -> dict:
    episodes = []
    for f in sorted(raw.glob("episode_*.npz")):
        with np.load(f) as d:
            meta = json.loads(str(d["meta"]))
        episodes.append({"seed": meta.get("seed"), "scope": meta.get("scope"), "varied": meta.get("varied", [])})
    summary = {}
    for g in GROUPS:
        vals = [e["scope"][g] for e in episodes if e.get("scope") and e["scope"].get(g) is not None]
        summary[g] = {"applied": bool(vals), "min": min(vals) if vals else None, "max": max(vals) if vals else None,
                      "varied_episodes": sum(1 for e in episodes if g in (e.get("varied") or [])),
                      "histogram_0_100_by_10": np.histogram(vals, bins=10, range=(0, 100))[0].tolist() if vals else None}
    attempts = raw / "attempts.jsonl"
    refused = failed = 0
    if attempts.is_file():
        for line in attempts.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("stage") == "refused":
                refused += 1
            elif not r.get("first_attempt_success"):
                failed += 1
    return {"map": map_version, "ranges": ranges, "episodes": len(episodes), "attempts_refused": refused,
            "attempts_failed": failed, "attempts_failed_first_attempt_rule": failed,  # spec 009: same count, rule named
            "groups": summary, "per_episode": episodes}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--isaac", required=True, help="Isaac Sim python (python.bat)")
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--demos", type=int, required=True)
    ap.add_argument("--max-attempts", type=int, default=0, help="default 3 x demos")
    ap.add_argument("--seed-base", type=int, required=True)
    ap.add_argument("--ranges", required=True, help="JSON, as shelf_pick_sim.py --ranges")
    ap.add_argument("--tool", choices=["gripper", "suction"], default="gripper")
    ap.add_argument("--vcodec", default="h264_nvenc")
    a = ap.parse_args()

    raw, out = Path(a.raw), Path(a.out)
    if out.exists():
        print(f"[pipeline] {out} already exists; not overwriting", flush=True)
        return 2
    raw.mkdir(parents=True, exist_ok=True)
    ranges = json.loads(a.ranges)
    # through a file: `cmd /c python.bat` mangles the double quotes of an inline JSON argument
    ranges_file = raw / "ranges.json"
    ranges_file.write_text(json.dumps(ranges), encoding="utf-8")
    max_attempts = a.max_attempts or 3 * a.demos
    seed, attempts_left, code = a.seed_base, max_attempts, 0
    # Isaac can die mid-run (2026-12-01: PhysX "CUDA error 999" after 12 episodes); resume from the next seed for the
    # remaining demos, up to RESTARTS times, instead of converting a fraction and calling it done.
    for run_no in range(1 + RESTARTS):
        n = len(list(raw.glob("episode_*.npz")))
        if n >= a.demos or attempts_left <= 0:
            break
        if run_no:
            print(f"[pipeline] recording stopped early (exit {code}, {n}/{a.demos} demos); restart {run_no}/{RESTARTS} "
                  f"from seed {seed}", flush=True)
        sim = ["cmd", "/c", a.isaac, "shelf_pick_sim.py", "--headless", "--mode", "record", "--tool", a.tool,
               "--record", str(raw), "--episodes", str(attempts_left), "--target-demos", str(a.demos - n),
               "--seed", str(seed), "--results-json", str(raw / "attempts.jsonl"), "--ranges", f"@{ranges_file}"]
        code = run(sim, HERE)
        done = attempted_seeds(raw / "attempts.jsonl")
        if done:
            seed = max(done) + 1
            attempts_left = max_attempts - len(done)
    n = len(list(raw.glob("episode_*.npz")))
    print(f"[pipeline] recording exit {code}: {n} demos saved (asked {a.demos})", flush=True)
    if n == 0:
        return code or 1
    short = n < a.demos

    robot_type = "franka_fr3_gripper_isaac" if a.tool == "gripper" else "franka_fr3_suction_isaac"
    conv = [sys.executable, "-u", "npz_to_lerobot.py", "--raw", str(raw), "--out", str(out), "--repo-id", a.repo_id,
            "--robot-type", robot_type, "--vcodec", a.vcodec]
    code = run(conv, HERE)
    if code != 0 or not (out / "meta" / "info.json").is_file():
        print(f"[pipeline] convert failed (exit {code})", flush=True)
        return code or 1

    cov = coverage(raw, ranges, "map-v1")
    (out / "meta" / "scope.json").write_text(json.dumps(cov, indent=1), encoding="utf-8")
    print(f"[pipeline] done: {cov['episodes']} episodes, {cov['attempts_refused']} refused, "
          f"{cov['attempts_failed']} failed; coverage in meta/scope.json", flush=True)
    if short:  # the dataset is kept, but the job must not read as a success
        print(f"[pipeline] FAILED: only {n}/{a.demos} demos after {RESTARTS} restarts (see the Isaac errors above)",
              flush=True)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
