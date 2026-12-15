"""Dataset job of task `shelfpicking_local_data` (spec 008), started from `shelf_pipeline.py` (left unchanged):
record expert demos with `shelf_local_sim.py`, convert to LeRobot, write coverage (`meta/scope.json`) and the run
summary over every expert attempt with failure classes (`meta/run_summary.json`, FR-013).

    python shelf_local_pipeline.py --isaac <isaac>/python.bat --raw <root>/datasets/raw/X --out <root>/datasets/lerobot/X
        --repo-id local/X --demos 60 --seed-base 0 --ranges '{"visual": [25, 75], ...}'
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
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


def isaac_env() -> dict:
    """Environment for Isaac children: a Microsoft Store Python parent sets PYTHONUSERBASE, so Isaac's own Python 3.12 would
    load the user's site-packages (numpy 1.26) over its bundled numpy and its core extensions fail to import."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONUSERBASE", "PYTHONPATH", "PYTHONHOME")}
    env["PYTHONNOUSERSITE"] = "1"
    return env


def run(cmd: list[str], cwd: Path) -> int:
    print("[pipeline] $ " + " ".join(cmd), flush=True)
    env = isaac_env() if cmd[:2] == ["cmd", "/c"] else None
    p = subprocess.Popen(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
    assert p.stdout is not None
    for line in iter(p.stdout.readline, b""):
        text = line.decode("utf-8", errors="replace")
        # Isaac prints thousands of [Warning] lines; the job log keeps ours and errors
        if text.startswith(("[expert]", "[dagger]", "[eval]", "[sim]", "[pipeline]", "Traceback", "[convert]")) or "Error" in text:
            sys.stdout.write(text)
            sys.stdout.flush()
    return p.wait()


def start_policy_server(checkpoint: str, log: Path) -> tuple[subprocess.Popen, int]:
    """dagger: the checkpoint's policy server (policy_server.py, as shelf_local_eval.py), one for every sim restart."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = subprocess.Popen([sys.executable, "-u", "policy_server.py", "--checkpoint", checkpoint, "--port", str(port)],
                              cwd=str(HERE), stdout=open(log, "wb"), stderr=subprocess.STDOUT)
    for _ in range(300):
        if b"listening" in log.read_bytes() or server.poll() is not None:
            break
        time.sleep(1)
    if b"listening" not in log.read_bytes():
        kill_tree(server)
        tail = log.read_text(errors="replace")[-1500:]
        raise SystemExit(f"[pipeline] policy server did not start: {tail}")
    print(f"[pipeline] policy server ready on {port}: {checkpoint}", flush=True)
    return server, port


def kill_tree(p: subprocess.Popen) -> None:
    subprocess.call(["taskkill", "/F", "/T", "/PID", str(p.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def coverage(raw: Path, ranges: dict, map_version: str) -> dict:
    episodes = []
    for f in sorted(raw.glob("episode_*.npz")):
        with np.load(f) as d:
            meta = json.loads(str(d["meta"]))
        episodes.append({"file": f.name, "seed": meta.get("seed"), "scope": meta.get("scope"),
                         "varied": meta.get("varied", [])})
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


FC_KEYS = ("FC01", "FC02", "FC03", "FC04", "FC05", "FC06", "FC07", "FC08")


def run_summary(attempts: list[dict]) -> dict:
    """Success and failure-class counts over every expert attempt (spec 008 FR-013). Same rule as
    src/services/shelf_local.summarize_run (scripts do not import src): refusals are counted apart, a class is counted
    only over attempts that measured it."""
    rows = [a for a in attempts if a.get("stage") != "refused"]
    fc = {}
    for key in FC_KEYS:
        measured = [a for a in rows if (a.get("fc") or {}).get(key) is not None]
        fc[key] = {"count": sum(1 for a in measured if a["fc"][key]), "measured_n": len(measured)}
    return {"task": "shelfpicking_local_data", "n": len(rows), "k": sum(1 for a in rows if a.get("success")),
            "refused": len(attempts) - len(rows), "fc": fc}


def main(*, record_depth: bool = False) -> int:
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
    ap.add_argument("--shelves", type=int, default=1, help="recorded in the run summary (the sim builds one shelf for now)")
    ap.add_argument("--no-convert", action="store_true",
                    help="data pool (spec 008): keep raw episodes only and write <raw>/pool_index.json; subsets are "
                         "converted later by shelf_local_select.py")
    ap.add_argument("--dart-noise", type=float, default=0.0, help="DART noise for the recorded expert (rad), as the sim")
    ap.add_argument("--min-target-height", type=float, default=0.0, help="record only tall targets (m), as the sim")
    ap.add_argument("--hard-target", action="store_true", help="only scenes with a taller front neighbour, as the sim")
    ap.add_argument("--front-target", type=int, default=-1,
                    help="the K-th front item as the target, as the sim (pairs: one run with 0, one with 1, same seeds)")
    ap.add_argument("--checkpoint", default="",
                    help="DAgger round: pretrained_model dir of the policy that starts each skill (sim --mode dagger); "
                         "the expert takes over and only its part is recorded")
    ap.add_argument("--run-id", default="", help="written into every attempt and episode (dagger: which round)")
    a = ap.parse_args()

    raw, out = Path(a.raw), Path(a.out)
    if out.exists():
        print(f"[pipeline] {out} already exists; not overwriting", flush=True)
        return 2
    if record_depth and raw.exists() and any(raw.iterdir()):
        ap.error("RGB-D runs require a new or empty --raw directory")
    raw.mkdir(parents=True, exist_ok=True)
    ranges = json.loads(a.ranges)
    # through a file: `cmd /c python.bat` mangles the double quotes of an inline JSON argument
    ranges_file = raw / "ranges.json"
    ranges_file.write_text(json.dumps(ranges), encoding="utf-8")
    max_attempts = a.max_attempts or 3 * a.demos
    seed, attempts_left, code = a.seed_base, max_attempts, 0
    server, mode = None, ["--mode", "record"]
    if a.checkpoint:
        server, port = start_policy_server(a.checkpoint, raw / "policy_server.log")
        mode = ["--mode", "dagger", "--port", str(port)]
    # Isaac can die mid-run (2026-12-01: PhysX "CUDA error 999" after 12 episodes); resume from the next seed for the
    # remaining demos, up to RESTARTS times, instead of converting a fraction and calling it done.
    for run_no in range(1 + RESTARTS):
        n = len(list(raw.glob("episode_*.npz")))
        if n >= a.demos or attempts_left <= 0:
            break
        if run_no:
            print(f"[pipeline] recording stopped early (exit {code}, {n}/{a.demos} demos); restart {run_no}/{RESTARTS} "
                  f"from seed {seed}", flush=True)
        sim = ["cmd", "/c", a.isaac, "shelf_local_sim.py", "--headless", *mode, "--tool", a.tool,
               "--record", str(raw), "--episodes", str(attempts_left), "--target-demos", str(a.demos - n),
               "--seed", str(seed), "--results-json", str(raw / "attempts.jsonl"), "--ranges", f"@{ranges_file}"]
        if record_depth:
            sim += ["--record-depth"]
        if a.dart_noise > 0:
            sim += ["--dart-noise", str(a.dart_noise)]
        if a.min_target_height > 0:
            sim += ["--min-target-height", str(a.min_target_height)]
        if a.hard_target:
            sim += ["--hard-target"]
        if a.front_target >= 0:
            sim += ["--front-target", str(a.front_target)]
        if a.run_id:
            sim += ["--run-id", a.run_id]
        code = run(sim, HERE)
        done = attempted_seeds(raw / "attempts.jsonl")
        if done:
            seed = max(done) + 1
            attempts_left = max_attempts - len(done)
    if server is not None:
        kill_tree(server)
    n = len(list(raw.glob("episode_*.npz")))
    print(f"[pipeline] recording exit {code}: {n} demos saved (asked {a.demos})", flush=True)
    if n == 0:
        return code or 1
    short = n < a.demos

    if a.no_convert:
        cov = coverage(raw, ranges, "local-map-v1")
        (raw / "pool_index.json").write_text(json.dumps(cov, indent=1), encoding="utf-8")
        print(f"[pipeline] pool: {cov['episodes']} raw episodes indexed in pool_index.json", flush=True)
        if short:
            print(f"[pipeline] FAILED: only {n}/{a.demos} demos after {RESTARTS} restarts", flush=True)
            return 1
        return 0

    robot_type = "franka_fr3_gripper_isaac" if a.tool == "gripper" else "franka_fr3_suction_isaac"
    conv = [sys.executable, "-u", "npz_to_lerobot.py", "--raw", str(raw), "--out", str(out), "--repo-id", a.repo_id,
            "--robot-type", robot_type, "--vcodec", a.vcodec]
    if record_depth:
        conv += ["--extras", "depth", "--depth-camera", "wrist", "--depth-range", "0.04,0.8", "--skip-stale-start", "0"]
    code = run(conv, HERE)
    if code != 0 or not (out / "meta" / "info.json").is_file():
        print(f"[pipeline] convert failed (exit {code})", flush=True)
        return code or 1

    cov = coverage(raw, ranges, "local-map-v1")
    (out / "meta" / "scope.json").write_text(json.dumps(cov, indent=1), encoding="utf-8")
    attempts = []
    for line in (raw / "attempts.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            attempts.append(json.loads(line))
        except ValueError:
            continue
    (out / "meta" / "run_summary.json").write_text(json.dumps(run_summary(attempts), indent=1), encoding="utf-8")
    print(f"[pipeline] done: {cov['episodes']} episodes, {cov['attempts_refused']} refused, "
          f"{cov['attempts_failed']} failed; coverage in meta/scope.json", flush=True)
    if short:  # the dataset is kept, but the job must not read as a success
        print(f"[pipeline] FAILED: only {n}/{a.demos} demos after {RESTARTS} restarts (see the Isaac errors above)",
              flush=True)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
