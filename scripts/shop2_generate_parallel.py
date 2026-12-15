"""Collect successful Shop2 reach episodes (head RGB + depth + scene labels), one headless Isaac Sim per item type.

Uses the approved v2 expert settings (the switches stored in fr2_cases_shop2_v2_single.json, plus light randomisation)
and `--layout half`, the layout of the v1/v2 training data. 2026-12-09: a codex rewrite used `--layout rand` (the
benchmark layout: 3-6 items per type packed into a zone) without the grasp/friction switches; 0 of ~110 seeds passed.

Each worker loops over item types round-robin, `--tries-per-run` seeds at a time, until every type has its quota.
Output: <out>/<item>/episode_*.npz, <out>/<item>/attempts.jsonl, <out>/<item>/sim.log; progress in <out>/progress.json.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from mhh_paths import ROOT as STUDIO_ROOT

TARGETS = ("coca_cola", "pepsi", "lime_soda", "milk_carton", "snack_box", "yakult", "brown_coffee")
# water_bottle: no working grasp yet (2026-12-09), left out on purpose
SEEDS_PER_TARGET = 4_000  # item blocks 10000..37999: the src app wants train seeds in 0-39999
SIM = Path(__file__).with_name("shop2_sim.py")
EMBODIMENT = STUDIO_ROOT / "robot-resource/yellowarm_orca_dual_u8_pantilt/embodiment_pan_tilt.yaml"
# SHOP2_GEN_EMBODIMENT: another robot (2026-12-12: the U8 forearm version with yellowarm_joint6, robot-resource/
# yellowarm_orca_dual_u8_forearm/embodiment_forearm.yaml). Unset = the pan/tilt robot of the v1-v3 data.
EMBODIMENT = Path(os.environ.get("SHOP2_GEN_EMBODIMENT", "").strip() or EMBODIMENT)
# SHOP2_GEN_COUNTER_TOP: counter height (m), 1.10 for the v1-v3 data; the forearm robot (hand 17 cm further from joint5)
# clears the counter on side grasps from 1.00 m (FK clearance scan 2026-12-12)
SWITCHES = {  # = fr2_cases_shop2_v2_single.json "switches" + SHOP2_LIGHT_RAND (all v2 generation runs)
    "STUDIO_DUAL_EMBODIMENT": str(EMBODIMENT),
    "SHOP2_SIDE_V": "1", "SHOP2_SIDE_UPRIGHT": "1", "SHOP2_LIGHT_RAND": "1",
    "SHOP2_TOP_KEYS": "snack_box,milk_carton,brown_coffee,yakult",
    "SHOP2_YAKULT_TRIPOD": "1", "SHOP2_TRIPOD_KEYS": "yakult,brown_coffee",
    "SHOP2_SNACK_GRASP": "4m", "SHOP2_SNACK_HEADING_RETRY": "1", "SHOP2_NO_SIDE_KEYS": "snack_box",
    "SHOP2_PLAN_MEASURED": "1", "SHOP2_GRASP_BY_WIDTH": "1", "SHOP2_ITEM_FRICTION": "1.0",
    # user 2026-12-09: target closer than 3 cm to another item and the preferred grasp failed -> the same seed again
    # with the other grasp (top <-> side); the first OK run is kept
    "SHOP2_CROWD_RETRY": "1", "SHOP2_CROWD_GAP": "0.03",
    "PYTHONIOENCODING": "utf-8",
}


def count(folder):
    return sum(1 for f in folder.glob("episode_*.npz") if re.fullmatch(r"episode_\d+\.npz", f.name))  # not *.perception.npz


NO_REACH = "no wanted item in reach in this layout"
LAUNCH = threading.Lock()  # one sim starts at a time (VRAM budget check, start-up memory ramp)


def gpu_used_gb():
    """VRAM in use on GPU 0 (GB), None without nvidia-smi."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        return float(out.splitlines()[0]) / 1024.0
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def fail_streak(folder):
    """failed expert runs in a row at the end of attempts.jsonl (seeds with no target in reach are not counted)."""
    path = folder / "attempts.jsonl"
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    n = 0
    for r in reversed([r for r in rows if r.get("fail_reason") != NO_REACH]):
        if r.get("ok"):
            break
        n += 1
    return n


def attempts(folder):
    """(next seed, attempted seeds that reached the expert, OK) from attempts.jsonl."""
    path = folder / "attempts.jsonl"
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    ran = [r for r in rows if r.get("fail_reason") != NO_REACH]
    nxt = max((int(r["seed"]) for r in rows if "seed" in r), default=None)
    return nxt, len(ran), sum(bool(r.get("ok")) for r in rows)


def collect_batch(args, target, quota):
    """One turn of `target`: True = quota reached, False = more turns, "stopped" = given up (STOPPED file)."""
    folder = args.out / target
    folder.mkdir(parents=True, exist_ok=True)
    if count(folder) >= quota:
        return True
    if (folder / "STOPPED").exists():
        return "stopped"
    if args.max_fail_streak and fail_streak(folder) >= args.max_fail_streak:
        return stop_target(folder, target, f"{fail_streak(folder)} expert runs failed in a row")
    free_gb = shutil.disk_usage(args.out).free / 1e9
    if free_gb < args.min_free_gb:  # ~0.33 GB per episode
        raise RuntimeError(f"only {free_gb:.0f} GB free on the output drive (< {args.min_free_gb})")
    # --machine k of --machines n: each machine gets its own slice of the item's seed block (no shared seeds)
    block = SEEDS_PER_TARGET // args.machines
    seed_start = args.seed_base + TARGETS.index(target) * SEEDS_PER_TARGET + args.machine * block
    last, _, _ = attempts(folder)
    next_seed = seed_start if last is None else last + 1
    if next_seed + args.tries_per_run > seed_start + block:
        raise RuntimeError(f"{target}: seed block {seed_start}..{seed_start + block - 1} used up")
    env = dict(os.environ, **SWITCHES, SHOP2_TARGETS=target)
    command = [str(args.isaac_python), "-u", str(SIM), "--headless", "--reach", "--depth-memory", "--scene-labels",
               "--counter-top", os.environ.get("SHOP2_GEN_COUNTER_TOP", "1.10"), "--layout", "half", "--grasp", "auto", "--seed", str(next_seed),
               "--episodes", str(quota), "--tries", str(args.tries_per_run), "--record", str(folder),
               "--results-json", str(folder / "attempts.jsonl"), "--resume"]
    t0 = time.time()
    with (folder / "sim.log").open("ab") as log:
        with LAUNCH:  # --max-vram-gb: start only when one more sim fits, then let its memory ramp up
            if args.max_vram_gb:
                while True:
                    used = gpu_used_gb()
                    if used is None:
                        print("[vram] nvidia-smi not available: --max-vram-gb is not enforced", flush=True)
                        break
                    if used + args.vram_per_sim <= args.max_vram_gb:
                        break
                    print(f"[vram] {used:.1f} GB in use, {target} waits (limit {args.max_vram_gb} GB)", flush=True)
                    time.sleep(30)
            proc = subprocess.Popen(command, cwd=SIM.parent, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=os.name == "posix")  # python.sh is a wrapper: kill its whole group
            if args.max_vram_gb:
                time.sleep(args.ramp_s)
        stopped = None
        while proc.poll() is None:
            time.sleep(20)
            if args.max_fail_streak and fail_streak(folder) >= args.max_fail_streak:
                os.killpg(proc.pid, 9) if os.name == "posix" else proc.kill()  # the run in progress is lost; the streak is over finished runs only
                proc.wait()
                stopped = stop_target(folder, target, f"{fail_streak(folder)} expert runs failed in a row")
    if attempts(folder)[0] is None and not stopped:  # broken set-up (driver, files): do not restart it forever
        raise RuntimeError(f"the sim ended before its first seed, see {folder / 'sim.log'}")
    _, ran, ok = attempts(folder)
    print(f"[{time.strftime('%H:%M')}] {target}: {count(folder)}/{quota} saved; expert ran {ran}, OK {ok} "
          f"({time.time() - t0:.0f}s this turn)", flush=True)
    return stopped or count(folder) >= quota


def stop_target(folder, target, why):
    """user 2026-12-09: 20 failed seeds in a row -> stop that item type. Delete <item>/STOPPED to resume it."""
    (folder / "STOPPED").write_text(f"{time.strftime('%Y-%m-%d %H:%M')} {why}\n", encoding="utf-8")
    print(f"[{time.strftime('%H:%M')}] {target}: STOPPED ({why}); delete {folder / 'STOPPED'} to resume", flush=True)
    return "stopped"


def write_progress(args, quotas):
    prog = {}
    for t, q in quotas.items():
        _, ran, ok = attempts(args.out / t)
        prog[t] = {"saved": count(args.out / t), "quota": q, "expert_runs": ran, "ok": ok,
                   "fail_streak": fail_streak(args.out / t), "stopped": (args.out / t / "STOPPED").exists()}
    (args.out / "progress.json").write_text(json.dumps(prog, indent=1), encoding="utf-8")
    return prog


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isaac-python", type=Path,
                        default=Path(os.environ.get("ISAAC_PYTHON") or ("D:/Isaac/isaacsim/python.bat" if os.name == "nt"
                                                                         else os.path.expanduser("~/isaacsim/python.sh"))),
                        help="Isaac Sim launcher (python.bat / python.sh); env ISAAC_PYTHON")
    parser.add_argument("--machine", type=int, default=0, help="this machine's index (0 = the Windows PC)")
    parser.add_argument("--machines", type=int, default=2, help="machines generating at once (splits the seeds)")
    parser.add_argument("--out", type=Path, required=True, help="output root, one directory per item type")
    parser.add_argument("--min-free-gb", type=float, default=15.0, help="stop when the output drive has less free")
    parser.add_argument("--per-item", type=int, default=40, help="successful episodes per item type")
    parser.add_argument("--workers", type=int, default=3, help="concurrent Isaac Sim processes")
    parser.add_argument("--targets", choices=TARGETS, nargs="+", default=TARGETS)
    parser.add_argument("--seed-base", type=int, default=10_000)
    parser.add_argument("--tries-per-run", type=int, default=40, help="seeds per turn before the worker moves on")
    parser.add_argument("--max-fail-streak", type=int, default=20,
                        help="stop an item type after this many failed expert runs in a row (0 = never)")
    parser.add_argument("--max-vram-gb", type=float, default=0.0,
                        help="start a sim only while GPU 0 use + --vram-per-sim stays under this (0 = no limit)")
    parser.add_argument("--vram-per-sim", type=float, default=3.5, help="GB one sim needs at full load")
    parser.add_argument("--ramp-s", type=float, default=150.0, help="wait after a sim start before the next check")
    args = parser.parse_args()
    if not 0 <= args.machine < args.machines:
        parser.error("--machine must be in 0..--machines-1")
    if not args.isaac_python.is_file():
        parser.error(f"Isaac launcher not found: {args.isaac_python} (set --isaac-python or ISAAC_PYTHON)")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    quotas = {t: args.per_item for t in args.targets}
    pending = [t for t in args.targets if count(args.out / t) < quotas[t] and not (args.out / t / "STOPPED").exists()]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(collect_batch, args, t, quotas[t]): t for t in pending[:args.workers]}
        queue = pending[args.workers:]
        while jobs:
            done, _ = wait(jobs, return_when=FIRST_COMPLETED)
            for job in done:
                t = jobs.pop(job)
                try:
                    finished = job.result()
                except RuntimeError as exc:
                    print(f"[{t}] stopped: {exc}", flush=True)
                    queue.clear()
                    continue
                if finished is False:
                    queue.append(t)  # back of the line: the other items get a turn
                if queue:
                    nxt = queue.pop(0)
                    jobs[pool.submit(collect_batch, args, nxt, quotas[nxt])] = nxt
            write_progress(args, quotas)
    print(json.dumps(write_progress(args, quotas), indent=1), flush=True)


if __name__ == "__main__":
    main()
