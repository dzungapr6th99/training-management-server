"""Screening / extra-trial job of task `shelfpicking_local_data` (spec 008), started from `shelf_eval.py` (unchanged):
make sure every suite has enough unused feasible scenes (extending the scenario set slot by slot), then replay them with a
checkpoint (or the scripted expert as baseline) and write one trial record per scene. The backend pools the records.

    python shelf_local_eval.py --isaac <isaac>/python.bat --bench-dir <b>/v1/dev --version v1 --split dev
        --suites E01:20,E07:20,F01:5 --skip-used used.json --results run.jsonl --run-id R [--checkpoint <pretrained_model>]

Fault injection F01–F04 (as `shelf_eval.py` on dev): the E01 scenes are replayed through `PerturbProxy` between the sim and
the policy server (F01 action delay, F02 image blur + noise, F03 joint + action noise, F04 empty instruction). Records get
suite F0x and scenario id `F0x:<E01 id>`, so they never overwrite an E01 trial when pooled. Needs --checkpoint.

Object-pose stress P01 / P02 (shelf_local_pose.py): the E01 scenes are replayed with the target's pose changed in the sim
(P01; P02 several items, test only); records get suite P0x and scenario id `P0x:<E01 id>` the same way. Any controller.

With a checkpoint's train ranges the backend plans F0x / P0x like E01 (`--trial-plan` items of suite F0x / P0x: a saved
layout with noise drawn inside the train ranges, id `id:F0x:<layout>`), so a checkpoint trained away from the saved values
still gets them; without (expert, baselines, old checkpoints) the saved E01 scenes are replayed as before.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from mhh_paths import ROOT as STUDIO_ROOT

HERE = Path(__file__).resolve().parent
REPO_ROOT = STUDIO_ROOT
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
FAULT_BASE = "E01"
BASELINE_SUITES = ("B01", "B02")  # src/services/shelf_local.BASELINE_SUITES
POSE_SUITES = ("P01", "P02")  # src/services/shelf_local.POSE_SUITES (shelf_local_pose.py)


def read_scenes(bench: Path, suite: str) -> list[dict]:
    f = bench / "scenes" / f"{suite}.jsonl"
    out = []
    for line in (f.read_text(encoding="utf-8").splitlines() if f.is_file() else []):
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def isaac_env() -> dict:
    """Environment for Isaac children: a Microsoft Store Python parent sets PYTHONUSERBASE, so Isaac's own Python 3.12 would
    load the user's site-packages (numpy 1.26) over its bundled numpy and its core extensions fail to import."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONUSERBASE", "PYTHONPATH", "PYTHONHOME")}
    env["PYTHONNOUSERSITE"] = "1"
    if os.environ.get("ROS_RCLPY_PATH"):  # Jetson Check: Isaac's bundled rclpy (isaacsim.ros2.core), set by the job
        env["PYTHONPATH"] = os.environ["ROS_RCLPY_PATH"]
    return env


def stream(p: subprocess.Popen) -> int:
    assert p.stdout is not None
    for line in iter(p.stdout.readline, b""):
        text = line.decode("utf-8", errors="replace")
        if text.startswith(("[eval]", "[expert]", "[classic_bt]", "[hybrid_bt]", "[sim]", "[shelf-eval]", "[scenarios]",
                            "Traceback")) or "Error" in text:
            sys.stdout.write(text)
            sys.stdout.flush()
    return p.wait()


def kill_tree(p: subprocess.Popen) -> None:
    subprocess.call(["taskkill", "/F", "/T", "/PID", str(p.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def replay_pick(suite: str, m: int, used: set[str], items: list[dict] | None, td: Path) -> tuple[list[str], bool]:
    """Scene pick of one fault / pose launch: the backend's planned trials of that suite (noise inside the train ranges,
    their ids carry the suite already), or the E01 scenes this suite has not used yet. Returns (args, planned)."""
    if items is not None:
        own = [x for x in items if x.get("suite") == suite]
        if own:
            sub = td / f"plan_{suite}.json"
            sub.write_text(json.dumps(own, ensure_ascii=False), encoding="utf-8")
            return ["--trial-plan", str(sub)], True
    skip = td / "skip.json"
    skip.write_text(json.dumps(sorted(u.split(":", 1)[1] for u in used if u.startswith(f"{suite}:"))), encoding="utf-8")
    return ["--trials-per-suite", f"{FAULT_BASE}:{m}", "--skip-used", str(skip)], False


def run_faults(a, base_sim: list[str], faults: dict[str, int], used: set[str], port: int,
               items: list[dict] | None = None) -> int:
    """F01–F04 through PerturbProxy (fault profiles and protocol of `shelf_eval.py` on dev), one sim launch per fault."""
    from shelf_eval import FAULT_PROFILES, _fault_protocol
    from src.services.eval_proxy import PerturbProxy

    proxy = PerturbProxy(_fault_protocol(), port, exec_steps=a.exec_steps)
    proxy.start()
    try:
        for fid, m in faults.items():
            if fid not in FAULT_PROFILES:
                print(f"[shelf-eval] unknown fault suite {fid}; skipped", flush=True)
                continue
            proxy.set_suite(FAULT_PROFILES[fid], Path(a.results).with_suffix(f".{fid}.proxy.jsonl"))
            with tempfile.TemporaryDirectory() as td:
                pick, planned = replay_pick(fid, m, used, items, Path(td))
                tmp = Path(td) / "fault.jsonl"
                f_sim = [*base_sim, *pick, "--results-json", str(tmp), "--mode", "policy", "--port", str(proxy.port),
                         "--exec-steps", str(a.exec_steps), *(["--media-suite", fid] if a.media_dir else [])]
                print(f"[shelf-eval] fault suite {fid} ({m} trials) via proxy :{proxy.port}", flush=True)
                code = stream(subprocess.Popen(f_sim, cwd=str(HERE), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                               env=isaac_env()))
                if tmp.exists():
                    with Path(a.results).open("a", encoding="utf-8") as out:
                        for raw in tmp.read_text(encoding="utf-8").splitlines():
                            if not raw.strip():
                                continue
                            rec = json.loads(raw)
                            if rec.get("suite_stop"):  # early-stop record of the replayed base suite
                                rec["suite_stop"] = fid
                            rec.update(suite=fid, fault=fid)
                            if rec.get("scenario") and not planned:
                                rec["scenario"] = f"{fid}:{rec['scenario']}"
                            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if code != 0:
                    return code
    finally:
        proxy.stop()
    return 0


def run_poses(a, base_sim: list[str], mode_args: list[str], poses: dict[str, int], used: set[str],
              items: list[dict] | None = None) -> int:
    """P01 / P02: the E01 scenes replayed with --pose-stress (the sim changes the pose after placing the scene), one sim
    launch per suite, with the run's own controller (no proxy: any controller). Warnings only, so no early-stop rounds:
    a stopped suite would read as a verdict."""
    if "--round" in base_sim:
        i = base_sim.index("--round")
        base_sim = base_sim[:i] + base_sim[i + 4:]  # --round N --stop-below T
    for pid, m in poses.items():
        with tempfile.TemporaryDirectory() as td:
            pick, planned = replay_pick(pid, m, used, items, Path(td))
            tmp = Path(td) / "pose.jsonl"
            p_sim = [*base_sim, *pick, "--results-json", str(tmp), "--pose-stress", pid, *mode_args,
                     *(["--media-suite", pid] if a.media_dir else [])]
            print(f"[shelf-eval] pose suite {pid} ({m} trials)", flush=True)
            code = stream(subprocess.Popen(p_sim, cwd=str(HERE), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                           env=isaac_env()))
            if tmp.exists():
                with Path(a.results).open("a", encoding="utf-8") as out:
                    for raw in tmp.read_text(encoding="utf-8").splitlines():
                        if not raw.strip():
                            continue
                        rec = json.loads(raw)
                        if rec.get("suite_stop"):  # early-stop record of the replayed base suite
                            rec["suite_stop"] = pid
                        rec["suite"] = pid
                        if rec.get("scenario") and not planned:
                            rec["scenario"] = f"{pid}:{rec['scenario']}"
                        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if code != 0:
                return code
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--isaac", required=True)
    ap.add_argument("--bench-dir", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--skip-used", default="")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--checkpoint", default="", help="pretrained_model dir; empty = the scripted expert (baseline)")
    ap.add_argument("--baseline", choices=["classic_bt", "hybrid_bt"], default=None,
                    help="run a PRD baseline (BT + hand-written skill on the wrist RGB-D camera; hybrid_bt adds the VLM) "
                         "instead of a checkpoint or the expert")
    ap.add_argument("--results", required=True, help="jsonl, one record per scene (appended: a re-run keeps the last)")
    ap.add_argument("--suites", required=True, help="S1:M1,S2:M2 trials per suite")
    ap.add_argument("--trial-plan", default="",
                    help="spec 009: JSON list of trials (saved layout + noise) built by the backend; replaces the scene "
                         "pick of the non-fault suites (no scene building)")
    ap.add_argument("--exec-steps", type=int, default=10)
    ap.add_argument("--smooth", choices=["none", "blend", "ensemble"], default="blend",
                    help="checkpoint runs: forwarded to shelf_local_sim.py (chunk smoothing); default as the robot-agent")
    ap.add_argument("--blend-steps", type=int, default=8)
    # spec 009: forwarded to shelf_local_sim.py
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--stop-below", type=float, default=None)
    ap.add_argument("--end-at-handover", action="store_true")
    ap.add_argument("--render", choices=["always", "on-demand"], default="always")
    ap.add_argument("--expert-range", default="")
    # trial videos, sampled (shelf_local_video.py): forwarded to every sim launch of the job
    ap.add_argument("--media-dir", default="")
    ap.add_argument("--media-quota", default="")
    ap.add_argument("--media-label", default="")
    ap.add_argument("--early-stop-e01", action="store_true")
    ap.add_argument("--early-stop-threshold", type=float, default=0.8)
    # Jetson Check: the checkpoint's bundle runs on the Jetson's robot-agent; no policy server here (forwarded to the sim)
    ap.add_argument("--agent-url", default="")
    ap.add_argument("--agent-profile", default="")
    ap.add_argument("--agent-version", default="")
    ap.add_argument("--agent-namespace", default="franka_sim")
    a = ap.parse_args()

    if sum(map(bool, (a.baseline, a.checkpoint, a.agent_url))) > 1:
        ap.error("--baseline, --checkpoint and --agent-url are different controllers: pass one")
    Path(a.results).parent.mkdir(parents=True, exist_ok=True)
    every = {s: int(m) for s, m in (x.split(":") for x in a.suites.split(","))}
    # B01 / B02 name "classic_bt / hybrid_bt on the E01 scenes": that is the baseline's own run (--baseline, label
    # classic_bt / hybrid_bt), whose E01 suite is those scenes. Run inside a checkpoint's job they would be stored as
    # the checkpoint's suites, so they are never run here.
    skipped = [s for s in every if s in BASELINE_SUITES]
    if skipped:
        print(f"[shelf-eval] {', '.join(skipped)} skipped: run the baseline itself (model classic_bt / hybrid_bt), its "
              f"{FAULT_BASE} suite is the same scenes", flush=True)
        every = {s: m for s, m in every.items() if s not in BASELINE_SUITES}
    plan = {s: m for s, m in every.items() if not s.startswith("F") and s not in POSE_SUITES}
    faults = {s: m for s, m in every.items() if s.startswith("F")}
    poses = {s: m for s, m in every.items() if s in POSE_SUITES}
    used = set(json.loads(Path(a.skip_used).read_text(encoding="utf-8"))) if a.skip_used else set()
    need = {}  # feasible scenes each suite must have: the used ones plus this run's trials
    for s, m in ({} if a.trial_plan else plan).items():
        scenes = read_scenes(Path(a.bench_dir), s)
        free = [x for x in scenes if x.get("feasible") and x["id"] not in used]
        if len(free) < m:
            need[s] = sum(1 for x in scenes if x.get("feasible")) + (m - len(free))
    plan_items = json.loads(Path(a.trial_plan).read_text(encoding="utf-8")) if a.trial_plan else None
    planned = {x.get("suite") for x in plan_items or []}
    base = read_scenes(Path(a.bench_dir), FAULT_BASE)
    for f, m in {s: m for s, m in {**faults, **poses}.items() if s not in planned}.items():
        # a fault / pose suite without planned trials replays E01 scenes it has not used yet
        free = [x for x in base if x.get("feasible") and f"{f}:{x['id']}" not in used]
        if len(free) < m:
            need[FAULT_BASE] = max(need.get(FAULT_BASE, 0), sum(1 for x in base if x.get("feasible")) + (m - len(free)))
    for s, n in need.items():  # extend the scenario set first (same slots, same scenes for everyone)
        print(f"[shelf-eval] {s}: building scenes until {n} feasible", flush=True)
        code = stream(subprocess.Popen(["cmd", "/c", a.isaac, "shelf_local_sim.py", "--headless", "--mode", "scenarios",
                                        "--bench-dir", a.bench_dir, "--version", a.version, "--split", a.split,
                                        "--suites", s, "--until-feasible", str(n)],
                                       cwd=str(HERE), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=isaac_env()))
        if code != 0:
            print(f"[shelf-eval] scenario build failed (exit {code})", flush=True)
            return code
    base_sim = ["cmd", "/c", a.isaac, "shelf_local_sim.py", "--headless", "--bench-dir", a.bench_dir, "--split", a.split,
                "--run-id", a.run_id]
    if a.expert_range:
        base_sim += ["--expert-range", a.expert_range]
    if a.media_dir:
        base_sim += ["--media-dir", a.media_dir, "--media-quota", a.media_quota, "--media-label", a.media_label]
    if a.round and a.stop_below is not None:
        base_sim += ["--round", str(a.round), "--stop-below", f"{a.stop_below:g}"]
    if a.checkpoint or a.agent_url:  # the expert baseline always renders and always runs the controller
        base_sim += ["--render", a.render] + (["--end-at-handover"] if a.end_at_handover else [])
    port = 0
    server = None
    if a.checkpoint:
        port = free_port()
        log = Path(a.results).with_suffix(".server.log")
        server = subprocess.Popen([sys.executable, "-u", "policy_server.py", "--checkpoint", a.checkpoint, "--port",
                                   str(port)], cwd=str(HERE), stdout=open(log, "wb"), stderr=subprocess.STDOUT)
        for _ in range(300):
            if b"listening" in log.read_bytes() or server.poll() is not None:
                break
            time.sleep(1)
        if b"listening" not in log.read_bytes():
            print(f"[shelf-eval] policy server did not start:\n{log.read_text(errors='replace')[-1500:]}", flush=True)
            kill_tree(server)
            return 4
        print(f"[shelf-eval] policy server ready on {port}", flush=True)
    # every sim launch below (whole plan, or the E01 pass and the rest pass of --early-stop-e01) gets the same mode:
    # a checkpoint run must never fall back to the sim's default (the scripted expert)
    smooth = ["--smooth", a.smooth, "--blend-steps", str(a.blend_steps)]  # explicit, "none" included
    mode_args = (["--mode", "policy", "--port", str(port), "--exec-steps", str(a.exec_steps), *smooth] if a.checkpoint
                 else ["--mode", "policy", "--agent-url", a.agent_url, "--agent-profile", a.agent_profile,
                       "--agent-version", a.agent_version, "--agent-namespace", a.agent_namespace,
                       "--exec-steps", str(a.exec_steps)] if a.agent_url
                 else ["--mode", a.baseline] if a.baseline else ["--mode", "expert"])
    def run_sim(suites: set[str] | None, td: Path) -> int:
        """Run the non-fault suites in `suites` (None = the whole plan); 0 when there is nothing to run."""
        if plan_items is not None:
            items = [x for x in plan_items if x.get("suite") in (plan if suites is None else suites)]
            if not items:
                return 0
            if len(items) == len(plan_items):
                pick = ["--trial-plan", a.trial_plan]
            else:
                sub = td / f"plan_{'_'.join(sorted(suites or plan))}.json"
                sub.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
                pick = ["--trial-plan", str(sub)]
        else:
            sub_plan = {s: m for s, m in plan.items() if suites is None or s in suites}
            if not sub_plan:
                return 0
            pick = ["--trials-per-suite", ",".join(f"{s}:{m}" for s, m in sub_plan.items())]
            if a.skip_used:
                pick += ["--skip-used", a.skip_used]
        cmd = [*base_sim, *pick, "--results-json", a.results, *mode_args]
        print("[shelf-eval] $ " + " ".join(cmd), flush=True)
        return stream(subprocess.Popen(cmd, cwd=str(HERE), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       env=isaac_env()))

    def base_passed() -> bool:
        """E01 pass rate of this run, counted like the sim's rounds: in-range trials only, the last record per scenario,
        handover success when the run ends at handover."""
        last: dict[str, dict] = {}
        path = Path(a.results)
        for raw in (path.read_text(encoding="utf-8").splitlines() if path.is_file() else []):
            try:
                rec = json.loads(raw)
            except ValueError:
                continue
            if (rec.get("suite") == FAULT_BASE and rec.get("run_id") == a.run_id
                    and rec.get("part", "id") == "id"):
                last[str(rec.get("scenario", rec.get("episode")))] = rec
        rows = list(last.values())
        ok = sum(1 for r in rows if ((r.get("handover") or {}).get("ok") if a.end_at_handover else r.get("success")))
        if not rows or ok / len(rows) < a.early_stop_threshold:
            rate = f"{ok}/{len(rows)}" if rows else "no trials"
            print(f"[shelf-eval] early stop: {FAULT_BASE} {rate} below {a.early_stop_threshold:.0%}; "
                  "remaining suites, fault and pose suites skipped", flush=True)
            return False
        return True

    try:
        code = 0
        early_stopped = False
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            if a.early_stop_e01 and FAULT_BASE in plan and (len(plan) > 1 or faults or poses):
                code = run_sim({FAULT_BASE}, td)
                if code == 0 and not base_passed():
                    early_stopped = True
                elif code == 0:
                    code = run_sim(set(plan) - {FAULT_BASE}, td)
            elif plan:
                code = run_sim(None, td)
        if code == 0 and not early_stopped and faults:
            if not a.checkpoint:  # also the Jetson Check: the fault proxy sits on the policy server's socket
                print("[shelf-eval] fault suites need --checkpoint (the expert and the baselines do not use the policy server); skipped",
                      flush=True)
            else:
                code = run_faults(a, base_sim, faults, used, port, plan_items)
        if code == 0 and not early_stopped and poses:
            code = run_poses(a, base_sim, mode_args, poses, used, plan_items)
    finally:
        if server is not None:
            kill_tree(server)
    print(f"[shelf-eval] done (exit {code})", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
