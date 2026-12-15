"""Shelf-picking evaluation job (Đánh giá / Final Test): replay one split of a scenario manifest with a checkpoint (or the
scripted expert as baseline) and write one record per scene. Verdicts are computed by the backend from these records.

Runs with the training Python. With --checkpoint it starts policy_server.py on a free port (TurboVLA checkpoints hand
off to STUDIO_TURBOVLA_PYTHON as usual), waits for it, runs Isaac in policy mode, then stops the server tree.

    python shelf_eval.py --isaac F:/Isaac/isaacsim/python.bat --manifest <bench>/v1/dev.json --split dev
        --checkpoint <outputs>/.../pretrained_model --results <root>/results/shelf/v1/dev/<label>.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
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

FAULT_PROFILES: dict[str, dict] = {
    "F01": {"factors": {"action_delay": {"where": "proxy", "mode": "ood"}}},
    "F02": {"factors": {"image_blur": {"where": "proxy", "mode": "ood"}, "image_noise": {"where": "proxy", "mode": "ood"}}},
    "F03": {"factors": {"obs_noise": {"where": "proxy", "mode": "ood"}, "action_noise": {"where": "proxy", "mode": "ood"}}},
    "F04": {"factors": {}, "language": {"mode": "empty"}},
}


def _fault_protocol():
    from src.models.eval_protocol import Protocol

    return Protocol.model_validate({
        "task_id": "franka_shelf_pick",
        "version": "1",
        "sim": {"script": "shelf_pick_sim.py", "kind": "original"},
        "seeds": {"test_first": 100000},
        "factors": [
            {"name": "image_noise", "group": "visual", "common": True, "where": "proxy", "min": 0.0, "max": 0.08, "nominal": 0.0, "basis": "proxy fault"},
            {"name": "image_blur", "group": "visual", "common": True, "where": "proxy", "integer": True, "min": 0.0, "max": 3.0, "nominal": 0.0, "basis": "proxy fault"},
            {"name": "obs_noise", "group": "control", "common": True, "where": "proxy", "min": 0.0, "max": 0.05, "nominal": 0.0, "basis": "proxy fault"},
            {"name": "action_noise", "group": "control", "common": True, "where": "proxy", "min": 0.0, "max": 0.05, "nominal": 0.0, "basis": "proxy fault"},
            {"name": "action_delay", "group": "control", "common": True, "where": "proxy", "integer": True, "min": 0.0, "max": 4.0, "nominal": 0.0, "basis": "proxy fault"},
        ],
    })


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def stream(p: subprocess.Popen) -> int:
    assert p.stdout is not None
    for line in iter(p.stdout.readline, b""):
        text = line.decode("utf-8", errors="replace")
        if text.startswith(("[eval]", "[expert]", "[sim]", "[shelf-eval]", "Traceback")) or "Error" in text:
            sys.stdout.write(text)
            sys.stdout.flush()
    return p.wait()


def kill_tree(p: subprocess.Popen) -> None:
    subprocess.call(["taskkill", "/F", "/T", "/PID", str(p.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    out: list[dict] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float | None, float | None]:
    if not n:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--isaac", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--checkpoint", default="", help="pretrained_model dir; empty = the scripted expert (baseline)")
    ap.add_argument("--results", required=True, help="jsonl, one record per scene (appended: a re-run keeps the last)")
    ap.add_argument("--suites", default="")
    ap.add_argument("--exec-steps", type=int, default=10)
    ap.add_argument("--early-stop-e01", action="store_true", help="Chạy E01 trước; nếu không đạt ngưỡng thì dừng sớm")
    ap.add_argument("--threshold", type=float, default=0.8)
    a = ap.parse_args()

    requested = [s.strip() for s in a.suites.split(",") if s.strip()] if a.suites else []
    sim_suites = [s for s in requested if not s.startswith("F")] if requested else []
    fault_suites = [s for s in requested if s in FAULT_PROFILES] if requested else list(FAULT_PROFILES)

    Path(a.results).parent.mkdir(parents=True, exist_ok=True)
    trace_dir = Path(a.results).with_suffix(".traces")
    base_sim = ["cmd", "/c", a.isaac, "shelf_pick_sim.py", "--headless", "--scenarios", a.manifest, "--split", a.split,
                "--trace-dir", str(trace_dir)]
    sim = [*base_sim, "--results-json", a.results] + (["--suites", ",".join(sim_suites)] if sim_suites else [])
    server = None
    port = 0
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
        sim += ["--mode", "policy", "--port", str(port), "--exec-steps", str(a.exec_steps)]
    else:
        sim += ["--mode", "expert"]
    try:
        code = 0
        early_stopped = False
        if a.early_stop_e01 and (not sim_suites or "E01" in sim_suites):
            e01_cmd = [*base_sim, "--results-json", a.results, "--suites", "E01"]
            if a.checkpoint:
                e01_cmd += ["--mode", "policy", "--port", str(port), "--exec-steps", str(a.exec_steps)]
            else:
                e01_cmd += ["--mode", "expert"]
            print("[shelf-eval] [early-stop] running E01 first: " + " ".join(e01_cmd), flush=True)
            code = stream(subprocess.Popen(e01_cmd, cwd=str(HERE), stdout=subprocess.PIPE, stderr=subprocess.STDOUT))
            if code == 0:
                e01_rows = [r for r in _read_jsonl(Path(a.results)) if r.get("suite") == "E01"]
                k = sum(1 for r in e01_rows if r.get("first_attempt_success"))
                n = len(e01_rows)
                if n > 0:
                    _, hi = _wilson(k, n)
                    if hi is not None and hi < a.threshold:
                        print(f"[shelf-eval] [early-stop] E01 không đạt ({k}/{n}, Wilson hi={hi:.2f} < {a.threshold:.2f}) — dừng sớm để tiết kiệm GPU.", flush=True)
                        early_stopped = True
                if not early_stopped:
                    manifest_data = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
                    all_sim = sorted({
                        sc["suite"] for sc in manifest_data.get("scenarios", [])
                        if sc.get("suite") and sc["suite"] != "E01" and (not sim_suites or sc["suite"] in sim_suites)
                    })
                    if all_sim:
                        rest_cmd = [*base_sim, "--results-json", a.results, "--suites", ",".join(all_sim)]
                        if a.checkpoint:
                            rest_cmd += ["--mode", "policy", "--port", str(port), "--exec-steps", str(a.exec_steps)]
                        else:
                            rest_cmd += ["--mode", "expert"]
                        print("[shelf-eval] $ " + " ".join(rest_cmd), flush=True)
                        code = stream(subprocess.Popen(rest_cmd, cwd=str(HERE), stdout=subprocess.PIPE, stderr=subprocess.STDOUT))
        elif not requested or sim_suites:
            print("[shelf-eval] $ " + " ".join(sim), flush=True)
            code = stream(subprocess.Popen(sim, cwd=str(HERE), stdout=subprocess.PIPE, stderr=subprocess.STDOUT))
        if code == 0 and not early_stopped and a.checkpoint and fault_suites:
            from src.services.eval_proxy import PerturbProxy

            proxy = PerturbProxy(_fault_protocol(), port, exec_steps=a.exec_steps)
            proxy.start()
            try:
                for fid in fault_suites:
                    proxy.set_suite(FAULT_PROFILES[fid], Path(a.results).with_suffix(f".{fid}.proxy.jsonl"))
                    with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as tf:
                        tmp_path = Path(tf.name)
                    try:
                        f_sim = [*base_sim, "--results-json", str(tmp_path), "--suites", "E01",
                                 "--mode", "policy", "--port", str(proxy.port), "--exec-steps", str(a.exec_steps)]
                        print(f"[shelf-eval] fault suite {fid} via proxy :{proxy.port}", flush=True)
                        f_code = stream(subprocess.Popen(f_sim, cwd=str(HERE), stdout=subprocess.PIPE, stderr=subprocess.STDOUT))
                        if f_code != 0:
                            code = f_code
                            break
                        if tmp_path.exists():
                            with Path(a.results).open("a", encoding="utf-8") as out_f:
                                for raw in tmp_path.read_text(encoding="utf-8").splitlines():
                                    if not raw.strip():
                                        continue
                                    rec = json.loads(raw)
                                    rec["suite"] = fid
                                    if rec.get("scenario"):
                                        rec["scenario"] = f"{fid}:{rec['scenario']}"
                                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    finally:
                        tmp_path.unlink(missing_ok=True)
            finally:
                proxy.stop()
    finally:
        if server is not None:
            kill_tree(server)
    print(f"[shelf-eval] done (exit {code})", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
