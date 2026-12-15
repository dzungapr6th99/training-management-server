"""Runner của job đánh giá (spec 003, research R8): `python -m src.services.eval_runner --plan <plan.json>`.

Khởi động policy server (`server_cmd` + `--port`), bộ chèn nhiễu (proxy), rồi với mỗi suite chạy sim (`sim_cmd` +
tham số chuẩn + tham số của suite + file nhiễu nếu sim nhận), đọc JSONL kết quả, ghi `suites/<suite>.json` ngay khi xong
(FR-012) và cập nhật `report.json`. Sim / server chết giữa chừng: khởi động lại, chạy tiếp từ seed chưa xong (như
`eval_harness.py`), tối đa `retries` lần. Lệnh server / sim lấy từ kế hoạch (job ghi) nên test thay được bằng script giả.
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

if __package__ in (None, ""):  # chạy như script bởi job (thư mục làm việc là thư mục dữ liệu, không phải repo)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.models.eval_protocol import Protocol, Suite  # noqa: E402
from src.services.eval_protocol import perturb_file, suites  # noqa: E402
from src.services.eval_proxy import PerturbProxy  # noqa: E402
from src.services.eval_reports import suite_result, write_report  # noqa: E402

HOST = "127.0.0.1"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind((HOST, 0))
        return s.getsockname()[1]


def _port_open(port: int) -> bool:
    try:
        socket.create_connection((HOST, port), timeout=1).close()
        return True
    except OSError:
        return False


def _kill(p: subprocess.Popen | None) -> None:
    if p is None or p.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
    else:
        p.terminate()
    try:
        p.wait(30)
    except subprocess.TimeoutExpired:
        p.kill()


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:  # dòng bị cắt khi sim chết
            pass
    return out


def log(msg: str) -> None:
    print(f"[eval] {time.strftime('%H:%M:%S')} {msg}", flush=True)


class Runner:
    def __init__(self, plan: dict, out: Path):
        self.plan, self.out = plan, out
        self.protocol = Protocol.model_validate(plan["protocol"])
        self.suites = {s.name: s for s in suites(self.protocol, plan.get("uses_language", True))}
        self.env = {**os.environ, **(plan.get("env") or {})}
        # Python của Isaac (và mọi Python con) không được nạp site-packages riêng của người dùng: khi runner chạy bằng
        # Python cài từ Microsoft Store, tiến trình con kế thừa định danh gói và Isaac nạp nhầm numpy ở đó (gặp 18/11).
        self.env["PYTHONNOUSERSITE"] = "1"
        self.server: subprocess.Popen | None = None
        self.server_port = 0

    # -------------------------------------------------------------- server
    def start_server(self) -> None:
        self.server_port = _free_port()
        cmd = [*self.plan["server_cmd"], "--port", str(self.server_port)]
        log(f"policy server: {' '.join(map(str, cmd))}")
        logf = open(self.out / "server.log", "a", encoding="utf-8")
        self.server = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=self.env,
                                       cwd=self.plan.get("server_cwd"))
        t0 = time.time()
        while not _port_open(self.server_port):
            if self.server.poll() is not None:
                raise RuntimeError(f"policy server thoát mã {self.server.returncode} (xem server.log)")
            if time.time() - t0 > self.plan.get("server_timeout_s", 600):
                raise RuntimeError("policy server không mở cổng kịp")
            time.sleep(0.5)
        log(f"policy server sẵn sàng sau {time.time() - t0:.0f}s")

    # -------------------------------------------------------------- suite
    def run_suite(self, spec: dict, proxy: PerturbProxy) -> dict:
        name, kind = spec["name"], spec["kind"]
        common = {"kind": kind, "sim_kind": self.plan.get("sim_kind"),
                  "min_conclusive": self.plan["min_conclusive"], "expected": spec["episodes"]}
        if spec.get("skipped_reason"):
            return suite_result(name, [], skipped_reason=spec["skipped_reason"], **common)
        suite: Suite = self.suites[name]
        pert = perturb_file(self.protocol, suite)
        pdir = self.out / "perturb"
        pdir.mkdir(exist_ok=True)
        pfile = pdir / f"{name}.json"
        pfile.write_text(json.dumps(pert, indent=1, ensure_ascii=False), encoding="utf-8")
        proxy.set_suite(pert, self.out / "episodes" / f"{name}.proxy.jsonl")
        jsonl = self.out / "episodes" / f"{name}.jsonl"
        jsonl.parent.mkdir(exist_ok=True)
        first, n_eps = spec["seed_first"], spec["episodes"]
        t0 = time.time()
        for attempt in range(self.plan.get("retries", 2) + 1):
            done = {e.get("seed") for e in read_jsonl(jsonl)}
            todo = [first + i for i in range(n_eps) if first + i not in done]
            if not todo:
                break
            if self.server is None or self.server.poll() is not None:
                self.start_server()
                proxy.upstream_port = self.server_port
            start, n = todo[0], first + n_eps - todo[0]
            cmd = [*self.plan["sim_cmd"], "--headless", "--port", str(proxy.port), "--episodes", str(n),
                   "--seed", str(start), "--exec-steps", str(self.plan["exec_steps"]),
                   "--episode-seconds", str(self.plan["episode_seconds"]), "--results-json", str(jsonl),
                   *self.plan.get("sim_base_args", []), *suite.sim_args]
            if self.plan.get("perturb_arg"):
                cmd += [self.plan["perturb_arg"], str(pfile)]
            log(f"suite {name}: seed {start}..{first + n_eps - 1} (lần {attempt})")
            with open(self.out / "episodes" / f"{name}.sim.log", "a", encoding="utf-8") as lf:
                sim = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=self.env,
                                       cwd=self.plan.get("sim_cwd"))
                try:
                    sim.wait(self.plan.get("sim_timeout_s", 7200))
                except subprocess.TimeoutExpired:
                    log(f"suite {name}: sim quá giờ, dừng")
                _kill(sim)
        by_seed = {e["seed"]: e for e in read_jsonl(jsonl) if first <= e.get("seed", -1) < first + n_eps}
        eps = [by_seed[s] for s in sorted(by_seed)]
        proxy_vals = {r["seed"]: r for r in read_jsonl(self.out / "episodes" / f"{name}.proxy.jsonl")}
        applied = [{"seed": e["seed"], "success": bool(e.get("success")),
                    "proxy": (proxy_vals.get(e["seed"]) or {}).get("values"),
                    "sim": ((e.get("dr") or {}).get("perturb") or {}).get("applied")} for e in eps]
        res = suite_result(name, eps, extra={"wall_seconds": round(time.time() - t0, 1), "applied": applied},
                           **common)
        log(f"suite {name}: {res['k']}/{res['n']} thành công")
        return res

    # -------------------------------------------------------------- toàn bộ
    def run(self) -> int:
        (self.out / "suites").mkdir(parents=True, exist_ok=True)
        self.plan["running"] = True
        self._save_plan()
        proxy = PerturbProxy(self.protocol, 0, exec_steps=self.plan["exec_steps"])
        failed = False
        try:
            self.start_server()
            proxy.upstream_port = self.server_port
            proxy.start()
            for spec in self.plan["suites"]:
                if (self.out / "suites" / f"{spec['name']}.json").exists():
                    continue  # chạy lại job: giữ suite đã xong
                res = self.run_suite(spec, proxy)
                (self.out / "suites" / f"{spec['name']}.json").write_text(
                    json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
                write_report(self.out, self.protocol)
        except Exception as e:  # noqa: BLE001 — ghi lại lý do vào log job, giữ suite đã xong
            log(f"lỗi: {e}")
            failed = True
        finally:
            proxy.stop()
            _kill(self.server)
            self.plan["running"] = False
            self._save_plan()
            rep = write_report(self.out, self.protocol)
            log(f"xong: {rep['suites_done']}/{rep['suites_total']} suite, trạng thái {rep['status']}")
        return 1 if failed or rep["status"] != "complete" else 0

    def _save_plan(self) -> None:
        (self.out / "plan.json").write_text(json.dumps(self.plan, indent=1, ensure_ascii=False), encoding="utf-8")


def build_plan(protocol: Protocol, *, report_id: str, model_id: str, checkpoint: str, policy_type: str | None,
               uses_language: bool, level: str, confirm_suites: list[str] | None, server_cmd: list[str],
               sim_cmd: list[str], estimate_hours: float, env: dict | None = None, illustrative: str | None = None,
               server_cwd: str | None = None, sim_cwd: str | None = None, test_seed: int | None = None) -> dict:
    """Kế hoạch job (data-model §4). `screening`: mọi suite, `screening_episodes`; `confirm`: nominal + suite chọn,
    `confirm_episodes`. `test_seed`: seed đầu bộ test của lab (ADR-015), thay `protocol.seeds.test_first`; None = theo protocol.
    Suite không chạy (sim chưa hỗ trợ, model không nhận câu lệnh) vẫn liệt kê kèm lý do."""
    lv = protocol.levels
    all_suites = suites(protocol, uses_language)
    if level == "screening":
        chosen, eps = all_suites, lv.screening_episodes
    else:
        wanted = {"nominal", *(confirm_suites or [])}
        chosen, eps = [s for s in all_suites if s.name in wanted], lv.confirm_episodes
    return {
        "report_id": report_id, "task_id": protocol.task_id, "protocol_version": protocol.version,
        "protocol": protocol.model_dump(), "model_id": model_id, "checkpoint": checkpoint, "policy_type": policy_type,
        "uses_language": uses_language, "level": level, "min_conclusive": lv.min_conclusive,
        "suites": [{"name": s.name, "kind": s.kind, "episodes": eps, "seed_first": protocol.seeds.test_first if test_seed is None else test_seed,
                    "skipped_reason": s.skipped_reason} for s in chosen],
        "server_cmd": server_cmd, "sim_cmd": sim_cmd, "sim_base_args": protocol.sim.base_args,
        "perturb_arg": protocol.sim.perturb_arg, "sim_kind": protocol.sim.kind,
        "exec_steps": protocol.sim.exec_steps, "episode_seconds": protocol.sim.episode_seconds,
        "estimate_hours": estimate_hours, "env": env or {}, "illustrative": illustrative,
        "test_seeds": "public" if test_seed is None else "lab",
        "server_cwd": server_cwd, "sim_cwd": sim_cwd, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if (getattr(stream, "encoding", "") or "").lower().replace("-", "") != "utf8" and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Chạy job đánh giá theo protocol")
    ap.add_argument("--plan", type=Path, required=True)
    a = ap.parse_args(argv)
    plan = json.loads(a.plan.read_text(encoding="utf-8"))
    return Runner(plan, a.plan.parent).run()


if __name__ == "__main__":
    sys.exit(main())
