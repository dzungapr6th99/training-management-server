"""Run the real eval runner with fake sim/server commands and inspect reports through the API."""

import json
import os
import shutil
import subprocess
import sys

from fastapi.testclient import TestClient

from src.services.eval_protocol import load_protocol
from src.services.eval_runner import build_plan, read_jsonl
from tests.fault_injection.cases import gate1
from tests.fault_injection.cases.preflight import prepare
from tests.fault_injection.common import ROOT, dump, make_app

CASES = ["Q01", "Q02", "Q03", "Q04", "Q05", "Q06", "Q07", "Q08"]
FAKES = ROOT / "tests" / "eval_fakes"


def run(evidence, selected=None):
    for cid in CASES:
        if selected and selected != cid:
            continue
        if cid in ("Q07", "Q08"):
            if cid == "Q07" or selected == "Q08":
                cancel_case(evidence, selected)
            continue
        base = evidence.runtime / "eval_execution" / cid
        base.mkdir(parents=True)
        paths = prepare(base)
        protocol = load_protocol("humanoid_pallet")
        protocol.levels.screening_episodes = 4
        report_id = f"fixture_{cid}"
        out = paths.results / "evalproto" / report_id
        out.mkdir(parents=True)
        server_cmd = [sys.executable, str(FAKES / "fake_policy_server.py"), "--checkpoint", str(out / "fake-model")]
        sim_cmd = [sys.executable, str(FAKES / "fake_sim.py"), "--task", "pallet"]
        if cid in ("Q01", "Q02", "Q05", "Q06"):
            sim_cmd += ["--die-after", "1" if cid == "Q02" else "2"]
        if cid == "Q03":
            server_cmd = [sys.executable, "-c", "raise SystemExit(7)"]
        if cid == "Q04":
            sim_cmd = [sys.executable, "-c", "import time; time.sleep(20)"]
        plan = build_plan(
            protocol,
            report_id=report_id,
            model_id="fake_eval_model",
            checkpoint=str(out / "fake-model"),
            policy_type="smolvla",
            uses_language=True,
            level="screening",
            confirm_suites=None,
            server_cmd=server_cmd,
            sim_cmd=sim_cmd,
            estimate_hours=0.01,
            illustrative="fault injection only; no robot/model accuracy claim",
            env={"PYTHONPATH": str(ROOT), "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
        )
        keep = {"nominal", "ood_image_brightness"} if cid in ("Q05", "Q06") else {"nominal"}
        plan["suites"] = [s for s in plan["suites"] if s["name"] in keep]
        plan["retries"] = 0 if cid in ("Q02", "Q03", "Q04") else 2
        plan["server_timeout_s"] = 15
        plan["sim_timeout_s"] = 0.5 if cid == "Q04" else 30
        if cid in ("Q05", "Q06"):
            # Model a report interrupted after its first real suite. No synthetic success counts are written.
            full_plan = json.loads(json.dumps(plan))
            plan["suites"] = [s for s in plan["suites"] if s["name"] == "nominal"]
        dump(out / "plan.json", plan)
        with (base / "runner.log").open("w", encoding="utf-8") as log:
            process = subprocess.run(
                [sys.executable, "-m", "src.services.eval_runner", "--plan", str(out / "plan.json")],
                cwd=ROOT,
                env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=100,
            )
        if cid in ("Q05", "Q06"):
            full_plan["running"] = False
            dump(out / "plan.json", full_plan)
        app = make_app(paths, base / "review.db")
        with TestClient(app, raise_server_exceptions=False) as client:
            expected_status = "complete" if cid == "Q01" else "partial"
            title = {
                "Q01": "Sim lỗi rồi chạy tiếp đúng seed",
                "Q02": "Hết lượt retry giữ report partial",
                "Q03": "Policy server thoát mã 7",
                "Q04": "Sim timeout được dừng",
                "Q05": "Tải Markdown của báo cáo dở dang",
                "Q06": "Chạy tiếp giữ nguyên suite đã xong",
            }[cid]
            checks = {}
            if cid == "Q01":
                episodes = read_jsonl(out / "episodes" / "nominal.jsonl")
                checks = {
                    "exit_ok": process.returncode == 0,
                    "four_unique_seeds": sorted({e["seed"] for e in episodes}) == [100000, 100001, 100002, 100003],
                }
            elif cid in ("Q02", "Q03", "Q04"):
                checks = {"runner_failed": process.returncode == 1}
            if cid == "Q06":
                original = (out / "suites" / "nominal.json").read_bytes()
                import hashlib

                first_hash = hashlib.sha256(original).hexdigest()
                with (base / "resume.log").open("w", encoding="utf-8") as log:
                    resumed = subprocess.run(
                        [sys.executable, "-m", "src.services.eval_runner", "--plan", str(out / "plan.json")],
                        cwd=ROOT,
                        env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=100,
                    )
                checks = {
                    "resume_ok": resumed.returncode == 0,
                    "finished_suite_unchanged": (out / "suites" / "nominal.json").read_bytes() == original,
                }
                dump(
                    evidence.out / "evidence" / cid / "resume.json",
                    {"first_suite_sha256": first_hash, "checks": checks},
                )
                expected_status = "complete"
            if cid == "Q05":
                evidence.capture(
                    client,
                    case_id=cid,
                    group="eval_execution",
                    title=title,
                    fault="Có hai suite trong plan nhưng chỉ suite chuẩn đã chạy thật bằng sim giả",
                    expected="HTTP 200 Markdown ghi partial (1/2 suite), không che thiếu dữ liệu",
                    pointer="text: Trạng thái / partial / 1/2",
                    url=f"/api/eval-reports/{report_id}/report.md",
                    extra={"runtime": str(base), "report_id": report_id, "frontend_route": "/evals"},
                    verify=lambda code, body: (
                        code == 200 and "partial" in body.get("text", "") and "1/2" in body.get("text", "")
                    ),
                )
            else:
                evidence.capture(
                    client,
                    case_id=cid,
                    group="eval_execution",
                    title=title,
                    fault=f"Runner sản phẩm, sim/server giả; retries={plan['retries']}; xem plan.json và runner.log",
                    expected=f"HTTP 200; status={expected_status}; invariant đúng",
                    pointer="status; suites_done/suites_total; suites[].n/complete; checks.json",
                    url=f"/api/eval-reports/{report_id}",
                    extra={"runtime": str(base), "report_id": report_id, "checks": checks, "frontend_route": "/evals"},
                    verify=lambda code, body, s=expected_status: (
                        code == 200 and body.get("status") == s and all(checks.values())
                    ),
                )
            dump(
                evidence.out / "evidence" / cid / "plan.json",
                json.loads((out / "plan.json").read_text(encoding="utf-8")),
            )
            dump(evidence.out / "evidence" / cid / "checks.json", checks)
            (evidence.out / "evidence" / cid / "runner.log").write_bytes((base / "runner.log").read_bytes())


def cancel_case(evidence, selected=None):
    from src.main import wire_eval
    from src.services.studio_db import StudioPaths
    from src.services.studio_indexer import StudioIndex
    from src.services.studio_jobs import StudioJobs, stop_process_tree
    from tests.test_services.test_studio_jobs import wait_for, wait_status

    base = evidence.runtime / "eval_execution" / "Q07"
    seeded = gate1.build(base)
    from pathlib import Path

    paths = StudioPaths(db=seeded.db, data_root=base, assets_root=seeded.assets_root, train_python=Path(sys.executable))
    scripts = base / "scripts"
    scripts.mkdir()
    for original, name in [("fake_common.py", "fake_common.py"), ("fake_policy_server.py", "policy_server.py")]:
        shutil.copy2(FAKES / original, scripts / name)
    # Pause suites after nominal so cancellation is deterministic; original sim and runner files are untouched.
    wrapper = (
        "import sys,time,runpy\n"
        f"sys.path.insert(0, {str(FAKES)!r})\n"
        "out=sys.argv[sys.argv.index('--results-json')+1]\n"
        "if not out.endswith('nominal.jsonl'): time.sleep(30)\n"
        "sys.argv += ['--task','dual']\n"
        f"runpy.run_path({str(FAKES / 'fake_sim.py')!r},run_name='__main__')\n"
    )
    (scripts / "dual_orca_pick_sim.py").write_text(wrapper, encoding="utf-8")
    protocols = base / "protocols"
    protocols.mkdir()
    protocol = load_protocol("dual_orca_pick")
    protocol.levels.screening_episodes = 2
    protocol.sim.kind = "demo"
    dump(protocols / "dual_orca_pick.json", protocol.model_dump())
    runner = StudioJobs(paths, StudioIndex(paths), gpu_probe=lambda: 8.0)
    original_env = runner.hf_env

    def fake_env():
        return {
            **original_env(),
            "PYTHONPATH": os.pathsep.join((str(ROOT), str(FAKES))),
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONDONTWRITEBYTECODE": "1",
        }

    runner.hf_env = fake_env
    app = make_app(paths, base / "review.db")
    app.state.job_runner = runner
    wire_eval(app, paths, protocols_dir=protocols, isaac_python=Path(sys.executable), scripts_dir=scripts)
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            request = {"model_id": "fixture_G01/000001", "task_id": "dual_orca_pick"}
            response = client.post("/api/jobs/eval", json=request)
            assert response.status_code == 200, response.text
            jid, rid = response.json()["id"], response.json()["report_id"]
            out = base / "results" / "evalproto" / rid
            nominal = out / "suites" / "nominal.json"
            wait_for(lambda: nominal.is_file(), timeout=60)
            before = nominal.read_bytes()
            cancel = client.post(f"/api/jobs/{jid}/cancel")
            wait_status(paths.db, jid, "cancelled", "failed", timeout=30)
            final_job = client.get(f"/api/jobs/{jid}").json()
            extra = dict(
                runtime=str(base),
                job_id=jid,
                report_id=rid,
                submit_request=request,
                submit_response=response.json(),
                cancel_response=cancel.json(),
                finished_suite_preserved=nominal.read_bytes() == before,
                fixture_scope="real API+worker+eval runner; fake sim/policy; no GPU",
                cancelled_job=final_job,
            )
            if not selected or selected == "Q07":
                evidence.capture(
                    client,
                    case_id="Q07",
                    group="eval_execution",
                    title="Hủy eval giữ suite đã hoàn tất",
                    fault="Suite chuẩn chạy xong; sim giả giữ suite kế tiếp; gửi cancel qua API",
                    expected="HTTP 200; job cancelled; file nominal không bị xóa/ghi lại",
                    pointer="status; result",
                    url=f"/api/jobs/{jid}",
                    extra={**extra, "frontend_route": f"/jobs/{jid}"},
                    verify=lambda code, data: (
                        code == 200 and data.get("status") == "cancelled" and nominal.read_bytes() == before
                    ),
                )
            if not selected or selected == "Q08":
                evidence.capture(
                    client,
                    case_id="Q08",
                    group="eval_execution",
                    title="Báo cáo phải ngừng running sau cancel",
                    fault="Đọc report sau khi API xác nhận job đã cancelled",
                    expected="HTTP 200; report partial/cancelled, không tiếp tục báo running",
                    pointer="status; suites_done/suites_total",
                    url=f"/api/eval-reports/{rid}",
                    extra={**extra, "frontend_route": "/evals", "finding_type": "state_consistency_gap"},
                    verify=lambda code, data: code == 200 and data.get("status") in ("partial", "cancelled"),
                )
    finally:
        for process in list(runner._procs.values()):
            stop_process_tree(process)
        runner.stop()
