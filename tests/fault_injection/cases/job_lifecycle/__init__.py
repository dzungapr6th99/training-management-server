"""API lifecycle tests with deterministic synchronization injected only into test instances."""

import json
import re
import socket
import subprocess
import sys
import threading

import httpx
from fastapi.testclient import TestClient

from src.services import studio_jobs
from src.services.studio_indexer import StudioIndex
from src.services.studio_jobs import StudioJobs
from src.services.train_preflight import PreflightConfig
from tests.fault_injection.cases.preflight import prepare
from tests.fault_injection.common import ROOT, dump, make_app
from tests.fault_injection.snapshots import stop, wait_http
from tests.test_services.test_studio_jobs import pid_alive, wait_for, wait_status
from tests.test_services.test_train_preflight import PreflightLauncher

CASES = ["J01", "J02", "J03", "J04", "J05", "J06", "J07", "J08"]


def run(evidence, selected=None):
    for cid in CASES:
        if selected and selected != cid:
            continue
        base = evidence.runtime / "job_lifecycle" / cid
        base.mkdir(parents=True)
        paths = prepare(base)
        cfg = PreflightConfig(
            budget_hours=0.005 if cid == "J03" else 24.0, safety=1.0 if cid == "J04" else 1.3, timeout_s=30
        )
        opts = {"hang": "20"} if cid == "J01" else ({"updt": "86.399"} if cid == "J04" else {})
        launcher = PreflightLauncher(pre=opts)
        runner = StudioJobs(paths, StudioIndex(paths), launcher=launcher, gpu_probe=lambda: 8.0, preflight=cfg)
        app = make_app(paths, base / "review.db")
        app.state.job_runner = runner
        body = dict(
            dataset_id="yellowarm_pallet_l1", model_type="act", steps=1000, batch_size=8, run_name=f"fault_{cid}"
        )
        trace, checks = [], {}
        release = threading.Event()
        try:
            if cid == "J06":
                restart_case(evidence, paths, base)
                continue
            with TestClient(app, raise_server_exceptions=False) as client:

                def post(url, payload=None):
                    response = client.post(url, json=payload)
                    trace.append(
                        {
                            "method": "POST",
                            "url": url,
                            "input": payload,
                            "status": response.status_code,
                            "body": response.json(),
                        }
                    )
                    return response

                if cid == "J07":
                    # Remove stats only in the newly created fake dataset and reindex the fake DB via API.
                    (paths.datasets / body["dataset_id"] / "meta" / "stats.json").unlink()
                    fallback = paths.results / "dataset_stats.json"
                    if fallback.exists():
                        fallback.unlink()
                    post("/api/reindex")
                    evidence.capture(
                        client,
                        case_id=cid,
                        group="job_lifecycle",
                        title="Train từ chối dataset thiếu stats",
                        fault="Bỏ stats và báo cáo coverage dự phòng trên bản sao fixture; reindex qua API",
                        expected="HTTP 400; lý do thiếu stats; không gọi launcher",
                        pointer="detail",
                        method="POST",
                        url="/api/jobs/train",
                        body=body,
                        extra={"runtime": str(base), "fixture_scope": "fake dataset and fake DB only"},
                        verify=lambda code, data: (
                            code == 400 and "meta/stats.json" in data.get("detail", "") and not launcher.calls
                        ),
                    )
                    continue
                if cid == "J08":
                    runner.ensure_started = lambda: None
                    first = post("/api/jobs/train", body)
                    evidence.capture(
                        client,
                        case_id=cid,
                        group="job_lifecycle",
                        title="Chặn train trùng trong hàng chờ",
                        fault="Tắt worker của test; submit hai request cùng run_name",
                        expected="HTTP 409; giữ một job queued; không chạy launcher",
                        pointer="detail",
                        method="POST",
                        url="/api/jobs/train",
                        body=body,
                        extra={"runtime": str(base), "first_submit": first.json()},
                        verify=lambda code, data: (
                            code == 409 and "đã có job" in data.get("detail", "") and not launcher.calls
                        ),
                    )
                    continue
                if cid == "J02":
                    ready = threading.Event()
                    original = runner._run_preflight

                    def pause_between(row, *args):
                        result = original(row, *args)
                        ready.set()
                        if not release.wait(20):
                            raise RuntimeError("test synchronization timeout")
                        return result

                    runner._run_preflight = pause_between
                first = post("/api/jobs/train", body)
                assert first.status_code == 200, first.text
                jid = first.json()["id"]
                title, fault = "", ""
                if cid == "J01":
                    wait_for(lambda: bool(launcher.calls))
                    queued = post("/api/jobs/train", {**body, "run_name": "fault_J01_queued"})
                    target = queued.json()["id"]
                    before = client.get(f"/api/jobs/{target}").json()
                    post(f"/api/jobs/{target}/cancel")
                    checks = {
                        "was_queued": before["status"] == "queued",
                        "no_pid": before["pid"] is None,
                        "only_blocker_launched": len(launcher.calls) == 1,
                    }
                    jid = target
                    post(f"/api/jobs/{first.json()['id']}/cancel")
                    wait_status(paths.db, first.json()["id"], "cancelled", timeout=30)
                    title, fault = "Hủy job queued", "Một job giả giữ worker bận; hủy job thứ hai còn queued qua API"
                elif cid == "J02":
                    assert ready.wait(15), "did not reach boundary"
                    post(f"/api/jobs/{jid}/cancel")
                    release.set()
                    wait_status(paths.db, jid, "cancelled", "failed", timeout=30)
                    checks = {
                        "preflight_once": len(launcher.preflights) == 1,
                        "no_real_train": len(launcher.calls) == 1,
                    }
                    title, fault = (
                        "Hủy đúng ranh giới preflight → train",
                        "Inject Event vào instance để giữ ranh giới; request hủy vẫn đi qua API sản phẩm",
                    )
                elif cid == "J03":
                    wait_status(paths.db, jid, "failed", timeout=30)
                    blocked = client.get(f"/api/jobs/{jid}").json()
                    trace.append({"blocked_job": blocked})
                    suggested = int(re.search(r"≤ (\d+)", blocked["result"]["error"]).group(1))
                    second = post("/api/jobs/train", {**body, "steps": suggested, "run_name": "fault_J03_retry"})
                    jid = second.json()["id"]
                    wait_status(paths.db, jid, "succeeded", "failed", timeout=30)
                    checks = {
                        "first_budget_block": blocked["exit_code"] == 4,
                        "suggested_valid": 30 < suggested < 1000,
                        "three_launches": len(launcher.calls) == 3,
                    }
                    title, fault = (
                        "Gửi lại theo gợi ý giảm steps",
                        "Job đầu bị chặn; lấy số bước từ result.error và submit tên run mới",
                    )
                else:
                    wait_status(paths.db, jid, "succeeded", "failed", timeout=30)
                    if cid == "J04":
                        result = client.get(f"/api/jobs/{jid}").json()["result"]
                        checks = {
                            "equals_24_hours": result.get("preflight", {}).get("estimate_hours") == 24.0,
                            "train_was_called": len(launcher.calls) == 2,
                        }
                        title, fault = (
                            "Đúng ngưỡng 24 GPU-giờ",
                            "Log giả 86.399+0.001 s/bước ×1000 bước; safety=1; budget=24",
                        )
                    elif cid == "J05":
                        response = client.get(f"/api/runs/{body['run_name']}/loss")
                        curve = response.json()
                        summary = json.loads(
                            (paths.results / f"train_{body['run_name']}.json").read_text(encoding="utf-8")
                        )
                        checks = {
                            "loss_api_ok": response.status_code == 200,
                            "only_train_loss": bool(curve["points"]) and all(p[1] == 0.5 for p in curve["points"]),
                            "summary_train_loss": summary["loss_first_log"] == 0.5
                            and summary["peak_mem_gb_logged"] == 3.0,
                        }
                        dump(
                            evidence.out / "evidence" / cid / "loss.json",
                            {"status": response.status_code, "body": curve, "summary": summary},
                        )
                        title, fault = (
                            "Loss và summary không lẫn preflight",
                            "Preflight giả loss=9.9/mem=5.5; train giả loss=0.5/mem=3.0",
                        )
                expected_status = "cancelled" if cid in ("J01", "J02") else "succeeded"
                checks["clean_preflight"] = not list((paths.logs / "studio").glob("preflight_*"))
                evidence.capture(
                    client,
                    case_id=cid,
                    group="job_lifecycle",
                    title=title,
                    fault=fault,
                    expected=f"HTTP 200; status={expected_status}; mọi invariant trong checks.json đúng",
                    pointer="status; exit_code; result; checks.json/trace.json",
                    url=f"/api/jobs/{jid}",
                    extra={"runtime": str(base), "job_id": jid, "checks": checks, "frontend_route": f"/jobs/{jid}"},
                    verify=lambda code, data, s=expected_status: (
                        code == 200 and data.get("status") == s and all(checks.values())
                    ),
                )
                log = client.get(f"/api/jobs/{jid}/log")
                dump(evidence.out / "evidence" / cid / "job-log.json", {"status": log.status_code, "body": log.json()})
        finally:
            release.set()
            for proc in list(runner._procs.values()):
                studio_jobs.stop_process_tree(proc)
            runner.stop()
            dump(evidence.out / "evidence" / cid / "trace.json", trace)
            dump(evidence.out / "evidence" / cid / "checks.json", checks)


def restart_case(evidence, paths, base):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with (base / "crash-server.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "tests.fault_injection.live_api",
                "--storage",
                str(base),
                "--case",
                "P06",
                "--port",
                str(port),
            ],
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            wait_http(f"http://127.0.0.1:{port}/__fault_injection__", process)
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False) as client:
                submit = client.post(
                    "/api/jobs/train",
                    json=dict(
                        dataset_id="yellowarm_pallet_l1",
                        model_type="act",
                        steps=1000,
                        batch_size=8,
                        run_name="fault_J06_crash",
                    ),
                )
                jid = submit.json()["id"]
                before = wait_for(lambda: j if (j := client.get(f"/api/jobs/{jid}").json()).get("pid") else None)
        finally:
            stop(process)  # Only the test-owned server/process tree, to simulate a crash.
    wait_for(lambda: not pid_alive(before["pid"]), timeout=20)
    runner = StudioJobs(
        paths, StudioIndex(paths), launcher=PreflightLauncher(), gpu_probe=lambda: 8.0, preflight=PreflightConfig()
    )
    app = make_app(paths, base / "review.db")
    app.state.job_runner = runner
    try:
        runner.start()
        with TestClient(app, raise_server_exceptions=False) as client:
            after = client.get(f"/api/jobs/{jid}").json()
            new = client.post(
                "/api/jobs/train",
                json=dict(
                    dataset_id="yellowarm_pallet_l1",
                    model_type="act",
                    steps=100,
                    batch_size=8,
                    run_name="fault_J06_after_restart",
                ),
            )
            new_row = wait_status(paths.db, new.json()["id"], "succeeded", "failed", timeout=30)
            checks = {
                "old_was_running": before["status"] == "running",
                "old_process_dead": not pid_alive(before["pid"]),
                "old_interrupted": after["status"] == "interrupted",
                "new_job_succeeded": new_row["status"] == "succeeded",
                "clean_preflight": not list((paths.logs / "studio").glob("preflight_*")),
            }
            evidence.capture(
                client,
                case_id="J06",
                group="job_lifecycle",
                title="Restart sau khi worker bị dừng đột ngột",
                fault="Dừng cây tiến trình server test khi job giả đang chạy; khởi động worker mới trên cùng DB giả",
                expected="Job cũ interrupted; PID cũ chết; job mới succeeded; dọn preflight tạm",
                pointer="status; restart.json",
                url=f"/api/jobs/{jid}",
                extra={"runtime": str(base), "job_id": jid, "checks": checks, "frontend_route": f"/jobs/{jid}"},
                verify=lambda code, data: code == 200 and data.get("status") == "interrupted" and all(checks.values()),
            )
            dump(
                evidence.out / "evidence" / "J06" / "restart.json",
                {"before": before, "after": after, "new_job": dict(new_row), "checks": checks},
            )
    finally:
        for proc in list(runner._procs.values()):
            studio_jobs.stop_process_tree(proc)
        runner.stop()
