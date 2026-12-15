"""Real API + worker/process lifecycle, with an explicitly synthetic train launcher."""

import sys
from pathlib import Path

from fastapi.testclient import TestClient

from src.services import studio_jobs
from src.services.studio_indexer import StudioIndex
from src.services.studio_jobs import StudioJobs
from src.services.train_preflight import PreflightConfig
from tests.fault_injection.common import dump, make_app, require_fixture_path
from tests.studio_sample import make_db, make_sample_tree, seed_user_rows
from tests.test_services.test_studio_jobs import wait_for, wait_status
from tests.test_services.test_train_preflight import PreflightLauncher

CASES = [
    ("P01", "Chặn vượt ngân sách", "budget", "failed", 4),
    ("P02", "Trong ngân sách chạy từ đầu", "pass", "succeeded", 0),
    ("P03", "Chạy thử quá thời gian", "timeout", "failed", 5),
    ("P04", "Tiến trình chạy thử lỗi", "error", "failed", 2),
    ("P05", "VRAM trống dưới ngưỡng", "vram", "failed", 3),
    ("P06", "Hủy trong chạy thử", "cancel", "cancelled", None),
    ("P07", "Job ngắn bỏ chạy thử", "short", "succeeded", 0),
]


def prepare(base: Path):
    require_fixture_path(base)
    tree = make_sample_tree(base / "sample")
    db = make_db(base / "studio.db")
    seed_user_rows(db)
    paths = tree.paths(db, train_python=Path(sys.executable))
    dump(
        paths.datasets / "yellowarm_pallet_l1" / "meta" / "stats.json",
        {key: {"mean": [0.0] * 16, "std": [1.0] * 16} for key in ("action", "observation.state")},
    )
    StudioIndex(paths).reindex()
    return paths


def run(evidence):
    for cid, title, mode, final_status, final_code in CASES:
        base = evidence.runtime / "preflight" / cid
        base.mkdir(parents=True)
        paths = prepare(base)
        cfg = PreflightConfig(
            budget_hours=0.005 if mode == "budget" else 24.0, timeout_s=0.5 if mode == "timeout" else 30.0
        )
        options = {"hang": "20"} if mode in ("timeout", "cancel") else ({"exit": "2"} if mode == "error" else {})
        launcher = PreflightLauncher(pre=options)
        runner = StudioJobs(
            paths,
            StudioIndex(paths),
            launcher=launcher,
            gpu_probe=lambda m=mode: 0.5 if m == "vram" else 8.0,
            preflight=cfg,
        )
        app = make_app(paths, base / "review.db")
        app.state.job_runner = runner
        body = dict(
            dataset_id="yellowarm_pallet_l1",
            model_type="act",
            steps=20 if mode == "short" else 1000,
            batch_size=8,
            run_name=f"fault_{cid}",
        )
        try:
            with TestClient(app, raise_server_exceptions=False) as client:
                submitted = client.post("/api/jobs/train", json=body)
                if submitted.status_code != 200:
                    raise RuntimeError(f"{cid} could not submit: {submitted.text}")
                jid = submitted.json()["id"]
                cancel_response = None
                if mode == "cancel":
                    wait_for(lambda: bool(launcher.calls))
                    cancel_response = client.post(f"/api/jobs/{jid}/cancel").json()
                wait_status(paths.db, jid, "failed", "succeeded", "cancelled", timeout=40)
                outcome = client.get(f"/api/jobs/{jid}").json()
                # Snapshot invariants BEFORE a reindex or the next scenario can change anything.
                facts = dict(
                    launcher_calls=len(launcher.calls),
                    preflight_calls=len(launcher.preflights),
                    real_train_calls=len(launcher.calls) - len(launcher.preflights),
                    temporary_directories=[str(p) for p in (paths.logs / "studio").glob("preflight_*")],
                    train_output_exists=(paths.outputs / body["run_name"]).exists(),
                    train_summary_exists=(paths.results / f"train_{body['run_name']}.json").exists(),
                )
                expected_calls = 0 if mode == "vram" else (2 if mode == "pass" else 1)
                lifecycle_ok = facts["launcher_calls"] == expected_calls and not facts["temporary_directories"]
                if mode in ("budget", "timeout", "error", "cancel", "vram"):
                    lifecycle_ok = lifecycle_ok and facts["real_train_calls"] == 0 and not facts["train_output_exists"]
                extra = dict(
                    submit_request=body,
                    submit_response=submitted.json(),
                    cancel_response=cancel_response,
                    fixture_scope="real worker + fake LeRobot subprocess and injected GPU reading; no GPU training",
                    gpu_free_gib=0.5 if mode == "vram" else 8.0,
                    config=cfg.__dict__,
                    invariants=facts,
                    lifecycle_verified=lifecycle_ok,
                    runtime=str(base),
                    job_id=jid,
                )
                evidence.capture(
                    client,
                    case_id=cid,
                    group="preflight",
                    title=title,
                    fault=f"mode={mode}; cấu hình và dữ liệu tiêm lỗi trong case.json.extra",
                    expected=f"HTTP 200; status={final_status}; "
                    + (f"exit_code={final_code}; " if final_code is not None else "không cố định mã thoát khi hủy; ")
                    + "dọn tạm, không train khi chặn",
                    pointer="status; exit_code; result.error/stage/preflight; job log; extra.invariants",
                    url=f"/api/jobs/{jid}",
                    extra=extra,
                    verify=lambda code, data, s=final_status, e=final_code, ok=lifecycle_ok: (
                        code == 200 and data.get("status") == s and (e is None or data.get("exit_code") == e) and ok
                    ),
                )
                folder = evidence.out / "evidence" / cid
                dump(
                    folder / "submit.json", {"request": body, "status": submitted.status_code, "body": submitted.json()}
                )
                dump(folder / "lifecycle.json", extra)
                log = client.get(f"/api/jobs/{jid}/log")
                dump(folder / "job-log.json", {"status": log.status_code, "body": log.json()})
                del outcome
        finally:
            for proc in list(runner._procs.values()):
                studio_jobs.stop_process_tree(proc)
            runner.stop()
