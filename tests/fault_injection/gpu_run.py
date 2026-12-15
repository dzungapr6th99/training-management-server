"""Real CUDA preflight/train smoke on a copied dataset, with isolated DB, outputs and caches."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from fastapi.testclient import TestClient

from src.services.studio_db import SCHEMA, SCHEMA_VERSION, StudioPaths
from src.services.studio_indexer import StudioIndex
from src.services.studio_jobs import StudioJobs, TrainLaunch, gpu_free_gib, launch_process, stop_process_tree
from src.services.train_preflight import PreflightConfig
from tests.fault_injection.common import CLIENT_TZ, OUTPUTS, ROOT, Evidence, dump, make_app, require_fixture_path
from tests.fault_injection.run import render_report


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _train_python() -> Path | None:
    """STUDIO_TRAIN_PYTHON theo cấu hình backend của người chạy (.env / biến môi trường)."""
    from src.config import get_settings

    value = get_settings().studio_train_python
    return Path(value) if value and value.strip() else None


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-python", type=Path, default=_train_python(),
        help="Python của môi trường train (lerobot); mặc định STUDIO_TRAIN_PYTHON trong .env của người chạy",
    )
    parser.add_argument("--dataset", required=True, type=Path,
                        help="thư mục dataset LeRobot gốc (có meta/info.json); script chỉ đọc và làm việc trên bản sao")
    parser.add_argument(
        "--weights", type=Path, default=Path.home() / ".cache/torch/hub/checkpoints/resnet18-f37072fd.pth"
    )
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--case", choices=["H01", "H02", "H03", "H04", "H05", "H06", "H07", "H08"])
    args = parser.parse_args()
    if args.train_python is None:
        parser.error("Thiếu Python train: đặt STUDIO_TRAIN_PYTHON trong .env hoặc truyền --train-python")
    run_id = args.run_id or "gpu-" + datetime.now(CLIENT_TZ).strftime("%Y%m%d-%H%M%S")
    if not run_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in run_id):
        parser.error("Invalid run ID")
    runtime = require_fixture_path(ROOT / "data" / "fault-injection" / run_id)
    out = OUTPUTS / run_id
    if runtime.exists() or out.exists():
        parser.error("Run exists; never overwrites an earlier run")
    source = args.dataset.resolve()
    if not (source / "meta/info.json").is_file() or not args.train_python.is_file():
        parser.error("Dataset/Python not found")
    runtime.mkdir(parents=True)
    out.mkdir(parents=True)
    manifest = [
        {"path": p.relative_to(source).as_posix(), "size": p.stat().st_size, "sha256": digest(p)}
        for p in sorted(source.rglob("*"))
        if p.is_file()
    ]
    dataset = runtime / "datasets" / "lerobot" / "yellowarm_pallet_l1"
    shutil.copytree(source, dataset)
    for entry in manifest:
        assert digest(dataset / entry["path"]) == entry["sha256"], "Dataset copy differs"
    dump(out / "source-before.json", {"source": str(source), "files": manifest})
    input_fault = None
    if args.case in ("H07", "H08"):
        pattern = "videos/**/*.mp4" if args.case == "H07" else "data/**/*.parquet"
        targets = sorted(dataset.glob(pattern))
        if not targets:
            parser.error(f"No copied input matches {pattern}")
        changed = []
        for target in targets:
            before = digest(target)
            target.write_bytes(b"fault-injection: deliberately invalid copied input\n")
            changed.append(
                dict(path=target.relative_to(dataset).as_posix(), before_sha256=before, after_sha256=digest(target))
            )
        input_fault = dict(
            kind="corrupt_video" if args.case == "H07" else "corrupt_parquet",
            replacement_utf8="fault-injection: deliberately invalid copied input\n",
            changed_copies=changed,
        )
        dump(out / "input-fault.json", input_fault)
    cache = runtime / "cache"
    if args.weights.is_file():
        target = cache / "torch" / "hub" / "checkpoints" / args.weights.name
        target.parent.mkdir(parents=True)
        shutil.copy2(args.weights, target)
        assert digest(target) == digest(args.weights)
    for path in (runtime / "assets/design", cache / "tmp"):
        path.mkdir(parents=True)
    import sqlite3

    with sqlite3.connect(runtime / "studio.db") as con:
        con.executescript(SCHEMA)
        con.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
    paths = StudioPaths(
        db=runtime / "studio.db",
        data_root=runtime,
        assets_root=runtime / "assets",
        train_python=args.train_python.resolve(),
    )
    StudioIndex(paths).reindex()
    evidence = Evidence(out, runtime)
    metadata = dict(
        run_id=run_id,
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        branch=subprocess.check_output(["git", "branch", "--show-current"], text=True).strip(),
        runtime=str(runtime),
        selected_case=args.case,
        runner_error=None,
        batch="gpu",
    )
    checks = []
    positive_ok = True
    try:
        for cid, steps, budget, threshold, title in [
            ("H01", 1000, 0.001, 4.0, "GPU thật: preflight chặn vượt ngân sách"),
            ("H02", 60, 24.0, 4.0, "GPU thật: preflight đạt rồi train 60 bước"),
            ("H03", 2000, 24.0, 4.0, "GPU thật: train 2000 bước và so ước lượng"),
            ("H04", 100, 24.0, 8.0, "VRAM thật dưới ngưỡng test 8 GiB"),
            ("H05", 60, 24.0, 4.0, "GPU thật 60 bước: inject không lưu checkpoint"),
            ("H06", 2000, 24.0, 4.0, "GPU thật 2000 bước: hiệu chuẩn không lưu checkpoint"),
            ("H07", 60, 24.0, 4.0, "Video bản sao bị hỏng: preflight phải dừng train"),
            ("H08", 60, 24.0, 4.0, "Parquet bản sao bị hỏng: preflight phải dừng train"),
        ]:
            if cid in ("H07", "H08") and args.case != cid:
                continue
            if args.case and args.case != cid:
                continue
            if cid == "H03" and not positive_ok:
                checks.append({"case": cid, "skipped": "H02 failed; avoid repeating an environment failure"})
                continue
            cfg = PreflightConfig(budget_hours=budget, timeout_s=600)
            commands = []

            def actual_launcher(cmd, cwd, env, output):
                actual = list(cmd)
                if cid in ("H05", "H06") and "--save_checkpoint=false" not in actual:
                    actual.append("--save_checkpoint=false")
                    output.write(
                        b"[fault-injection] CLI override: --save_checkpoint=false (test-only, avoid Windows symlink)\n"
                    )
                    output.flush()
                commands.append(actual)
                return launch_process(actual, cwd, env, output)

            runner = StudioJobs(
                paths,
                StudioIndex(paths),
                preflight=cfg,
                launcher=actual_launcher,
                launch=TrainLaunch(num_workers=0, policy_device="cuda", gpu_min_free_gib=threshold),
            )
            original_env = runner.hf_env

            def isolated_env():
                env = original_env()
                env.update(
                    PYTHONDONTWRITEBYTECODE="1",
                    PYTHONUTF8="1",
                    PYTHONIOENCODING="utf-8",
                    HF_HOME=str(cache / "hf"),
                    HF_DATASETS_CACHE=str(cache / "hfds"),
                    HF_HUB_CACHE=str(cache / "hf/hub"),
                    TORCH_HOME=str(cache / "torch"),
                    XDG_CACHE_HOME=str(cache),
                    CUDA_CACHE_PATH=str(cache / "cuda"),
                    TEMP=str(cache / "tmp"),
                    TMP=str(cache / "tmp"),
                    HF_HUB_OFFLINE="1",
                    HF_DATASETS_OFFLINE="1",
                )
                return env

            runner.hf_env = isolated_env
            app = make_app(paths, runtime / "review.db")
            app.state.job_runner = runner
            body = dict(
                dataset_id="yellowarm_pallet_l1", model_type="act", steps=steps, batch_size=8, run_name=f"gpu_{cid}"
            )
            started = time.monotonic()
            print(f"{cid}: submit actual CUDA job ({steps} steps), free={gpu_free_gib()} GiB", flush=True)
            try:
                with TestClient(app, raise_server_exceptions=False) as client:
                    submit = client.post("/api/jobs/train", json=body)
                    if submit.status_code != 200:
                        evidence.capture(
                            client,
                            case_id=cid,
                            group="gpu_real",
                            title=title,
                            fault="Chạy thật trên bản sao dataset, không fake launcher/GPU",
                            expected="Request được nhận để kiểm worker",
                            pointer="detail",
                            method="POST",
                            url="/api/jobs/train",
                            body=body,
                            verify=lambda code, data: code == 200,
                        )
                        positive_ok = False
                        continue
                    jid = submit.json()["id"]
                    deadline = time.monotonic() + (1800 if cid in ("H03", "H06") else 900)
                    status = None
                    gpu_samples = []
                    last_sample = 0.0
                    while time.monotonic() < deadline:
                        if time.monotonic() - last_sample >= 5:
                            gpu_samples.append(
                                {"elapsed_seconds": round(time.monotonic() - started, 2), "free_gib": gpu_free_gib()}
                            )
                            last_sample = time.monotonic()
                        status = client.get(f"/api/jobs/{jid}").json()
                        if status.get("status") in ("failed", "succeeded", "cancelled", "interrupted"):
                            break
                        time.sleep(1)
                    else:
                        client.post(f"/api/jobs/{jid}/cancel")
                        raise TimeoutError(f"{cid} exceeded smoke time limit")
                    expect_status, expect_code = (
                        ("failed", 4) if cid == "H01" else (("failed", 3) if cid == "H04" else ("succeeded", 0))
                    )
                    if cid in ("H07", "H08"):
                        expect_status, expect_code = "failed", 1
                    if cid == "H02":
                        positive_ok = status["status"] == "succeeded"
                    extra = dict(
                        runtime=str(runtime),
                        job_id=jid,
                        dataset_source=str(source),
                        copied_dataset=str(dataset),
                        train_python=str(args.train_python),
                        real_gpu=True,
                        launch=runner.launch.__dict__,
                        preflight_config=cfg.__dict__,
                        elapsed_seconds=round(time.monotonic() - started, 2),
                        frontend_route=f"/jobs/{jid}",
                        submit_request=body,
                        replay_command=f'python -m tests.fault_injection.gpu_run --case {cid} --train-python "{args.train_python}" --dataset "{source}"',
                        actual_commands=commands,
                        injected_no_checkpoint=cid in ("H05", "H06"),
                        input_fault=input_fault,
                    )
                    if cid in ("H03", "H06") and status["status"] == "succeeded":
                        result = status["result"]
                        summary = json.loads((runtime / result["summary"]).read_text(encoding="utf-8"))
                        measured = result["preflight"]["step_seconds"] * steps / 3600
                        actual = summary["wall_hours"]
                        extra["calibration"] = dict(
                            estimate_without_safety_hours=measured,
                            actual_wall_hours=actual,
                            relative_error=abs(measured - actual) / actual if actual else None,
                            within_25_percent=(abs(measured - actual) / actual <= 0.25) if actual else False,
                        )
                        dump(out / "evidence" / cid / "train-summary.json", summary)
                    calibration_ok = extra.get("calibration", {}).get("within_25_percent", True)
                    if cid in ("H07", "H08"):
                        calibration_ok = (
                            len(commands) == 1
                            and (status.get("result") or {}).get("stage") == "preflight"
                            and not (runtime / "outputs" / f"gpu_{cid}").exists()
                        )
                        extra["stopped_before_train"] = calibration_ok
                    if not calibration_ok:
                        extra["finding_type"] = "input_fault_handling_gap" if input_fault else "estimation_accuracy_gap"
                    evidence.capture(
                        client,
                        case_id=cid,
                        group="gpu_real",
                        title=title,
                        fault=f"ACT batch=8; steps={steps}; budget={budget}; VRAM threshold={threshold}; copied dataset"
                        + (
                            f"; {input_fault['kind']} (chi tiết trong case.json.extra.input_fault)"
                            if input_fault
                            else ""
                        ),
                        expected=f"HTTP 200; status={expect_status}; exit_code={expect_code}"
                        + ("; sai lệch ước lượng không gồm safety ≤25%" if cid in ("H03", "H06") else "")
                        + (
                            "; stage=preflight, chỉ một lần gọi launcher, không tạo output train" if input_fault else ""
                        ),
                        pointer="status; exit_code; result.error/preflight; job-log.json",
                        url=f"/api/jobs/{jid}",
                        extra=extra,
                        verify=lambda code, data, s=expect_status, e=expect_code: (
                            code == 200 and data.get("status") == s and data.get("exit_code") == e and calibration_ok
                        ),
                    )
                    dump(
                        out / "evidence" / cid / "submit.json",
                        {"body": body, "status": submit.status_code, "response": submit.json()},
                    )
                    log = client.get(f"/api/jobs/{jid}/log", params={"tail": 500})
                    dump(out / "evidence" / cid / "job-log.json", {"status": log.status_code, "body": log.json()})
                    dump(out / "evidence" / cid / "gpu-samples.json", gpu_samples)
                    print(
                        f"{cid}: {status['status']} code={status.get('exit_code')} in {extra['elapsed_seconds']}s",
                        flush=True,
                    )
            finally:
                for process in list(runner._procs.values()):
                    stop_process_tree(process)
                runner.stop()
    except Exception:
        import traceback

        metadata["runner_error"] = traceback.format_exc()
        print(metadata["runner_error"], flush=True)
    finally:
        after = [
            {"path": entry["path"], "unchanged": digest(source / entry["path"]) == entry["sha256"]}
            for entry in manifest
        ]
        metadata["source_files_unchanged"] = all(entry["unchanged"] for entry in after)
        dump(
            out / "source-after.json",
            {
                "source": str(source),
                "files": after,
                "all_unchanged": metadata["source_files_unchanged"],
                "notes": checks,
            },
        )
        evidence.finish(metadata)
        render_report(out)
        print(f"Report: {out / 'report.md'}", flush=True)
    return 2 if metadata["runner_error"] else int(any(not c["verified"] for c in evidence.records))


if __name__ == "__main__":
    raise SystemExit(main())
