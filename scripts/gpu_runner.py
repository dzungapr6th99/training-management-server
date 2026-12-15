"""GPU Runner agent (ADR-020): chạy trên máy có GPU NVIDIA (hoặc Docker container).

Tự phát hiện GPU/VRAM, Isaac Sim, LeRobot; poll `POST /api/runners/claim`, gửi heartbeat định kỳ,
tải/đẩy dataset & checkpoint qua Hugging Face Hub và stream log về server trung tâm.

Ví dụ chạy:
    python scripts/gpu_runner.py --server http://localhost:8000 --token gt_run_...

Đo trên Jetson (ADR-025): máy chạy runner cùng mạng với Jetson khai thêm trong config.toml

    [jetson]
    name = "orin-lab"                       # tên hiện trên web
    ssh = "user@192.168.1.165"
    key = "~/.ssh/id_ed25519_p005_jetson"   # khóa riêng cho việc đo, không dùng khóa cá nhân

thì runner báo khả năng `jetson_ssh` và nhận job `jetson_bench` (chạy `scripts/jetson_bench.py`, Jetson không nối server).
Token bị thu hồi (HTTP 401) thì runner thoát; server báo hủy job qua heartbeat thì runner dừng tiến trình đang chạy.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
import tomllib
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_SERVER_URL = "https://c5-app-t005.ngoclong.dev"
DEFAULT_CONFIG_PATHS = (Path("config.toml"), Path("/work/config.toml"), Path("/etc/grasptransfer/config.toml"))
DEFAULT_MIN_VRAM_GB: dict[str, float] = {
    "act": 4.0,
    "smolvla": 8.0,
    "turbovla": 10.0,
}


def required_vram_gb(job_type: str, params: dict[str, Any], floor_gb: float = 0.0) -> float:
    """VRAM trống tối thiểu (GB) cần có trước khi chạy job trên GPU."""
    explicit = params.get("min_vram_gb") or params.get("vram_est_gib")
    if isinstance(explicit, (int, float)) and explicit > 0:
        return max(float(explicit), floor_gb)
    if job_type == "train":
        model = str(params.get("model") or "act").lower()
        return max(DEFAULT_MIN_VRAM_GB.get(model, 4.0), floor_gb)
    return floor_gb


def check_vram_preflight(
    job_type: str,
    params: dict[str, Any],
    caps: dict[str, Any],
    *,
    floor_gb: float = 0.0,
) -> tuple[bool, str | None, dict[str, Any]]:
    """Kiểm tra VRAM trống trước khi khởi chạy subprocess GPU để tránh quá tải / OOM."""
    need = required_vram_gb(job_type, params, floor_gb=floor_gb)
    if need <= 0:
        return True, None, {}
    if (caps.get("gpu_count") or 0) <= 0:
        return True, None, {}
    free = caps.get("gpu_vram_free_gb")
    total = caps.get("gpu_vram_gb")
    if not isinstance(free, (int, float)):
        return True, None, {}
    if free < need:
        msg = (
            f"Không đủ VRAM trống trước khi chạy: hiện trống {free:.1f}/{total or '?'} GB, "
            f"cần tối thiểu {need:.1f} GB (model={params.get('model') or job_type})."
        )
        return False, msg, {"stage": "vram_preflight", "vram_free_gb": free, "vram_required_gb": need}
    return True, None, {}

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _detect_cpu_model() -> str | None:
    if platform.system() == "Darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=3).strip()
            if out:
                return out
        except Exception:
            pass
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        try:
            fallback: str | None = None
            for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
                if ":" not in line:
                    continue
                key, val = line.split(":", 1)
                k = key.strip().lower()
                v = val.strip()
                if not v:
                    continue
                if k == "model name":
                    return v
                if fallback is None and k in ("hardware", "model") and not v.isdigit():
                    fallback = v
            if fallback:
                return fallback
        except OSError:
            pass
    proc = platform.processor().strip()
    return proc or platform.machine() or None


def _detect_ram_gb() -> tuple[float | None, float | None]:
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            kv: dict[str, int] = {}
            for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
                if ":" not in line:
                    continue
                k, rest = line.split(":", 1)
                parts = rest.strip().split()
                if parts and parts[0].isdigit():
                    kv[k.strip()] = int(parts[0])  # KiB
            total = round(kv["MemTotal"] / (1024 * 1024), 1) if "MemTotal" in kv else None
            avail_kib = kv.get("MemAvailable", kv.get("MemFree"))
            free = round(avail_kib / (1024 * 1024), 1) if avail_kib is not None else None
            return total, free
        except OSError:
            pass
    if platform.system() == "Darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=3).strip()
            if out.isdigit():
                return round(int(out) / (1024**3), 1), None
        except Exception:
            pass
    return None, None


def detect_capabilities(work_dir: Path | None = None) -> dict[str, Any]:
    gpu_name: str | None = None
    gpu_count = 0
    gpu_vram_gb: float | None = None
    gpu_vram_free_gb: float | None = None
    gpu_driver: str | None = None
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,memory.free,driver_version",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=5,
            ).strip()
            lines = [ln for ln in out.splitlines() if ln.strip()]
            if lines:
                gpu_count = len(lines)
                first = [c.strip() for c in lines[0].split(",")]
                gpu_name = first[0] if first else None
                if len(first) > 1:
                    gpu_vram_gb = round(float(first[1]) / 1024.0, 1)
                if len(first) > 2:
                    gpu_vram_free_gb = round(float(first[2]) / 1024.0, 1)
                if len(first) > 3:
                    gpu_driver = first[3]
        except Exception:
            pass

    runners: list[str] = []
    if shutil.which("lerobot-train") or shutil.which("lerobot_train"):
        runners.append("lerobot")
    if os.environ.get("STUDIO_TURBOVLA_WEIGHTS"):
        runners.append("turbovla")

    isaac_env = os.environ.get("ISAAC_SIM_PATH", "")
    has_isaac_sim = bool((isaac_env and Path(isaac_env).exists()) or Path("/isaac-sim").exists())
    ram_total_gb, ram_free_gb = _detect_ram_gb()
    disk_free_gb: float | None = None
    try:
        disk_free_gb = round(shutil.disk_usage(work_dir or Path(".")).free / (1024**3), 1)
    except OSError:
        pass

    return {
        "gpu_name": gpu_name,
        "gpu_count": gpu_count,
        "gpu_vram_gb": gpu_vram_gb,
        "gpu_vram_free_gb": gpu_vram_free_gb,
        "gpu_driver": gpu_driver,
        "cpu_model": _detect_cpu_model(),
        "cpu_cores": os.cpu_count(),
        "arch": platform.machine() or None,
        "ram_total_gb": ram_total_gb,
        "ram_free_gb": ram_free_gb,
        "disk_free_gb": disk_free_gb,
        "has_isaac_sim": has_isaac_sim,
        "runners": runners,
        "os": platform.system().lower(),
        "hostname": socket.gethostname(),
    }


class RunnerRevokedError(RuntimeError):
    """Server trả 401: token sai hoặc đã bị thu hồi trên web. Runner thoát thay vì thử lại mãi."""


def api_call(server: str, token: str, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
    url = server.rstrip("/") + path
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read()
            return json.loads(raw.decode("utf-8")) if raw else None
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        if exc.code == 401:
            raise RunnerRevokedError(f"HTTP 401 {path}: {detail}") from exc
        raise RuntimeError(f"HTTP {exc.code} {path}: {detail}") from exc


def jetson_config(cfg: dict[str, Any]) -> dict[str, str] | None:
    """Mục `[jetson]` của config.toml (hoặc biến môi trường RUNNER_JETSON_SSH / _KEY / _NAME)."""
    j = cfg.get("jetson") if isinstance(cfg.get("jetson"), dict) else {}
    ssh = str(j.get("ssh") or os.environ.get("RUNNER_JETSON_SSH") or "").strip()
    if not ssh:
        return None
    return {"name": str(j.get("name") or os.environ.get("RUNNER_JETSON_NAME") or ssh.split("@")[-1]).strip(),
            "ssh": ssh, "key": str(j.get("key") or os.environ.get("RUNNER_JETSON_KEY") or "").strip(),
            "remote_dir": str(j.get("remote_dir") or "p005-bench")}


LIVE_REQUIRED = ("isaac_python", "session_script", "sim_scripts", "train_python", "agent_url")


def live_config(cfg: dict[str, Any]) -> dict[str, Any] | None:
    """Mục `[live]` của config.toml (ADR-028): phiên sim kệ hàng của Đạt + Robot Agent trên Jetson. Thiếu khóa bắt buộc
    hoặc file không có thì runner không nhận job `live_session`."""
    live = cfg.get("live") if isinstance(cfg.get("live"), dict) else None
    if not live or any(not str(live.get(k) or "").strip() for k in LIVE_REQUIRED):
        return None
    if not Path(str(live["session_script"])).expanduser().is_file() or not Path(str(live["isaac_python"])).expanduser().is_file():
        return None
    return dict(live)


def build_live_argv(server: str, job_id: int, params: dict[str, Any], live: dict[str, Any], jet: dict[str, str],
                    work_dir: Path) -> list[str]:
    argv = [sys.executable, str(Path(__file__).with_name("live_session.py")), "--server", server, "--job-id", str(job_id),
            "--config-json", json.dumps(live), "--hf-repo", str(params["hf_repo"]), "--hf-commit", str(params["hf_commit"]),
            "--model-id", str(params["model_id"]), "--family", str(params.get("model_type") or "turbovla"),
            "--robot-id", str(params.get("robot_id") or "franka_fr3"), "--profile", str(params["agent_profile"]),
            "--jetson", jet["ssh"], "--max-minutes", str(params.get("max_minutes") or 20),
            "--exec-steps", str(params.get("exec_steps") or 10), "--work-dir", str(work_dir / "jobs")]
    if params.get("bundle_version"):
        argv += ["--bundle-version", str(params["bundle_version"])]
    if jet.get("key"):
        argv += ["--jetson-key", jet["key"]]
    return argv


def jetson_reachable(jet: dict[str, str]) -> bool:
    """SSH bằng khóa vào được và có trtexec: chỉ khi đó mới nhận job đo."""
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5"]
    if jet.get("key"):
        cmd += ["-i", str(Path(jet["key"]).expanduser())]
    try:
        p = subprocess.run([*cmd, jet["ssh"], "test -x /usr/src/tensorrt/bin/trtexec"], capture_output=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return p.returncode == 0


def build_jetson_bench_argv(params: dict[str, Any], jet: dict[str, str], bundle_dir: Path, job_dir: Path) -> list[str]:
    argv = [sys.executable, str(Path(__file__).with_name("jetson_bench.py")), "--bundle-dir", str(bundle_dir),
            "--ssh", jet["ssh"], "--remote-dir", jet.get("remote_dir") or "p005-bench", "--work-dir", str(job_dir),
            "--out", str(job_dir / "jetson_bench.json")]
    if jet.get("key"):
        argv += ["--key", jet["key"]]
    if params.get("lengths"):
        argv += ["--lengths", ",".join(str(int(x)) for x in params["lengths"])]
    if params.get("iterations"):
        argv += ["--iterations", str(int(params["iterations"]))]
    if params.get("obs_dir"):
        argv += ["--obs-dir", str(params["obs_dir"])]
    return argv


def _prepare_hf_inputs(
    params: dict[str, Any], work_dir: Path, job_dir: Path, hf_token: str | None
) -> tuple[Path | None, Path | None]:
    """Tải dataset vào `work_dir/cache/datasets/` (giữ lại) và checkpoint cha vào `job_dir/init/` (xóa sau khi xong)."""
    dataset_dir: Path | None = None
    init_dir: Path | None = None
    cache_datasets = work_dir / "cache" / "datasets"

    ds_repo = params.get("hf_repo") or params.get("dataset_hf_repo")
    ds_rev = params.get("hf_revision") or params.get("dataset_hf_revision")
    if ds_repo and ds_rev:
        from src.services.hf_sync import download_artifact  # noqa: PLC0415

        repo_type = "model" if params.get("hf_repo_type") == "model" else "dataset"
        ds_key = str(params.get("dataset") or str(ds_repo).replace("/", "__"))
        dest = cache_datasets / f"{ds_key}@{str(ds_rev)[:8]}"
        dataset_dir = download_artifact(
            str(ds_repo), revision=str(ds_rev), repo_type=repo_type, local_dir=dest, token=hf_token
        )
    elif params.get("dataset"):
        ds_id = str(params["dataset"])
        for candidate in (cache_datasets / ds_id, work_dir / "datasets" / "lerobot" / ds_id, work_dir / "datasets" / ds_id):
            if candidate.is_dir():
                dataset_dir = candidate
                break

    init_repo = params.get("init_hf_repo")
    init_rev = params.get("init_hf_revision")
    if init_repo and init_rev:
        from src.services.hf_sync import download_artifact  # noqa: PLC0415

        dest = job_dir / "init"
        init_dir = download_artifact(
            str(init_repo), revision=str(init_rev), repo_type="model", local_dir=dest, token=hf_token
        )

    return dataset_dir, init_dir


def build_train_argv(
    params: dict[str, Any],
    work_dir: Path,
    caps: dict[str, Any],
    *,
    job_id: int | None = None,
    dataset_dir: Path | None = None,
    init_dir: Path | None = None,
) -> tuple[list[str], Path]:
    """Dựng lệnh `lerobot_train` trong đúng 1 thư mục `work_dir`: dataset ở `cache/datasets/`, output ở `jobs/job_<id>/output/`."""
    run_name = str(params.get("run") or f"run_{int(time.time())}")
    dataset_id = str(params.get("dataset") or "dataset")
    model_type = str(params.get("model") or "act")
    steps = int(params.get("steps") or 100)
    batch_size = int(params.get("batch_size") or 8)
    save_freq = int(params.get("save_freq") or min(steps, 10000))
    gpu_name = str(caps.get("gpu_name") or "").lower()
    if (caps.get("gpu_count") or 0) > 0:
        device = "mps" if ("apple" in gpu_name or "mps" in gpu_name) else "cuda"
    else:
        device = "cpu"

    job_dir = work_dir / "jobs" / (f"job_{job_id}" if job_id is not None else run_name)
    out_dir = job_dir / "output" / run_name
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    ds_root = dataset_dir or (work_dir / "cache" / "datasets" / dataset_id)
    head = (
        [f"--policy.path={init_dir}", f"--policy.device={device}"]
        if init_dir is not None
        else [f"--policy.type={model_type}", f"--policy.device={device}"]
    )
    argv = [
        sys.executable,
        "-m",
        "lerobot.scripts.lerobot_train",
        *head,
        f"--dataset.repo_id=local/{dataset_id}",
        f"--dataset.root={ds_root}",
        "--dataset.video_backend=pyav",
        "--policy.push_to_hub=false",
        f"--batch_size={batch_size}",
        f"--log_freq={max(1, min(200, steps // 10))}",
        "--wandb.enable=false",
        f"--steps={steps}",
        f"--save_freq={save_freq}",
        f"--output_dir={out_dir}",
        f"--job_name={run_name}",
    ]
    if params.get("lr") is not None:
        argv.append(f"--policy.optimizer_lr={float(params['lr']):g}")
    return argv, out_dir


def _parse_job_command(cmd_raw: Any) -> list[str]:
    if isinstance(cmd_raw, list):
        return [str(x) for x in cmd_raw]
    text = str(cmd_raw or "").strip()
    if not text:
        return []
    if text.startswith("["):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except json.JSONDecodeError:
            pass
    return shlex.split(text)


def _upload_and_cleanup(
    out_dir: Path | None,
    params: dict[str, Any],
    work_dir: Path,
    hf_token: str | None,
    default_repo: str | None = None,
    cleanup_dirs: list[Path] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Đẩy thư mục output lên Hugging Face Hub; chỉ xóa thư mục cục bộ sau khi upload thành công."""
    logs: list[str] = []
    target_dir = out_dir
    if target_dir is None:
        raw = params.get("output_dir") or params.get("hf_upload_dir")
        if raw:
            p = Path(str(raw))
            target_dir = p if p.is_absolute() else work_dir / p

    upload_repo = params.get("hf_upload_repo") or default_repo or os.environ.get("HF_ARTIFACT_REPO")
    if target_dir is None or not target_dir.is_dir() or not upload_repo or not hf_token:
        return {}, logs

    from src.services.hf_sync import upload_artifact  # noqa: PLC0415

    repo_type = "dataset" if params.get("hf_upload_type") == "dataset" else "model"
    subpath = str(params.get("run") or target_dir.name)
    ref = upload_artifact(
        target_dir,
        str(upload_repo),
        repo_type=repo_type,
        path_in_repo=subpath,
        commit_message=f"Runner upload for {subpath}",
        token=hf_token,
    )
    logs.append(f"[runner] đã đẩy checkpoint lên Hugging Face: {ref.repo_id}@{ref.revision} ({subpath})\n")

    # Chỉ dọn đĩa sau khi đẩy lên HF thành công (giữ nguyên HF_HOME cache để job sau tải nhanh).
    shutil.rmtree(target_dir, ignore_errors=True)
    logs.append(f"[runner] đã dọn thư mục tạm sau khi upload: {target_dir}\n")
    for extra_dir in cleanup_dirs or []:
        if extra_dir.exists():
            shutil.rmtree(extra_dir, ignore_errors=True)
            logs.append(f"[runner] đã dọn thư mục đầu vào tạm: {extra_dir}\n")

    return {"hf_repo": ref.repo_id, "hf_revision": ref.revision, "hf_repo_type": ref.repo_type, "cleaned_up": True}, logs


def run_claimed_job(
    server: str,
    token: str,
    job: dict[str, Any],
    work_dir: Path,
    caps: dict[str, Any],
    hf_token: str | None,
    hf_repo: str | None = None,
    min_free_vram_gb: float = 0.0,
    jetson: dict[str, str] | None = None,
    live: dict[str, Any] | None = None,
) -> None:
    job_id = int(job["id"])
    job_type = str(job.get("type") or "")
    params = job.get("params") or {}
    cmd_raw = job.get("command") or ""
    stop_hb = threading.Event()
    cancelled = threading.Event()
    proc_box: list[subprocess.Popen[str]] = []

    def _hb_loop() -> None:
        while not stop_hb.wait(20):
            try:
                resp = api_call(
                    server,
                    token,
                    "POST",
                    "/api/runners/heartbeat",
                    {"capabilities": caps, "current_job_id": job_id},
                )
            except RunnerRevokedError:
                resp = {"cancel_requested": True}  # token bị thu hồi giữa job: dừng job, vòng ngoài sẽ thoát
            except Exception as exc:
                print(f"[runner] heartbeat error: {exc}", file=sys.stderr)
                continue
            if (resp or {}).get("cancel_requested") and not cancelled.is_set():
                cancelled.set()
                print(f"[runner] server yêu cầu hủy job #{job_id}", file=sys.stderr)
                for p in proc_box:
                    if p.poll() is None:
                        p.terminate()

    hb_thread = threading.Thread(target=_hb_loop, daemon=True)
    hb_thread.start()
    t0 = time.monotonic()
    exit_code = 1
    result: dict[str, Any] = {}
    out_dir: Path | None = None
    try:
        fresh_caps = detect_capabilities(work_dir)
        vram_ok, vram_err, vram_meta = check_vram_preflight(
            job_type, params, fresh_caps, floor_gb=min_free_vram_gb
        )
        if not vram_ok:
            api_call(server, token, "POST", f"/api/runners/jobs/{job_id}/log", {"text": f"[runner] {vram_err}\n"})
            result = {"error": vram_err, **vram_meta}
            return

        job_env = None  # live_session: token runner qua biến môi trường, không nằm trong argv (log, ps)
        job_dir = work_dir / "jobs" / f"job_{job_id}"
        job_dir.mkdir(parents=True, exist_ok=True)
        dataset_dir, init_dir = _prepare_hf_inputs(params, work_dir, job_dir, hf_token)
        bench_out: Path | None = None
        if job_type == "jetson_bench":
            if not jetson:
                raise RuntimeError("Runner này không có [jetson] trong config.toml")
            bundle_dir = Path(str(params.get("bundle_dir") or ""))
            if params.get("bundle_hf_repo") and params.get("bundle_hf_revision"):
                from src.services.hf_sync import download_artifact  # noqa: PLC0415

                got = download_artifact(str(params["bundle_hf_repo"]), revision=str(params["bundle_hf_revision"]),
                                        repo_type="model", local_dir=job_dir / "bundle", token=hf_token)
                bundle_dir = got / str(params.get("bundle_subdir") or "")
            if not (bundle_dir / "manifest.json").is_file():
                raise RuntimeError(f"Không thấy bundle (manifest.json) ở {bundle_dir}")
            argv = build_jetson_bench_argv(params, jetson, bundle_dir, job_dir)
            bench_out = job_dir / "jetson_bench.json"
        elif job_type == "live_session":
            if not (jetson and live):
                raise RuntimeError("Runner này thiếu [jetson] hoặc [live] trong config.toml")
            argv = build_live_argv(server, job_id, params, live, jetson, work_dir)
            job_env = {**os.environ, "RUNNER_TOKEN": token}
        elif job_type == "train" and str(params.get("runner", "lerobot")) == "lerobot" and str(params.get("model") or "act") in ("act", "smolvla"):
            argv, out_dir = build_train_argv(
                params, work_dir, fresh_caps, job_id=job_id, dataset_dir=dataset_dir, init_dir=init_dir
            )
        else:
            argv = _parse_job_command(cmd_raw)
        if not argv:
            raise RuntimeError(f"Job #{job_id} không có command để thực thi")
        proc = subprocess.Popen(
            argv,
            cwd=str(work_dir),
            env=job_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        proc_box.append(proc)
        assert proc.stdout is not None
        buf: list[str] = []
        last_flush = time.monotonic()
        for line in proc.stdout:
            buf.append(line)
            if len(buf) >= 20 or (time.monotonic() - last_flush) >= 2.0:
                api_call(server, token, "POST", f"/api/runners/jobs/{job_id}/log", {"text": "".join(buf)})
                buf.clear()
                last_flush = time.monotonic()
        if buf:
            api_call(server, token, "POST", f"/api/runners/jobs/{job_id}/log", {"text": "".join(buf)})
        exit_code = proc.wait()
        if cancelled.is_set():
            exit_code = exit_code or 130
        elif exit_code == 0 and bench_out is not None:
            result = json.loads(bench_out.read_text(encoding="utf-8"))
        elif exit_code == 0:
            result, upload_logs = _upload_and_cleanup(
                out_dir, params, work_dir, hf_token, default_repo=hf_repo, cleanup_dirs=[job_dir]
            )
            if upload_logs:
                api_call(server, token, "POST", f"/api/runners/jobs/{job_id}/log", {"text": "".join(upload_logs)})
    except Exception as exc:
        try:
            api_call(server, token, "POST", f"/api/runners/jobs/{job_id}/log", {"text": f"[runner] lỗi: {exc}\n"})
        except Exception:
            pass
        result = {"error": str(exc)}
    finally:
        stop_hb.set()
        hb_thread.join(timeout=2)
        wall = round(time.monotonic() - t0, 2)
        status = "cancelled" if cancelled.is_set() else ("succeeded" if exit_code == 0 else "failed")
        api_call(
            server,
            token,
            "POST",
            f"/api/runners/jobs/{job_id}/finish",
            {"status": status, "exit_code": exit_code, "wall_seconds": wall, "result": result or None},
        )


def load_toml_config(explicit_path: str | None) -> dict[str, Any]:
    candidates = [Path(explicit_path)] if explicit_path else list(DEFAULT_CONFIG_PATHS)
    for path in candidates:
        if path.is_file():
            with path.open("rb") as f:
                data = tomllib.load(f)
            print(f"[runner] loaded config from {path}")
            return data
    if explicit_path:
        raise SystemExit(f"Không tìm thấy file config: {explicit_path}")
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(description="GraspTransfer GPU Runner")
    parser.add_argument("--config", default=os.environ.get("RUNNER_CONFIG"), help="Đường dẫn file config.toml")
    parser.add_argument("--server", default=None)
    parser.add_argument("--token", default=None)
    parser.add_argument("--work-dir", default=None)
    parser.add_argument("--poll-seconds", type=float, default=None)
    parser.add_argument("--once", action="store_true", help="Nhận tối đa 1 job rồi thoát (dùng cho test/CI).")
    args = parser.parse_args()

    cfg = load_toml_config(args.config)
    runner_cfg = cfg.get("runner") if isinstance(cfg.get("runner"), dict) else {}
    hf_cfg = cfg.get("huggingface") if isinstance(cfg.get("huggingface"), dict) else {}

    server = str(
        args.server or runner_cfg.get("url") or os.environ.get("STUDIO_SERVER_URL") or DEFAULT_SERVER_URL
    ).strip()
    token = str(args.token or runner_cfg.get("token") or os.environ.get("RUNNER_TOKEN") or "").strip()
    work_dir_raw = str(args.work_dir or runner_cfg.get("work_dir") or os.environ.get("RUNNER_WORK_DIR") or ".")
    poll_seconds = float(args.poll_seconds if args.poll_seconds is not None else cfg.get("check_interval", 5.0))
    hf_token = str(hf_cfg.get("token") or os.environ.get("HF_TOKEN") or "").strip() or None
    hf_repo = str(hf_cfg.get("artifact_repo") or os.environ.get("HF_ARTIFACT_REPO") or "").strip() or None
    min_free_vram_gb = float(
        runner_cfg.get("min_free_vram_gb")
        or os.environ.get("RUNNER_MIN_FREE_VRAM_GB")
        or 0.0
    )

    if not token:
        raise SystemExit("Thiếu token: điền [runner].token trong config.toml, truyền --token hoặc đặt RUNNER_TOKEN")

    work_dir = Path(work_dir_raw).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(work_dir / "cache" / "hf"))
    jetson = jetson_config(cfg)
    live = live_config(cfg)
    reach = {"at": -1e9, "ok": False}

    def capabilities() -> dict[str, Any]:
        c = detect_capabilities(work_dir)
        if jetson and time.monotonic() - reach["at"] > 60:  # kiểm SSH tới Jetson tối đa mỗi phút một lần
            reach.update(at=time.monotonic(), ok=jetson_reachable(jetson))
        c["jetson_ssh"] = [jetson["name"]] if jetson and reach["ok"] else []
        c["live_session"] = bool(live and c["jetson_ssh"] and c.get("has_isaac_sim", True))
        return c

    caps = capabilities()
    if jetson:
        print(f"[runner] Jetson {jetson['name']} ({jetson['ssh']}): "
              + ("SSH + trtexec OK, nhận job jetson_bench" if caps["jetson_ssh"] else "chưa vào được, chưa nhận job đo"))
    print(
        f"[runner] starting on {caps.get('hostname')} -> {server} "
        f"(gpu={caps.get('gpu_name')}, vram={caps.get('gpu_vram_gb')}GB, "
        f"cpu={caps.get('cpu_model')} x{caps.get('cpu_cores')}, ram={caps.get('ram_total_gb')}GB)"
    )

    while True:
        try:
            caps = capabilities()
            resp = api_call(server, token, "POST", "/api/runners/claim", {"capabilities": caps})
            job = (resp or {}).get("job")
            if job:
                print(f"[runner] claimed job #{job['id']} ({job['type']})")
                run_claimed_job(
                    server,
                    token,
                    job,
                    work_dir,
                    caps,
                    job.get("hf_token") or hf_token,  # token riêng của chủ job (runner của chính họ), không thì của runner
                    hf_repo=hf_repo,
                    min_free_vram_gb=min_free_vram_gb,
                    jetson=jetson,
                    live=live,
                )
                if args.once:
                    break
                continue
        except RunnerRevokedError as exc:
            raise SystemExit(f"[runner] token không hợp lệ hoặc đã bị thu hồi trên web, dừng runner: {exc}") from exc
        except Exception as exc:
            print(f"[runner] poll error: {exc}", file=sys.stderr)
        if args.once:
            break
        time.sleep(poll_seconds)


if __name__ == "__main__":
    main()
