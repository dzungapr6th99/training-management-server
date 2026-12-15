"""Minimal job runner (S3): one worker thread runs queued jobs one at a time, which also acts as the GPU lock (train and
Isaac eval never overlap, as required by CLAUDE.md). Each job is a subprocess whose stdout/stderr go to logs/studio/job_<id>.log.
Only `train` jobs exist so far. A finished train job writes results/train_<run>.json (same fields as train_pipeline.py) and
triggers a reindex so the new run/checkpoints appear in the UI."""
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import config as C
from . import db, groot, indexer, train_configs

JOB_LOGS = C.LOGS / "studio"
ENV_PY = C.TRAIN_PYTHON                     # STUDIO_TRAIN_PYTHON
TRAIN_MODULE = [str(ENV_PY), "-m", "lerobot.scripts.lerobot_train"]
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{2,59}$")
# SmolVLA base checkpoints per robot state dimension (STUDIO_SMOLVLA_BASE_16D / _8D)
SMOLVLA_BASE = C.SMOLVLA_BASE
IS_WINDOWS = sys.platform == "win32"

_wake = threading.Event()
_procs: dict[int, subprocess.Popen] = {}
_cancel: set[int] = set()
_lock = threading.Lock()
_started = False


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def can_train():
    """True when the training interpreter exists (a viewer-only install has none)."""
    return ENV_PY.exists()


GPU_ID_RE = re.compile(r"^\d+(,\d+)*$")


def hf_env(gpu_id: str | None = None):
    env = dict(os.environ)
    env.update({"HF_HOME": str(C.HF_HOME), "HF_HUB_OFFLINE": C.HF_HUB_OFFLINE,
                "HF_DATASETS_CACHE": str(C.HF_DATASETS_CACHE),   # keep it short on Windows: avoids WinError 206
                "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "TOKENIZERS_PARALLELISM": "false"})
    if gpu_id:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    return env


def _hf_snapshot(repo: str) -> Path | None:
    """Local snapshot dir of a cached HF Hub repo (avoids Windows backslash bug in lerobot)."""
    snaps_dir = C.HF_HOME / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots"
    if not snaps_dir.is_dir():
        return None
    snaps = sorted(p for p in snaps_dir.iterdir() if p.is_dir())
    return snaps[-1] if snaps else None


def gpus_info() -> list[dict]:
    """Return all local NVIDIA GPUs with index, name, memory (GiB), utilization (%), temp (°C), and power (W)."""
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if r.returncode != 0 or not r.stdout.strip():
            return []
        out = []
        for line in r.stdout.strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) < 4:
                continue
            idx = int(parts[0])
            name = parts[1]
            used, total = float(parts[2]) / 1024, float(parts[3]) / 1024
            util = float(parts[4]) if len(parts) > 4 and parts[4] not in ("[N/A]", "") else 0.0
            temp = float(parts[5]) if len(parts) > 5 and parts[5] not in ("[N/A]", "") else 0.0
            pwr = float(parts[6]) if len(parts) > 6 and parts[6] not in ("[N/A]", "") else 0.0
            out.append({
                "index": idx, "name": name,
                "used_gib": round(used, 2), "total_gib": round(total, 1), "free_gib": round(total - used, 2),
                "util_pct": round(util, 0), "temp_c": round(temp, 0), "power_w": round(pwr, 1),
            })
        return out
    except Exception:
        return []


def gpu_info(gpu_id: int | str | None = None):
    """Return telemetry for a chosen GPU, or the GPU with the most free VRAM when omitted."""
    gpus = gpus_info()
    if not gpus:
        return None
    if gpu_id is not None and str(gpu_id).strip() not in ("", "auto"):
        first = int(str(gpu_id).split(",")[0].strip())
        for g in gpus:
            if g["index"] == first:
                return g
    return max(gpus, key=lambda g: g["free_gib"])


def resolve_gpu_id(gpu_id: str | None) -> str | None:
    """Resolve 'auto'/None to the GPU index with the highest free VRAM, or validate explicit '0' / '1,2'."""
    raw = (gpu_id or "").strip()
    gpus = gpus_info()
    if not raw or raw == "auto":
        if not gpus:
            return os.environ.get("STUDIO_DEFAULT_GPU", "").strip() or None
        best = max(gpus, key=lambda g: g["free_gib"])
        return str(best["index"])
    if not GPU_ID_RE.fullmatch(raw):
        raise ValueError("gpu_id phải là 'auto', số thứ tự GPU (vd: '0', '1') hoặc danh sách cách nhau dấu phẩy (vd: '1,2')")
    if gpus:
        avail = {g["index"] for g in gpus}
        chosen = [int(x) for x in raw.split(",")]
        missing = [x for x in chosen if x not in avail]
        if missing:
            raise ValueError(f"GPU {missing} không tồn tại trên máy này (hiện có GPU: {sorted(avail)})")
    return raw


def _resolve_mode_and_params(cfg, mode_id, modules, steps, batch_size, extra_params):
    """Merge mode defaults with user overrides and return (mode, active_modules, values, cli_args)."""
    modes = {m["id"]: m for m in cfg.get("modes", [])}
    default_mode = next((m for m in cfg.get("modes", []) if m.get("recommended")), cfg["modes"][0])
    mode = modes.get(mode_id) if mode_id else default_mode
    if not mode:
        raise ValueError(f"mode_id '{mode_id}' không tồn tại trong config '{cfg['id']}'")

    active_modules = dict(mode.get("modules") or {})
    if modules:
        for k, v in modules.items():
            active_modules[k] = bool(v)

    values = dict(mode.get("defaults") or {})
    if extra_params:
        for k, v in extra_params.items():
            if v is not None:
                values[k] = v
    if steps is not None:
        values["steps"] = int(steps)
    if batch_size is not None:
        values["batch_size"] = int(batch_size)

    eff_steps = int(values.get("steps") or 100)
    eff_batch = int(values.get("batch_size") or 8)
    if not 1 <= eff_steps <= C.TRAIN_MAX_STEPS or not 1 <= eff_batch <= C.TRAIN_MAX_BATCH:
        raise ValueError(f"steps phải 1–{C.TRAIN_MAX_STEPS} và batch_size 1–{C.TRAIN_MAX_BATCH}")
    if "save_steps" in values and values["save_steps"] is not None:
        values["save_steps"] = max(1, min(int(values["save_steps"]), eff_steps))

    cli_args: list[str] = []
    # Module train/freeze flags
    for mod in cfg.get("architecture", []):
        k = mod["key"]
        if k not in active_modules:
            continue
        flag = mod.get("cli_true") if active_modules[k] else mod.get("cli_false")
        if flag:
            cli_args.append(str(flag))

    # Parameter flags
    for p in cfg.get("params", []):
        pk = p["key"]
        if pk not in values or values[pk] is None or values[pk] == "":
            continue
        val = values[pk]
        ptype = p.get("type", "str")
        if ptype == "bool":
            flag = p.get("cli_true") if bool(val) else p.get("cli_false")
            if flag:
                cli_args.append(str(flag))
            continue
        if ptype == "int":
            val = int(val)
        elif ptype == "float":
            val = float(val)
        else:
            val = str(val)
        tmpl = p.get("cli")
        if tmpl:
            cli_args.append(tmpl.format(v=val))

    # Extra static/templated args from config
    fmt_ctx = {**values, "steps": eff_steps, "batch_size": eff_batch}
    for arg in cfg.get("extra_args", []):
        try:
            cli_args.append(arg.format(**fmt_ctx))
        except KeyError:
            cli_args.append(arg)

    return mode, active_modules, values, cli_args


# ------------------------------------------------------------------------------------------------ submit / control
def build_train(dataset_id, model_type, steps, batch_size, run_name, mode_id=None, modules=None,
                extra_params=None, gpu_id=None, preview=False):
    """Return (cmd, params) or raise ValueError with a user-facing message.
    When preview=True, returns (cmd, params, warnings) without failing on missing local weights/env."""
    cfg = train_configs.get_config(model_type)
    if not cfg:
        avail = ", ".join(c["id"] for c in train_configs.list_configs())
        raise ValueError(f"model_type '{model_type}' không tồn tại (hỗ trợ: {avail})")

    warnings: list[str] = []
    runner = cfg["runner"]
    resolved_gpu = resolve_gpu_id(gpu_id)
    n_gpus = len(resolved_gpu.split(",")) if resolved_gpu else 1

    with db.session() as con:
        ds = db.one(con, "SELECT * FROM dataset WHERE id=?", (dataset_id,))
    if not ds:
        raise ValueError(f"dataset '{dataset_id}' không tồn tại")
    if not preview:
        if not (C.ROOT / ds["path"] / "data").exists():
            raise ValueError(f"dataset '{dataset_id}' trên máy này chỉ có metadata (không có data/video) nên không train được")
        if ds["status"] == "superseded":
            raise ValueError("dataset là bản cũ đã được thay thế")
        if not NAME_RE.match(run_name or ""):
            raise ValueError("tên run phải gồm chữ/số/_/- (3–60 ký tự)")
        if (C.OUTPUTS / run_name).exists():
            raise ValueError(f"outputs/{run_name} đã tồn tại; chọn tên khác (app không ghi đè kết quả cũ)")

    mode, active_modules, values, cfg_args = _resolve_mode_and_params(
        cfg, mode_id, modules, steps, batch_size, extra_params
    )
    eff_steps = int(values.get("steps") or steps or 100)
    eff_batch = int(values.get("batch_size") or batch_size or 8)
    if str(values.get("holdout_every") or "0") == "1":
        raise ValueError("Giữ riêng 1/1 episode nghĩa là không còn gì để train; dùng 0 hoặc từ 2 trở lên")
    preset = active_modules == (mode.get("modules") or {})  # the preset's own number also covers its batch size
    vram_est = train_configs.estimate_vram(cfg, mode["id"], None if preset else active_modules)
    gi = gpu_info(resolved_gpu)
    if gi and vram_est > gi["total_gib"]:
        warnings.append(f"Ước lượng ~{vram_est:g} GiB VRAM vượt quá GPU #{gi['index']} {gi['name']} ({gi['total_gib']:g} GiB): có thể OOM hoặc tràn shared memory rất chậm.")

    out = C.OUTPUTS / (run_name or f"preview_{cfg['id']}")
    base_meta = cfg.get("base_model") or {}
    init = base_meta.get("label") or cfg["name"]

    if runner == "groot_native":
        src_dir = C.ROOT / ds["path"]
        if dataset_id not in groot.prepared_datasets():
            warnings.append(
                f"Lần đầu chạy GR00T trên '{dataset_id}': job sẽ tự động tạo thư mục chuẩn NVIDIA Isaac-GR00T "
                f"(groot/{dataset_id}/meta/modality.json) ở bước [1/2] rồi vào thẳng train [2/2]."
            )
        groot_args = list(cfg_args)
        if n_gpus > 1:
            groot_args = [f"--num-gpus={n_gpus}" if a.startswith("--num-gpus=") else a for a in groot_args]
            if not any(a.startswith("--num-gpus=") for a in groot_args):
                groot_args.insert(0, f"--num-gpus={n_gpus}")
        cmd = groot.command(dataset_id, out, eff_steps, eff_batch, extra_args=groot_args,
                            source_dir=src_dir, cuda_devices=resolved_gpu, preview=preview)
    elif runner == "openpi_native":
        repo_env = base_meta.get("repo_env") or "STUDIO_OPENPI_REPO"
        py_env = base_meta.get("python_env") or "STUDIO_OPENPI_PYTHON"
        repo_val = os.environ.get(repo_env, "").strip()
        py_val = os.environ.get(py_env, "").strip()
        backend = str(values.get("openpi_backend") or base_meta.get("default_backend") or "pytorch")
        entrypoint = "scripts/train_pytorch.py" if backend == "pytorch" else "scripts/train.py"
        openpi_cfg = str(values.get("openpi_config") or mode.get("openpi_config") or base_meta.get("default_config") or f"{cfg['id']}_lora")
        if not repo_val:
            msg = (f"Bản gốc '{cfg['name']}' (Physical-Intelligence/openpi) cần khai báo {repo_env} "
                   f"(và tùy chọn {py_env}) trong file .env trước khi chạy.")
            if preview:
                warnings.append(msg)
                launcher = ["uv", "run", f"<{repo_env}>/{entrypoint}"]
            else:
                raise ValueError(msg)
        else:
            script_path = Path(repo_val) / entrypoint
            if not preview and not script_path.is_file():
                raise ValueError(f"Không tìm thấy '{script_path}' (kiểm tra {repo_env} trong .env).")
            launcher = [py_val, str(script_path)] if py_val else ["uv", "run", "--directory", repo_val, entrypoint]
        env_prefix = ["env", "XLA_PYTHON_CLIENT_MEM_FRACTION=0.9"] if backend == "jax" and not IS_WINDOWS else []
        cmd = [
            *env_prefix, *launcher, openpi_cfg,
            f"--exp-name={run_name}",
            f"--checkpoint-base-dir={C.OUTPUTS}",
            f"--data.repo-id={C.ROOT / ds['path']}",
            *cfg_args,
            "--overwrite",
        ]
    elif runner == "lerobot":
        if not can_train():
            msg = f"máy này chưa có môi trường train LeRobot (thiếu {ENV_PY}; đặt STUDIO_TRAIN_PYTHON trong .env)"
            if preview:
                warnings.append(msg)
            else:
                raise ValueError(msg)
        policy_type = base_meta.get("policy_type") or cfg["id"]
        if base_meta.get("use_smolvla_base_map"):
            base = SMOLVLA_BASE.get(ds["state_dim"])
            if not base or not base.exists():
                msg = f"không có base SmolVLA cho state {ds['state_dim']}-D (cần STUDIO_SMOLVLA_BASE_{ds['state_dim']}D)"
                if preview:
                    warnings.append(msg)
                    head = [f"--policy.type={policy_type}", f"--policy.device={C.POLICY_DEVICE}"]
                else:
                    raise ValueError(msg)
            else:
                head = [f"--policy.path={base}"]
                init = C.rel(base)
        elif base_meta.get("hub_repo"):
            repo = base_meta["hub_repo"]
            flag = base_meta.get("hub_flag") or "--policy.pretrained_path"
            snap = _hf_snapshot(repo)
            if not snap:
                msg = f"Chưa thấy cache local của '{repo}' trong HF_HOME ({C.HF_HOME}). Tải về trước khi chạy offline."
                if preview:
                    warnings.append(msg)
                    head = [f"--policy.type={policy_type}", f"{flag}={repo}", f"--policy.device={C.POLICY_DEVICE}"]
                else:
                    raise ValueError(msg)
            else:
                head = [f"--policy.type={policy_type}", f"{flag}={snap}", f"--policy.device={C.POLICY_DEVICE}"]
                init = f"{repo} (local snapshot)"
        else:
            head = [f"--policy.type={policy_type}", f"--policy.device={C.POLICY_DEVICE}"]

        emitted_keys = {a.split("=", 1)[0] for a in cfg_args}
        common = [
            f"--dataset.repo_id=local/{dataset_id}",
            f"--dataset.root={C.ROOT / ds['path']}",
            "--dataset.video_backend=pyav",
            "--policy.push_to_hub=false",
            f"--log_freq={max(1, min(200, eff_steps // 10))}",
            "--wandb.enable=false",
            f"--output_dir={out}",
            f"--job_name={run_name}",
        ]
        if "--num_workers" not in emitted_keys:
            common.append(f"--num_workers={C.TRAIN_NUM_WORKERS}")
        if "--batch_size" not in emitted_keys:
            common.append(f"--batch_size={eff_batch}")
        if "--steps" not in emitted_keys:
            common.append(f"--steps={eff_steps}")
        if "--save_freq" not in emitted_keys:
            common.append(f"--save_freq={max(1, min(eff_steps, 10000))}")
        cmd = [*TRAIN_MODULE, *head, *cfg_args, *common]
    else:  # external_cmd (official Xiaomi-Robotics-0, Stanford tonyzhaozh/act, or future AI-uploaded repos)
        repo_env = base_meta.get("repo_env") or f"STUDIO_{cfg['id'].upper()}_REPO"
        py_env = base_meta.get("python_env") or f"STUDIO_{cfg['id'].upper()}_PYTHON"
        base_env = base_meta.get("base_env") or f"STUDIO_{cfg['id'].upper()}_BASE"
        entrypoint = base_meta.get("entrypoint") or "train.py"
        repo_val = os.environ.get(repo_env, "").strip()
        py_val = os.environ.get(py_env, "").strip() or "python"
        base_val = os.environ.get(base_env, "").strip() or base_meta.get("label")
        if not repo_val:
            msg = f"Bản gốc '{cfg['name']}' cần cài repo gốc và cấu hình {repo_env} (kèm {py_env}) trong file .env trước khi chạy."
            if preview:
                warnings.append(msg)
                script_path = f"<{repo_env}>/{entrypoint}"
            else:
                raise ValueError(msg)
        else:
            script_path = str(Path(repo_val) / entrypoint)
            if not preview and not Path(script_path).is_file():
                raise ValueError(f"Không tìm thấy entrypoint '{script_path}' (kiểm tra {repo_env} trong .env).")
        launcher = ([py_val, "-m", "torch.distributed.run", f"--nproc_per_node={n_gpus}", script_path]
                    if base_meta.get("use_torchrun") else [py_val, script_path])
        base_flags: list[str] = []
        model_flag = base_meta.get("model_flag", "--model_name_or_path")
        if model_flag and base_val:
            base_flags.append(f"{model_flag}={base_val}")
        data_flag = base_meta.get("data_flag", "--data_path")
        if data_flag:
            base_flags.append(f"{data_flag}={C.ROOT / ds['path']}")
        task_flag = base_meta.get("task_flag")
        if task_flag:
            base_flags.append(f"{task_flag}={dataset_id}")
        out_flag = base_meta.get("output_flag", "--output_dir")
        cmd = [*launcher, *base_flags, *cfg_args, f"{out_flag}={out}"]

    params_out = {
        "run": run_name,
        "dataset": dataset_id,
        "model": cfg["id"],
        "mode": mode["id"],
        "mode_name": mode["name"],
        "modules": active_modules,
        "steps": eff_steps,
        "batch_size": eff_batch,
        "hyperparams": values,
        "vram_est_gib": vram_est,
        "gpu_id": resolved_gpu,
        "init": init,
        "dataset_path": ds["path"],
    }
    if preview:
        return cmd, params_out, warnings
    return cmd, params_out


def resume_info(job) -> dict:
    """Check whether a stopped train job has checkpoints on disk that can be resumed."""
    if not job or job.get("type") != "train" or job.get("status") in ("running", "queued"):
        return {"can_resume": False, "last_checkpoint": None}
    params = db.jload(job["params"], {}) if isinstance(job.get("params"), str) else (job.get("params") or {})
    run = params.get("run")
    if not run:
        return {"can_resume": False, "last_checkpoint": None}
    out = C.OUTPUTS / run
    paths = indexer.checkpoint_paths(out)
    if not paths:
        return {"can_resume": False, "last_checkpoint": None}
    last_step = list(paths)[-1]
    model = params.get("model")
    if model == "groot":
        ok = (paths[last_step] / "trainer_state.json").is_file()
        return {"can_resume": ok, "last_checkpoint": last_step if ok else None}
    last_cfg = out / "checkpoints" / "last" / "pretrained_model" / "train_config.json"
    return {"can_resume": last_cfg.is_file(), "last_checkpoint": last_step if last_cfg.is_file() else None}


def build_resume(jid: int, batch_size: int | None = None, steps: int | None = None):
    """Build a resume job from an existing interrupted/cancelled/failed train job."""
    with db.session() as con:
        orig = db.one(con, "SELECT * FROM job WHERE id=?", (jid,))
    if not orig:
        raise ValueError(f"job #{jid} không tồn tại")
    info = resume_info(orig)
    if not info["can_resume"]:
        raise ValueError(f"job #{jid} không có checkpoint hợp lệ để resume")
    params = db.jload(orig["params"], {})
    run_name = params["run"]
    model_type = params["model"]
    dataset_id = params["dataset"]
    eff_steps = int(steps) if steps is not None else int(params.get("steps") or 10000)
    eff_batch = int(batch_size) if batch_size is not None else int(params.get("batch_size") or 1)
    out = C.OUTPUTS / run_name

    if model_type == "groot":
        cfg = train_configs.get_config("groot")
        hp = dict(params.get("hyperparams") or {})
        hp["resume_from_checkpoint"] = True
        hp["steps"] = eff_steps
        hp["batch_size"] = eff_batch
        mode, active_modules, values, cfg_args = _resolve_mode_and_params(
            cfg, params.get("mode"), params.get("modules"), eff_steps, eff_batch, hp
        )
        cmd = groot.command(dataset_id, out, eff_steps, eff_batch, extra_args=cfg_args)
        new_params = {
            **params,
            "steps": eff_steps,
            "batch_size": eff_batch,
            "hyperparams": values,
            "modules": active_modules,
            "mode": mode["id"],
            "mode_name": mode["name"],
            "resumed_from_job": jid,
            "resumed_from_checkpoint": info["last_checkpoint"],
        }
        return cmd, new_params

    # LeRobot resume
    last_cfg = out / "checkpoints" / "last" / "pretrained_model" / "train_config.json"
    if not last_cfg.is_file():
        raise ValueError(f"Không tìm thấy {last_cfg} để resume LeRobot")
    cmd = [*TRAIN_MODULE, f"--config_path={last_cfg}", "--resume=true", f"--steps={eff_steps}"]
    new_params = {
        **params,
        "steps": eff_steps,
        "batch_size": eff_batch,
        "resumed_from_job": jid,
        "resumed_from_checkpoint": info["last_checkpoint"],
    }
    return cmd, new_params


def _resolve_embodiment(state_dim: int | None) -> tuple[Path, str]:
    """Locate a matching `embodiment.yaml` (+ sibling URDF) and action_space for `state_dim`."""
    candidates: list[tuple[Path, str]] = []
    repo_res = C.ROOT.parents[1] / "robot-resource" if len(C.ROOT.parents) >= 2 else C.ROOT / "robot-resource"
    bundled = C.ROOT / "scripts" / "embodiments"

    if state_dim == 44:
        for base in (C.DESIGN, repo_res, bundled):
            candidates.append((base / "yellowarm_orca_dual_u8" / "embodiment.yaml", "joint_full"))
    elif state_dim in (18, 46):
        space = "arm_synergy_v1" if state_dim == 18 else "joint_full"
        candidates.append((C.DUAL_EMBODIMENT, space))
        for base in (C.DESIGN, repo_res, bundled):
            candidates.append((base / "yellowarm_orca_dual" / "embodiment.yaml", space))
    else:
        candidates.append((C.DUAL_EMBODIMENT, "joint_full"))
        for sub in ("yellowarm_orca_dual_u8", "yellowarm_orca_dual"):
            for base in (C.DESIGN, repo_res, bundled):
                candidates.append((base / sub / "embodiment.yaml", "joint_full"))

    for p, space in candidates:
        if p.is_file():
            try:
                urdf = json.loads(p.read_text(encoding="utf-8")).get("urdf")
                if urdf and (p.parent / urdf).is_file():
                    return p.resolve(), space
            except Exception:
                continue
    raise ValueError(
        f"Không tìm thấy embodiment.yaml + URDF khớp state_dim={state_dim} "
        f"(kiểm tra STUDIO_DESIGN_DIR hoặc scripts/embodiments/)."
    )


def build_export_bundle(
    model_id: str,
    bundle_id: str,
    version: str,
    robot_id: str = "yellowarm_orca_dual",
    sim_namespace: str = "yellowarm_sim",
    exec_steps: int = 16,
    cameras: str | None = None,
    dataset_id: str | None = None,
    gpu_id: str | None = None,
    overwrite: bool = False,
):
    """Build an `export_bundle` GPU job converting a trained checkpoint into a Schema-3 Robot-Agent-Monitor ONNX ZIP."""
    ident_re = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,80}$")
    for label, val in (("id", bundle_id), ("version", version), ("robot_id", robot_id)):
        if not ident_re.fullmatch(val or ""):
            raise ValueError(f"{label} '{val}' không hợp lệ (chỉ dùng chữ, số, _ hoặc -).")
    if not re.fullmatch(r"[A-Za-z0-9_]+_sim", sim_namespace or ""):
        raise ValueError("sim_namespace phải kết thúc bằng '_sim' (mặc định: yellowarm_sim).")

    with db.session() as con:
        m = db.one(con, "SELECT * FROM model WHERE id=?", (model_id,))
    if not m or not m.get("path"):
        raise ValueError(f"Không tìm thấy model '{model_id}'.")

    ckpt_dir = (C.ROOT / m["path"]).resolve()
    if not ckpt_dir.is_dir():
        raise ValueError(f"Thư mục checkpoint không tồn tại trên đĩa: {m['path']}")

    is_native_groot = (ckpt_dir / "processor_config.json").is_file() and (ckpt_dir / "embodiment_id.json").is_file()
    family = "groot" if is_native_groot else (m.get("model_type") or "smolvla")
    if family not in ("act", "smolvla", "groot"):
        raise ValueError(f"Robot Agent Monitor hiện hỗ trợ họ model act / smolvla / groot (model này là '{family}').")

    state_dim = m.get("state_dim")
    chunk_size = m.get("chunk_size") or 40
    if is_native_groot and not state_dim:
        _, state_dim, _, _, ng_chunk = indexer._native_groot_dims(ckpt_dir, indexer.read_json(ckpt_dir / "config.json") or {})
        chunk_size = ng_chunk or chunk_size
    if not (1 <= int(exec_steps) <= int(chunk_size)):
        raise ValueError(f"exec_steps phải nằm trong khoảng 1..{chunk_size}.")

    emb_path, action_space = _resolve_embodiment(state_dim)
    ds_id = dataset_id or m.get("dataset_id")
    cams_list = db.jload(m.get("cameras"), []) if isinstance(m.get("cameras"), str) else (m.get("cameras") or [])
    alias = {"base_0_rgb": "camera1", "left_wrist_0_rgb": "camera2", "right_wrist_0_rgb": "camera3", "head": "camera1"}
    default_cams = ",".join(alias.get(c, c) for c in cams_list) if cams_list else "camera1"
    cams_str = (cameras or default_cams).strip() or "camera1"

    C.BUNDLES.mkdir(parents=True, exist_ok=True)
    bundle_file = f"{bundle_id}_{version}.zip"
    out_zip = C.BUNDLES / bundle_file
    if out_zip.exists() and not overwrite:
        raise ValueError(f"Bundle '{bundle_file}' đã có sẵn trong bundles/ (có thể bấm Tải ngay, hoặc tích 'Ghi đè bundle cũ').")

    resolved_gpu = resolve_gpu_id(gpu_id)
    runner_script = C.ROOT / "scripts" / "run_export_bundle_job.py"

    if is_native_groot:
        if not ds_id:
            raise ValueError("Checkpoint GR00T chưa gắn dataset_id; chọn dataset đã dùng để train trên form xuất bundle.")
        prep_ds = groot.groot_datasets_root() / ds_id
        if not (prep_ds / "meta/modality.json").is_file():
            raise ValueError(
                f"Không tìm thấy thư mục dữ liệu chuẩn GR00T tại '{prep_ds}' (cần thiết để đối chiếu độ chính xác ONNX vs PyTorch)."
            )
        repo = C._path("STUDIO_GROOT_REPO", C.ROOT.parent / "Isaac-GR00T")
        groot_py = os.environ.get("STUDIO_GROOT_PYTHON") or groot.linux_path(repo / ".venv/bin/python")
        pkg_py = str(ENV_PY) if ENV_PY.exists() and not IS_WINDOWS else groot_py
        prefix = groot._wsl_prefix(repo, f"studio-export-{bundle_id}-{version}")
        host_py = "python3" if IS_WINDOWS else sys.executable
        cmd = [
            *prefix, host_py, groot.linux_path(runner_script),
            "--mode", "groot_native",
            "--checkpoint", groot.linux_path(ckpt_dir),
            "--dataset", groot.linux_path(prep_ds),
            "--out", groot.linux_path(out_zip),
            "--id", bundle_id,
            "--version", version,
            "--family", "groot",
            "--robot-id", robot_id,
            "--sim-namespace", sim_namespace,
            "--exec-steps", str(int(exec_steps)),
            "--embodiment", groot.linux_path(emb_path),
            "--cameras", cams_str,
            "--groot-python", groot_py,
            "--package-python", pkg_py,
        ]
    else:
        if not can_train():
            raise ValueError(f"Thiếu môi trường Python LeRobot ({ENV_PY}) để xuất ONNX.")
        cmd = [
            sys.executable, str(runner_script),
            "--mode", "lerobot",
            "--checkpoint", str(ckpt_dir),
            "--out", str(out_zip),
            "--id", bundle_id,
            "--version", version,
            "--family", family,
            "--robot-id", robot_id,
            "--sim-namespace", sim_namespace,
            "--exec-steps", str(int(exec_steps)),
            "--embodiment", str(emb_path),
            "--action-space", action_space,
            "--train-python", str(ENV_PY),
        ]

    params = {
        "model_id": model_id,
        "run": m.get("run_id") or bundle_id,
        "dataset": ds_id,
        "model": family,
        "bundle_id": bundle_id,
        "version": version,
        "bundle_file": bundle_file,
        "robot_id": robot_id,
        "sim_namespace": sim_namespace,
        "exec_steps": int(exec_steps),
        "cameras": cams_str,
        "gpu_id": resolved_gpu,
    }
    return cmd, params


def build_prepare_groot(dataset_id: str):
    """Build a CPU job to convert a Studio dataset into NVIDIA Isaac-GR00T native format."""
    with db.session() as con:
        ds = db.one(con, "SELECT * FROM dataset WHERE id=?", (dataset_id,))
    if not ds:
        raise ValueError(f"dataset '{dataset_id}' không tồn tại")
    src = C.ROOT / ds["path"]
    if not (src / "data").exists():
        raise ValueError(f"dataset '{dataset_id}' không có thư mục data/ trên máy này")
    cmd = groot.prepare_command(dataset_id, src)
    params = {"run": dataset_id, "dataset": dataset_id, "model": "groot_prepare"}
    return cmd, params


def submit(jtype, name, cmd, params, gpu=True):
    with db.session() as con:
        cur = con.execute("INSERT INTO job (type, name, status, command, params, gpu, created) VALUES (?,?,?,?,?,?,?)",
                          (jtype, name, "queued", db.jdump(cmd), db.jdump(params), int(gpu), now()))
        jid = cur.lastrowid
    _wake.set()
    return jid


def cancel(jid):
    with db.session() as con:
        j = db.one(con, "SELECT status, params FROM job WHERE id=?", (jid,))
        if not j:
            return None
        if j["status"] == "queued":
            con.execute("UPDATE job SET status='cancelled', ended=? WHERE id=?", (now(), jid))
            return "cancelled"
    if j["status"] == "running":
        with _lock:
            _cancel.add(jid)
            p = _procs.get(jid)
        if p and p.poll() is None:
            if IS_WINDOWS and db.jload(j["params"], {}).get("model") in ("groot", "groot_prepare"):
                # Run systemctl stop in a background thread so the HTTP response returns immediately
                # while Isaac-GR00T finishes the current step and saves its checkpoint on SIGTERM.
                run_id = db.jload(j["params"])["run"]
                threading.Thread(target=groot.cancel_wsl, args=(run_id,), daemon=True).start()
            elif IS_WINDOWS:
                subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
            else:
                os.killpg(p.pid, signal.SIGTERM)
        return "saving_and_stopping"
    return j["status"]


def tail_log(jid, n=80):
    p = JOB_LOGS / f"job_{jid}.log"
    if not p.exists():
        return []
    raw = p.read_bytes()[-200_000:].decode("utf-8", errors="replace")
    lines = [ln.rstrip() for part in raw.replace("\r", "\n").split("\n") for ln in [part] if ln.strip()]
    # collapse tqdm progress spam: keep only the last progress line
    out, last_bar = [], None
    for ln in lines:
        if ln.lstrip().startswith("Training:") or "it/s]" in ln or "step/s]" in ln:
            last_bar = ln
        else:
            out.append(ln)
    if last_bar:
        out.append(last_bar[-200:])
    return out[-n:]


# ------------------------------------------------------------------------------------------------ worker
def _gpu_free_gib(gpu_id: str | None = None):
    gpus = gpus_info()
    if not gpus:
        return None
    if gpu_id:
        wanted = {int(x) for x in str(gpu_id).split(",") if x.strip().isdigit()}
        matched = [g["free_gib"] for g in gpus if g["index"] in wanted]
        if matched:
            return min(matched)
    return max(g["free_gib"] for g in gpus)


def _run(job):
    jid = job["id"]
    cmd = db.jload(job["command"])
    params = db.jload(job["params"], {})
    target_gpu = params.get("gpu_id") or resolve_gpu_id("auto")
    JOB_LOGS.mkdir(parents=True, exist_ok=True)
    log = JOB_LOGS / f"job_{jid}.log"
    if job["gpu"]:
        free = _gpu_free_gib(target_gpu)
        if free is not None and free < C.GPU_MIN_FREE_GIB:
            gpu_label = f"GPU #{target_gpu}" if target_gpu is not None else "GPU"
            log.write_text(f"[studio] {gpu_label} chỉ còn {free:.1f} GiB trống (cần ≥ {C.GPU_MIN_FREE_GIB:g}): có tiến trình khác đang dùng GPU. Không chạy.\n", encoding="utf-8")
            _finish(job, 3, "failed", None)
            return
    t0 = time.time()
    with open(log, "ab") as lf:
        gpu_note = f" [CUDA_VISIBLE_DEVICES={target_gpu}]" if target_gpu else ""
        lf.write(f"[studio] {now()} job {jid} start{gpu_note}: {' '.join(map(str, cmd))}\n".encode())
        lf.flush()
        spawn = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW} if IS_WINDOWS
                 else {"start_new_session": True})
        p = subprocess.Popen(cmd, cwd=str(C.ROOT), env=hf_env(target_gpu), stdout=lf, stderr=subprocess.STDOUT, **spawn)
        with _lock:
            _procs[jid] = p
        with db.session() as con:
            con.execute("UPDATE job SET status='running', pid=?, started=?, log=? WHERE id=?",
                        (p.pid, now(), C.rel(log), jid))
        code = p.wait()
    with _lock:
        _procs.pop(jid, None)
        was_cancelled = jid in _cancel
        _cancel.discard(jid)
    status = "cancelled" if was_cancelled else ("succeeded" if code == 0 else "failed")
    _finish(job, code, status, time.time() - t0)


def _finish(job, code, status, seconds):
    jid = job["id"]
    params = db.jload(job["params"], {})
    summary = None
    if job["type"] == "train" and status in ("succeeded", "failed", "cancelled") and seconds is not None:
        summary = _write_train_summary(job, params, code, seconds)
    elif job["type"] == "export_bundle":
        bfile = params.get("bundle_file")
        bpath = C.BUNDLES / bfile if bfile else None
        log = JOB_LOGS / f"job_{jid}.log"
        if status == "succeeded" and bpath and bpath.is_file():
            summary = {
                "bundle": bfile,
                "size_bytes": bpath.stat().st_size,
                "download_url": f"/api/bundles/{bfile}/download",
                "wall_seconds": round(seconds or 0, 1),
            }
        else:
            err_hint = _last_error_line(log) if code != 0 else None
            summary = {"error_hint": err_hint} if err_hint else None
    with db.session() as con:
        con.execute("UPDATE job SET status=?, exit_code=?, ended=?, result=? WHERE id=?",
                    (status, code, now(), db.jdump(summary) if summary else None, jid))
    if job["type"] == "train":
        indexer.reindex()


def _last_error_line(log: Path) -> str | None:
    if not log.is_file():
        return None
    tail = log.read_bytes()[-16_000:].decode("utf-8", errors="replace").splitlines()
    lines = [ln.strip() for ln in tail if ln.strip() and not ln.strip().startswith("[studio]")]
    for ln in reversed(lines):
        if any(k in ln for k in ("Error:", "Exception:", "RuntimeError", "ValueError", "CUDA out of memory", "FileNotFoundError")):
            return ln[:240]
    return lines[-1][:240] if lines else None


def job_metrics(jid: int) -> dict | None:
    with db.session() as con:
        j = db.one(con, "SELECT * FROM job WHERE id=?", (jid,))
    if not j:
        return None
    params = db.jload(j["params"], {})
    hp = params.get("hyperparams") or {}
    eff_b = (int(params.get("batch_size") or 1)) * (int(hp.get("grad_accum") or 1))
    log = JOB_LOGS / f"job_{jid}.log"
    return indexer.metrics_series(
        run_id=params.get("run"),
        log_path=log,
        dataset_id=params.get("dataset"),
        eff_batch=eff_b,
        max_steps=params.get("steps"),
    )


def _write_train_summary(job, params, code, seconds):
    run = params["run"]
    log = JOB_LOGS / f"job_{job['id']}.log"
    hp = params.get("hyperparams") or {}
    eff_b = (int(params.get("batch_size") or 1)) * (int(hp.get("grad_accum") or 1))
    ms = indexer.metrics_series(run_id=run, log_path=log, dataset_id=params.get("dataset"), eff_batch=eff_b, max_steps=params.get("steps"))
    pts = [(r["step"], r["loss"]) for r in ms["points"] if r.get("loss") is not None]
    mems = [r["mem_gb"] for r in ms["points"] if r.get("mem_gb") is not None]
    paths = indexer.checkpoint_paths(C.OUTPUTS / run)
    ckpts = list(paths)
    finished = code == 0 and (bool(ckpts) and int(ckpts[-1]) >= params["steps"] or (pts and pts[-1][0] >= params["steps"]))
    err_hint = _last_error_line(log) if code != 0 else None
    summary = {
        "generated_by": "backend/app/jobs.py (Training Studio)", "run": run, "model": params["model"], "init": params["init"],
        "dataset": f"datasets/lerobot/{params['dataset']}", "steps": params["steps"], "batch_size": params["batch_size"],
        "mode": params.get("mode") or "studio", "exit_code": code, "finished": finished, "wall_hours": round(seconds / 3600, 3),
        "steps_per_s": round(pts[-1][0] / seconds, 2) if pts and seconds > 0 else None,
        "peak_mem_gb_logged": max(mems) if mems else None,
        "last_logged_step": f"{int(pts[-1][0])}" if pts else None,
        "final_loss_mean_last5_logs": round(sum(v for _, v in pts[-5:]) / len(pts[-5:]), 4) if pts else None,
        "loss_first_log": pts[0][1] if pts else None, "checkpoints": ckpts,
        "command": " ".join(map(str, db.jload(job["command"]))), "log": C.rel(log),
    }
    if err_hint:
        summary["error_hint"] = err_hint
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    (C.RESULTS / f"train_{run}.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    out = {"summary": f"results/train_{run}.json", "finished": finished, "checkpoints": ckpts,
           "final_loss": summary["final_loss_mean_last5_logs"]}
    if err_hint:
        out["error_hint"] = err_hint
    return out


def _loop():
    while True:
        _wake.wait(timeout=2)
        _wake.clear()
        while True:
            with db.session() as con:
                job = db.one(con, "SELECT * FROM job WHERE status='queued' ORDER BY id LIMIT 1")
            if not job:
                break
            try:
                _run(job)
            except Exception as e:  # keep the worker alive whatever a single job does
                with db.session() as con:
                    con.execute("UPDATE job SET status='failed', ended=?, result=? WHERE id=?",
                                (now(), db.jdump({"error": str(e)}), job["id"]))


def start():
    global _started
    if _started:
        return
    _started = True
    with db.session() as con:  # jobs that were running when the server stopped are not tracked any more
        con.execute("UPDATE job SET status='interrupted', ended=? WHERE status='running'", (now(),))
    threading.Thread(target=_loop, daemon=True, name="job-worker").start()
