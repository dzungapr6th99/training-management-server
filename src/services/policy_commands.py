"""Command builders for Studio policy presets, native checkpoints and bundle export."""

import json
import os
import re
import shlex
import subprocess
import sys
import uuid
from pathlib import Path

import yaml

from src.services import train_configs
from src.services.groot_weights import has_groot_checkpoint
from src.services.studio_db import jload, one
from src.services.studio_indexer import _native_groot_dims, checkpoint_paths, read_json
from src.services.training_inputs import (
    DEFAULT_INPUT,
    STATE,
    describe_features,
    model_input_metadata,
    prepared_dataset_id,
    robot_sensor_ids,
)

IS_WINDOWS = sys.platform == "win32"
DATASET = "dual_orca_shop_v2_head"
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{2,59}$")
GPU_ID_RE = re.compile(r"^\d+(,\d+)*$")


def env_path(key, default):
    return Path(os.environ.get(key) or default)


def catalog_path(root: Path, relative: str | Path) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Catalog path outside configured root")
    return path


def dataset_directory(root: Path, dataset_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", dataset_id):
        raise ValueError("Invalid dataset ID")
    directory = root / dataset_id
    if directory.resolve().parent != root.resolve():
        raise ValueError("Dataset directory outside configured root")
    return directory


def linux_path(path):
    if os.name != "nt":
        return str(path)
    resolved = Path(path).resolve()
    return f"/mnt/{resolved.drive[0].lower()}/" + "/".join(resolved.parts[1:])


def _wsl_prefix(repo: Path, unit_name: str) -> list[str]:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,245}", unit_name):
        raise ValueError("Invalid systemd unit name")
    if os.name != "nt":
        return []
    distro = os.environ.get("STUDIO_GROOT_WSL_DISTRO", "Ubuntu-24.04")
    return [
        "wsl.exe",
        "-d",
        distro,
        "--exec",
        "systemd-run",
        "--quiet",
        "--wait",
        "--pipe",
        "--collect",
        "--service-type=exec",
        "--property=TimeoutStopSec=180",
        f"--working-directory={linux_path(repo)}",
        f"--unit={unit_name}",
    ]


def cancel_wsl(run: str) -> None:
    """Dừng an toàn systemd unit của Isaac-GR00T trong WSL để trainer kịp lưu checkpoint hiện tại."""
    distro = os.environ.get("STUDIO_GROOT_WSL_DISTRO", "Ubuntu-24.04")
    subprocess.run(
        ["wsl.exe", "-d", distro, "--exec", "systemctl", "stop", f"studio-groot-{run}.service"],
        timeout=190,
        check=False,
    )
    subprocess.run(
        ["wsl.exe", "-d", distro, "--exec", "systemctl", "stop", f"studio-groot-prep-{run}.service"],
        timeout=45,
        check=False,
    )


def gpu_free_gib_for(gpu_id: str | None = None) -> float | None:
    """Dung lượng VRAM trống (GiB) trên GPU chỉ định (lấy min nếu chọn nhiều GPU), hoặc max trên máy nếu để trống."""
    gpus = gpus_info()
    if not gpus:
        return None
    if gpu_id:
        wanted = {int(x) for x in str(gpu_id).split(",") if x.strip().isdigit()}
        matched = [g["free_gib"] for g in gpus if g["index"] in wanted]
        if matched:
            return min(matched)
    return max(g["free_gib"] for g in gpus)


def gpus_info() -> list[dict]:
    """Return all local NVIDIA GPUs with index, name, memory (GiB), utilization (%), temp (°C), and power (W)."""
    try:
        r = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,uuid",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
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
            out.append(
                {
                    "index": idx,
                    "name": name,
                    "used_gib": round(used, 2),
                    "total_gib": round(total, 1),
                    "free_gib": round(total - used, 2),
                    "util_pct": round(util, 0),
                    "temp_c": round(temp, 0),
                    "power_w": round(pwr, 1),
                    "uuid": parts[7] if len(parts) > 7 else None,
                }
            )
        return out
    except Exception:
        return []


def gpu_info(gpu_id: int | str | None = None, gpus: list[dict] | None = None):
    """Return telemetry for a chosen GPU, or the GPU with the most free VRAM when omitted."""
    gpus = gpus_info() if gpus is None else gpus
    if not gpus:
        return None
    if gpu_id is not None and str(gpu_id).strip() not in ("", "auto"):
        first = int(str(gpu_id).split(",")[0].strip())
        for g in gpus:
            if g["index"] == first:
                return g
    return max(gpus, key=lambda g: g["free_gib"])


def resolve_gpu_id(gpu_id: str | None, gpus: list[dict] | None = None) -> str | None:
    """Resolve 'auto'/None to the GPU index with the highest free VRAM, or validate explicit '0' / '1,2'."""
    raw = (gpu_id or "").strip()
    gpus = gpus_info() if gpus is None else gpus
    if not raw or raw == "auto":
        if not gpus:
            return os.environ.get("STUDIO_DEFAULT_GPU", "").strip() or None
        best = max(gpus, key=lambda g: g["free_gib"])
        return str(best["index"])
    if not GPU_ID_RE.fullmatch(raw):
        raise ValueError(
            "gpu_id phải là 'auto', số thứ tự GPU (vd: '0', '1') hoặc danh sách cách nhau dấu phẩy (vd: '1,2')"
        )
    if gpus:
        avail = {g["index"] for g in gpus}
        chosen = [int(x) for x in raw.split(",")]
        missing = [x for x in chosen if x not in avail]
        if missing:
            raise ValueError(f"GPU {missing} không tồn tại trên máy này (hiện có GPU: {sorted(avail)})")
    return raw


def resume_info(paths, job) -> dict:
    """Check whether a stopped train job has checkpoints on disk that can be resumed."""
    if not job or job.get("type") != "train" or job.get("status") in ("running", "queued"):
        return {"can_resume": False, "last_checkpoint": None}
    params = jload(job["params"], {}) if isinstance(job.get("params"), str) else (job.get("params") or {})
    run = params.get("run")
    if not NAME_RE.fullmatch(run or "") or paths.data_root is None:
        return {"can_resume": False, "last_checkpoint": None}
    out = catalog_path(paths.outputs, run)
    paths = checkpoint_paths(out)
    if not paths:
        return {"can_resume": False, "last_checkpoint": None}
    last_step = list(paths)[-1]
    model = params.get("model")
    if model == "groot":
        ok = (paths[last_step] / "trainer_state.json").is_file()
        return {"can_resume": ok, "last_checkpoint": last_step if ok else None}
    last_cfg = out / "checkpoints" / "last" / "pretrained_model" / "train_config.json"
    return {"can_resume": last_cfg.is_file(), "last_checkpoint": last_step if last_cfg.is_file() else None}


class PolicyCommands:
    def __init__(self, studio):
        self.studio = studio
        self.paths = studio.paths

    @property
    def root(self):
        return self.paths.require_root()

    @property
    def hf_home(self):
        return env_path("HF_HOME", self.paths.models / "hf_home")

    @property
    def bundles(self):
        return self.root / "bundles"

    def _hf_snapshot(self, repo: str) -> Path | None:
        """Local snapshot dir of a cached HF Hub repo (avoids Windows backslash bug in lerobot)."""
        snaps_dir = self.hf_home / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots"
        if not snaps_dir.is_dir():
            return None
        snaps = sorted(p for p in snaps_dir.iterdir() if p.is_dir())
        return snaps[-1] if snaps else None

    def groot_datasets_root(self) -> Path:
        return env_path("STUDIO_GROOT_DATASETS", self.paths.datasets.parent / "groot")

    def prepared_datasets(self) -> list[str]:
        """Return dataset IDs that already have a prepared native GR00T folder with meta/modality.json."""
        root = self.groot_datasets_root()
        if not root.is_dir():
            return []
        return sorted(p.name for p in root.iterdir() if p.is_dir() and (p / "meta/modality.json").is_file())

    def groot_base(self) -> Path:
        base = env_path("STUDIO_GROOT_BASE", self.paths.models / "GR00T-N1.7-3B")
        if os.environ.get("STUDIO_GROOT_BASE") or (base / "config.json").is_file():
            return base
        snapshot = self._hf_snapshot("nvidia/GR00T-N1.7-3B")
        return snapshot if snapshot and (snapshot / "config.json").is_file() else base

    def groot_weights_status(self) -> dict[str, bool]:
        cache = self.hf_home / "hub/models--nvidia--Cosmos-Reason2-2B"
        try:
            revision = (cache / "refs/main").read_text(encoding="ascii").strip()
        except (OSError, UnicodeError):
            revision = ""
        cosmos = len(revision) == 40 and all(c in "0123456789abcdef" for c in revision)
        return {
            "groot": has_groot_checkpoint(self.groot_base()),
            "cosmos": cosmos and has_groot_checkpoint(cache / "snapshots" / revision, cosmos=True),
        }

    def prepared_path(self, dataset_id: str, inputs: list[str] | None) -> Path:
        root = self.groot_datasets_root()
        prepared = dataset_directory(root, prepared_dataset_id(dataset_id, inputs))
        if inputs == [DEFAULT_INPUT]:
            modality = read_json(prepared / "meta/modality.json")
            if modality and (
                [view.get("original_key") for view in modality.get("video", {}).values()] != inputs
                or list(modality.get("state", {})) != ["joints"]
            ):
                # A cache prepared before input selection may already contain extra views.
                return dataset_directory(root, prepared.name + "__camera1")
        return prepared

    def command(
        self,
        dataset,
        output,
        steps,
        batch,
        extra_args=None,
        source_dir: Path | None = None,
        cuda_devices: str | None = None,
        preview=False,
        base_override: Path | None = None,
        inputs: list[str] | None = None,
    ):
        repo = env_path("STUDIO_GROOT_REPO", self.root.parent / "Isaac-GR00T")
        launcher = repo / "gr00t/experiment/launch_finetune.py"
        base = base_override or self.groot_base()
        prepared = self.prepared_path(dataset, inputs)
        if not preview and source_dir is not None and not (prepared / "meta/modality.json").is_file():
            from src.services.dataset_clone import derive_clone_groot

            # Clone (meta riêng, video link tới bộ gốc): dùng bản GR00T của bộ gốc, không mã hóa lại video.
            derive_clone_groot(Path(source_dir), prepared, self.groot_datasets_root())
        needs_prep = not (prepared / "meta/modality.json").is_file()

        if not preview:
            for required in (launcher, base / "config.json"):
                if not required.is_file():
                    raise ValueError(f"Thiếu tệp cho NVIDIA GR00T: {required}")
            if needs_prep and (source_dir is None or not (source_dir / "meta/info.json").is_file()):
                raise ValueError(f"Không tìm thấy dữ liệu nguồn cho '{dataset}' để chuẩn bị định dạng NVIDIA GR00T.")

        python = os.environ.get("STUDIO_GROOT_PYTHON") or linux_path(repo / ".venv/bin/python")
        prefix = _wsl_prefix(repo, f"studio-groot-{output.name}")
        modality_cfg = prepared / "groot_modality_config.py"
        if not modality_cfg.is_file():
            modality_cfg = (
                self.studio.scripts_dir / "groot_u8_config.py"
                if dataset == DATASET and (inputs is None or not needs_prep)
                else prepared / "groot_modality_config.py"
            )
        if extra_args is not None:
            tail = list(extra_args)
        else:
            tail = [
                "--num-gpus=1",
                "--no-tune-diffusion-model",
                f"--global-batch-size={batch}",
                "--shard-size=64",
                "--dataloader-num-workers=1",
                f"--max-steps={steps}",
                f"--save-steps={min(steps, 10000)}",
            ]

        groot_offline = os.environ.get("STUDIO_GROOT_HF_OFFLINE", "0")
        wrapper = self.studio.scripts_dir / "groot_launch_wrapper.py"
        cuda_env = [f"CUDA_VISIBLE_DEVICES={cuda_devices}"] if cuda_devices else []
        train_argv = [
            "env",
            *cuda_env,
            f"HF_HOME={linux_path(self.hf_home)}",
            f"HF_HUB_OFFLINE={groot_offline}",
            "GROOT_HF_LOCAL_FIRST=1",
            "NO_ALBUMENTATIONS_UPDATE=1",
            "PYTHONUNBUFFERED=1",
            python,
            linux_path(wrapper),
            linux_path(launcher),
            "--base-model-path",
            linux_path(base),
            "--dataset-path",
            linux_path(prepared),
            "--embodiment-tag",
            "NEW_EMBODIMENT",
            "--modality-config-path",
            linux_path(modality_cfg),
            *tail,
            "--output-dir",
            linux_path(output),
        ]
        if not needs_prep or source_dir is None:
            return [*prefix, *train_argv]

        # Auto-prepare native NVIDIA GR00T dataset on first run before launching finetune
        conv_py = os.environ.get("STUDIO_GROOT_CONVERT_PYTHON", "/root/.venvs/studio-groot-convert/bin/python")
        prep_script = self.studio.scripts_dir / (
            "prepare_groot_u8.py" if dataset == DATASET and inputs is None else "prepare_groot_native.py"
        )
        prep_argv = [
            "env",
            "PYTHONUNBUFFERED=1",
            conv_py,
            linux_path(prep_script),
            linux_path(repo),
            linux_path(source_dir),
            linux_path(prepared),
            *(["--inputs", ",".join(inputs)] if inputs else []),
        ]
        # Pass paths and trainer options as argv, including across the WSL boundary.
        script = ('set -e; manifest=$1; count=$2; shift 2; '
                  'if [[ ! -f "$manifest" ]]; then "${@:1:count}"; fi; '
                  'shift "$count"; exec "$@"')
        return [*prefix, "bash", "-c", script, "prepare-and-train",
                linux_path(prepared / "meta/modality.json"), str(len(prep_argv)), *prep_argv, *train_argv]

    def prepare_command(self, dataset_id: str, source_dir: Path) -> list[str]:
        """Build standalone command to convert a dataset into NVIDIA Isaac-GR00T native format."""
        repo = env_path("STUDIO_GROOT_REPO", self.root.parent / "Isaac-GR00T")
        if not (repo / "scripts/lerobot_conversion/convert_v3_to_v2.py").is_file():
            raise ValueError(f"Không tìm thấy scripts/lerobot_conversion trong STUDIO_GROOT_REPO ({repo})")
        dest = dataset_directory(self.groot_datasets_root(), dataset_id)
        info = read_json(source_dir / "meta/info.json") or {}
        extra_observations = any(key.startswith("observation.") and key not in {DEFAULT_INPUT, STATE}
                                 for key in info.get("features", {}))
        inputs = [DEFAULT_INPUT] if DEFAULT_INPUT in info.get("features", {}) and extra_observations else None
        if (dest / "meta/modality.json").is_file():
            raise ValueError(f"Dataset '{dataset_id}' đã có sẵn bản chuẩn hóa NVIDIA GR00T tại {dest}")
        conv_py = os.environ.get("STUDIO_GROOT_CONVERT_PYTHON", "/root/.venvs/studio-groot-convert/bin/python")
        script = self.studio.scripts_dir / (
            "prepare_groot_u8.py" if dataset_id == DATASET and not inputs else "prepare_groot_native.py"
        )
        prefix = _wsl_prefix(repo, f"studio-groot-prep-{dataset_id}")
        return [
            *prefix,
            "env",
            "PYTHONUNBUFFERED=1",
            conv_py,
            linux_path(script),
            linux_path(repo),
            linux_path(source_dir),
            linux_path(dest),
            *(["--inputs", ",".join(inputs)] if inputs else []),
        ]

    def _resolve_mode_and_params(self, cfg, mode_id, modules, steps, batch_size, extra_params):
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
        if not 1 <= eff_steps <= self.studio.max_steps or not 1 <= eff_batch <= self.studio.max_batch:
            raise ValueError(f"steps phải 1–{self.studio.max_steps} và batch_size 1–{self.studio.max_batch}")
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
    def has_config(self, model_type):
        return train_configs.get_config(self.paths, model_type) is not None

    def training_inputs(self, dataset: dict, inputs: list[str] | None, runner: str, target: str) -> dict:
        dataset_path = catalog_path(self.root, dataset["path"])
        source_file = dataset_path / "meta/sources.json"
        sensor_specs = jload(dataset.get("sensors"), {})
        catalog_features = jload(dataset.get("features"), [])
        if not catalog_features and source_file.is_file():
            raw = read_json(dataset_path / "meta/info.json") or {}
            catalog_features, sensor_specs = describe_features(raw.get("features", {}), json.loads(source_file.read_text(encoding="utf-8")))
        features = {item["key"]: item for item in catalog_features}
        cameras = jload(dataset.get("cameras"), [])
        if not features:
            features = {
                f"observation.images.{camera}": {
                    "key": f"observation.images.{camera}", "kind": "video", "root_sensors": [camera]
                }
                for camera in cameras
            }
        available = [key for key in features if key != STATE]
        if inputs is None:
            if not source_file.is_file() and all(features[key]["kind"] == "video" for key in available):
                return {}
            inputs = [DEFAULT_INPUT] if DEFAULT_INPUT in features else [
                key for key in available if features[key]["kind"] == "video"
            ]
        if not inputs or len(set(inputs)) != len(inputs):
            raise ValueError("Chọn ít nhất một camera và không lặp đầu vào")
        if unknown := set(inputs) - set(available):
            raise ValueError("Dataset không có đầu vào: " + ", ".join(sorted(unknown)))
        if not any(features[key]["kind"] == "video" for key in inputs):
            raise ValueError("Chọn ít nhất một camera cho training")
        if target != "local" or runner not in {"groot_native", "lerobot"}:
            raise ValueError("Chọn đầu vào tùy chỉnh chỉ hỗ trợ GR00T native và LeRobot chạy local")

        required = {}

        def add(key):
            if key in required or key not in features:
                return
            required[key] = features[key]
            for parent in features[key].get("derived_from", []):
                add(parent)

        for key in [STATE, *inputs]:
            add(key)
        roots = {"joint_encoders"} if STATE not in features else set()
        generators = set()
        for feature in required.values():
            roots.update(feature["root_sensors"])
            generators.update(feature.get("generators", []))
        return {
            "inputs": inputs,
            "root_sensors": sorted(roots),
            "generators": sorted(generators),
            "unknown_inputs": [key for key, feat in required.items() if feat.get("unknown_source")],
            "extra_dim": sum(features[key]["shape"][0] for key in inputs if features[key]["kind"] == "vector"),
            "sources": {
                "schema": "feature-sources/1",
                "sensors": {key: sensor_specs.get(key, {"kind": "camera"}) for key in sorted(roots)},
                "features": required,
            },
        }

    def build_train(
        self,
        dataset_id,
        model_type,
        steps,
        batch_size,
        run_name,
        mode_id=None,
        modules=None,
        extra_params=None,
        gpu_id=None,
        init_model_id=None,
        target="local",
        preview=False,
        inputs=None,
    ):
        """Return (cmd, params) or raise ValueError with a user-facing message.
        When preview=True, returns (cmd, params, warnings) without failing on missing local weights/env."""
        cfg = train_configs.get_config(self.paths, model_type)
        if not cfg:
            avail = ", ".join(c["id"] for c in train_configs.list_configs(self.paths))
            raise ValueError(f"model_type '{model_type}' không tồn tại (hỗ trợ: {avail})")

        warnings: list[str] = []
        runner = cfg["runner"]
        remote = target in ("colab", "runner")
        soft_local_env = preview or remote
        detected_gpus = None if remote else self.studio._query_gpus()
        resolved_gpu = None if remote or (gpu_id or "").strip() in ("", "auto") else resolve_gpu_id(gpu_id, gpus=detected_gpus)
        n_gpus = len(resolved_gpu.split(",")) if resolved_gpu else 1

        with self.paths.session() as con:
            ds = one(con, "SELECT * FROM dataset WHERE id=?", (dataset_id,))
        if not ds:
            raise ValueError(f"dataset '{dataset_id}' không tồn tại")
        dataset_path = catalog_path(self.root, ds["path"])
        selection = self.training_inputs(ds, inputs, runner, target)
        if selection:
            warnings.append("Đầu vào: " + ", ".join(selection["inputs"]))
            warnings.append("Sensor cần có: " + ", ".join(selection["root_sensors"]))
            if selection["generators"]:
                warnings.append("Cần chạy: " + ", ".join(selection["generators"]))
            if selection["unknown_inputs"]:
                warnings.append("Chưa rõ nguồn: " + ", ".join(selection["unknown_inputs"]))
            warnings.append(f"State: {ds.get('state_dim') or 0} khớp + {selection['extra_dim']} giá trị bổ sung")
        if (run_name or not preview) and not NAME_RE.fullmatch(run_name or ""):
            raise ValueError("tên run phải gồm chữ/số/_/- (3–60 ký tự)")
        if not preview:
            if not (dataset_path / "data").exists():
                raise ValueError(
                    f"dataset '{dataset_id}' trên máy này chỉ có metadata (không có data/video) nên không train được"
                )
            if ds["status"] == "superseded":
                raise ValueError("dataset là bản cũ đã được thay thế")
            if (self.paths.outputs / run_name).exists():
                raise ValueError(f"outputs/{run_name} đã tồn tại; chọn tên khác (app không ghi đè kết quả cũ)")

        mode, active_modules, values, cfg_args = self._resolve_mode_and_params(
            cfg, mode_id, modules, steps, batch_size, extra_params
        )
        if selection.get("extra_dim") and runner == "groot_native" and not active_modules.get("projector"):
            raise ValueError("Bật module Projector để GR00T học đầu vào vector")
        if selection.get("extra_dim") and runner == "lerobot" and cfg["id"] != "act":
            raise ValueError("Đầu vào vector hỗ trợ GR00T native và ACT")
        if selection.get("extra_dim") and runner == "lerobot" and init_model_id:
            raise ValueError("ACT có vector bổ sung cần khởi tạo run từ đầu")
        eff_steps = int(values.get("steps") or steps or 100)
        eff_batch = int(values.get("batch_size") or batch_size or 8)
        if str(values.get("holdout_every") or "0") == "1":
            raise ValueError("Giữ riêng 1/1 episode nghĩa là không còn gì để train; dùng 0 hoặc từ 2 trở lên")
        preset = active_modules == (mode.get("modules") or {})  # the preset's own number also covers its batch size
        vram_est = train_configs.estimate_vram(cfg, mode["id"], None if preset else active_modules)
        gi = None if remote else gpu_info(resolved_gpu, gpus=detected_gpus)
        if gi and vram_est > gi["total_gib"]:
            warnings.append(
                f"Ước lượng ~{vram_est:g} GiB VRAM vượt quá GPU #{gi['index']} {gi['name']} ({gi['total_gib']:g} GiB): có thể OOM hoặc tràn shared memory rất chậm."
            )

        out = catalog_path(self.paths.outputs, run_name or f"preview_{cfg['id']}")
        base_meta = cfg.get("base_model") or {}
        init = base_meta.get("label") or cfg["name"]

        if init_model_id and runner not in {"lerobot", "groot_native"}:
            raise ValueError(f"Model '{cfg['id']}' chưa hỗ trợ bắt đầu từ checkpoint")

        if runner == "groot_native":
            src_dir = dataset_path
            base_override = None
            if init_model_id:
                if remote:
                    raise ValueError("Checkpoint GR00T tùy chỉnh chỉ hỗ trợ chạy local")
                parent = self.studio._parent_checkpoint(init_model_id, "groot", ds)
                if parent.get("robot_id") and ds.get("robot_id") and parent["robot_id"] != ds["robot_id"]:
                    raise ValueError("Checkpoint GR00T không khớp robot của dataset")
                init = parent["path"]
                base_override = catalog_path(self.root, init)
                parent_inputs = model_input_metadata(self.root, parent).get("inputs")
                if (parent_inputs or [DEFAULT_INPUT]) != (selection.get("inputs") or [DEFAULT_INPUT]):
                    raise ValueError("Đầu vào phải theo đúng thứ tự đã dùng để train checkpoint GR00T")
                if not has_groot_checkpoint(base_override):
                    raise ValueError("Checkpoint GR00T thiếu tệp cấu hình hoặc trọng số")
            elif not remote and not (self.groot_base() / "config.json").is_file():
                warnings.append("Thiếu trọng số mặc định NVIDIA GR00T N1.7-3B.")
            prepared_id = self.prepared_path(dataset_id, selection.get("inputs")).name
            if not remote and prepared_id not in self.prepared_datasets():
                warnings.append(
                    f"Lần đầu chạy GR00T trên '{dataset_id}': job sẽ tự động tạo thư mục chuẩn NVIDIA Isaac-GR00T "
                    f"(groot/{prepared_id}/meta/modality.json) ở bước [1/2] rồi vào thẳng train [2/2]."
                )
            groot_args = list(cfg_args)
            if n_gpus > 1:
                groot_args = [f"--num-gpus={n_gpus}" if a.startswith("--num-gpus=") else a for a in groot_args]
                if not any(a.startswith("--num-gpus=") for a in groot_args):
                    groot_args.insert(0, f"--num-gpus={n_gpus}")
            cmd = self.command(
                dataset_id,
                out,
                eff_steps,
                eff_batch,
                extra_args=groot_args,
                source_dir=src_dir,
                cuda_devices=resolved_gpu,
                preview=soft_local_env,
                base_override=base_override,
                inputs=selection.get("inputs"),
            )
        elif runner == "openpi_native":
            repo_env = base_meta.get("repo_env") or "STUDIO_OPENPI_REPO"
            py_env = base_meta.get("python_env") or "STUDIO_OPENPI_PYTHON"
            repo_val = os.environ.get(repo_env, "").strip()
            py_val = os.environ.get(py_env, "").strip()
            backend = str(values.get("openpi_backend") or base_meta.get("default_backend") or "pytorch")
            entrypoint = "scripts/train_pytorch.py" if backend == "pytorch" else "scripts/train.py"
            openpi_cfg = str(
                values.get("openpi_config")
                or mode.get("openpi_config")
                or base_meta.get("default_config")
                or f"{cfg['id']}_lora"
            )
            if not repo_val:
                msg = (
                    f"Bản gốc '{cfg['name']}' (Physical-Intelligence/openpi) cần khai báo {repo_env} "
                    f"(và tùy chọn {py_env}) trong file .env trước khi chạy."
                )
                if soft_local_env:
                    warnings.append(msg)
                    launcher = ["uv", "run", f"<{repo_env}>/{entrypoint}"]
                else:
                    raise ValueError(msg)
            else:
                script_path = Path(repo_val) / entrypoint
                if not soft_local_env and not script_path.is_file():
                    raise ValueError(f"Không tìm thấy '{script_path}' (kiểm tra {repo_env} trong .env).")
                launcher = [py_val, str(script_path)] if py_val else ["uv", "run", "--directory", repo_val, entrypoint]
            env_prefix = ["env", "XLA_PYTHON_CLIENT_MEM_FRACTION=0.9"] if backend == "jax" and not IS_WINDOWS else []
            if not preview and (self.paths.outputs / openpi_cfg / run_name).exists():
                raise ValueError(f"Checkpoint OpenPI '{openpi_cfg}/{run_name}' đã tồn tại; chọn tên run khác")
            cmd = [
                *env_prefix,
                *launcher,
                openpi_cfg,
                f"--exp-name={run_name}",
                f"--checkpoint-base-dir={self.paths.outputs}",
                f"--data.repo-id={dataset_path}",
                *cfg_args,
            ]
        elif runner == "lerobot":
            policy_type = base_meta.get("policy_type") or cfg["id"]
            python_exe = str(self.paths.train_python or "python")
            module_args = ["-m", "lerobot.scripts.lerobot_train"]
            if policy_type == "turbovla":
                if not soft_local_env:
                    py_tv, module_args = self.studio.turbovla_command()
                    python_exe = str(py_tv)
                else:
                    if self.studio.launch.turbovla_python and self.studio.launch.turbovla_python.is_file():
                        python_exe = str(self.studio.launch.turbovla_python)
                    module_args = ["-u", str(self.studio.scripts_dir / "turbovla_policy.py"), "train"]
            elif not self.studio.can_train():
                from src.services.studio_jobs import NO_TRAIN_ENV

                if soft_local_env:
                    warnings.append(NO_TRAIN_ENV)
                else:
                    raise ValueError(NO_TRAIN_ENV)

            if init_model_id:
                parent = self.studio._parent_checkpoint(init_model_id, policy_type, ds)
                head = [f"--policy.path={catalog_path(self.root, parent['path'])}"]
                if policy_type in ("act", "turbovla"):
                    head.append(f"--policy.device={self.studio.launch.policy_device}")
                init = parent["path"]
            elif policy_type == "turbovla":
                head = [
                    f"--policy.device={self.studio.launch.policy_device}",
                    f"--policy.weights_dir={self.studio.turbovla_weights()}",
                ]
            elif base_meta.get("use_smolvla_base_map"):
                base = self.studio.resolve_smolvla_base(ds["state_dim"], ds.get("action_dim"))
                if not base or not base.exists():
                    msg = f"không có base SmolVLA cho state {ds['state_dim']}-D"
                    if soft_local_env:
                        warnings.append(msg)
                        head = [f"--policy.type={policy_type}", f"--policy.device={self.studio.launch.policy_device}"]
                        init = "models/smolvla_base_dataset_features"
                    else:
                        raise ValueError(msg)
                else:
                    if base == self.paths.models / "smolvla_base":
                        base = self.studio.dataset_features_base(base)
                    head = [f"--policy.path={base}"]
                    init = (
                        str(base.relative_to(self.root)).replace("\\", "/")
                        if base.is_relative_to(self.root)
                        else str(base)
                    )
            elif base_meta.get("hub_repo"):
                repo = base_meta["hub_repo"]
                flag = base_meta.get("hub_flag") or "--policy.pretrained_path"
                snap = self._hf_snapshot(repo)
                if not snap:
                    msg = f"Chưa thấy cache local của '{repo}' trong HF_HOME ({self.hf_home}). Tải về trước khi chạy offline."
                    if soft_local_env:
                        warnings.append(msg)
                        head = [
                            f"--policy.type={policy_type}",
                            f"{flag}={repo}",
                            f"--policy.device={self.studio.launch.policy_device}",
                        ]
                        init = repo
                    else:
                        raise ValueError(msg)
                else:
                    head = [
                        f"--policy.type={policy_type}",
                        f"{flag}={snap}",
                        f"--policy.device={self.studio.launch.policy_device}",
                    ]
                    init = f"{repo} (local snapshot)"
            else:
                head = [f"--policy.type={policy_type}", f"--policy.device={self.studio.launch.policy_device}"]

            if policy_type == "turbovla" and init_model_id:
                head.append(f"--policy.weights_dir={self.studio.turbovla_weights()}")

            emitted_keys = {a.split("=", 1)[0] for a in cfg_args}
            common = [
                f"--dataset.repo_id=local/{dataset_id}",
                f"--dataset.root={dataset_path}",
                "--dataset.video_backend=pyav",
                "--policy.push_to_hub=false",
                f"--log_freq={max(1, min(200, eff_steps // 10))}",
                "--wandb.enable=false",
                f"--output_dir={out}",
                f"--job_name={run_name}",
            ]
            if "--num_workers" not in emitted_keys:
                common.append(f"--num_workers={self.studio.launch.num_workers}")
            if "--batch_size" not in emitted_keys:
                common.append(f"--batch_size={eff_batch}")
            if "--steps" not in emitted_keys:
                common.append(f"--steps={eff_steps}")
            if "--save_freq" not in emitted_keys:
                common.append(f"--save_freq={max(1, min(eff_steps, 10000))}")
            cmd = [python_exe, *module_args, *head, *cfg_args, *common]
        elif cfg["id"] == "xiaomi_robotics_0" and base_meta.get("entrypoint") == "tools/train.py":
            repo = env_path("STUDIO_XIAOMI_REPO", Path("/opt/xiaomi/xr0"))
            python = env_path("STUDIO_XIAOMI_PYTHON", repo.parent / ".venv/bin/python")
            weights = env_path("STUDIO_XIAOMI_BASE", self.paths.models / "xiaomi/pytorch_model.pt")
            annotations = dataset_path / "data/json"
            franka = ds.get("robot_id") == "franka_fr3"
            # Yellowarm + ORCA (U8): 46 joints, beyond XR-0's 32 native slots, so it trains a widened model.
            state_names = jload(ds.get("feature_names"), {}).get("state") or []
            u8 = (len(state_names) == 46 and state_names[0] == "left_yellowarm_joint1"
                  and state_names[-1] == "head_camera_tilt_joint")
            prepares = franka or u8
            frozen_vlm = mode["id"] == "frozen_vlm"
            if frozen_vlm and not u8:
                raise ValueError("Chế độ VLM đóng băng của XR-0 chỉ dành cho dataset Yellowarm + ORCA")
            xr0_views = [key.rsplit(".", 1)[-1] for key in selection.get("inputs") or ["observation.images.camera1"]]
            if u8 and (xr0_views[0] != "camera1" or not set(xr0_views) <= {"camera1", "camera1_depth"}):
                raise ValueError("XR-0 Yellowarm + ORCA nhận ảnh camera1 (bắt buộc, đứng đầu) và camera1_depth; "
                                 "không nhận vector hay camera khác")
            scripts = self.studio.scripts_dir
            optimizer_smoke = mode["id"] == "franka_optimizer_smoke"
            if optimizer_smoke and (not franka or remote or n_gpus != 1 or eff_steps != 1):
                raise ValueError("Kiểm tra optimizer XR-0 cần dataset Franka FR3, một GPU và đúng một bước.")
            for ready, message in (
                ((repo / "tools/train.py").is_file() and python.is_file(), "Missing XR-0 image runtime"),
                (prepares or (annotations.is_dir() and any(annotations.glob("*.json"))),
                 "XR-0 requires native episode annotations in data/json and three synchronized camera views"),
            ):
                if not ready:
                    if not soft_local_env:
                        raise ValueError(message)
                    warnings.append(message)
            if prepares and remote:
                raise ValueError("XR-0 Franka/U8 preparation requires the local Studio dataset")
            prepared = out.with_name(f"{out.name}_xr0_data")
            pretrained = weights.with_name(f"{weights.stem}_u8_46{weights.suffix}") if u8 else weights
            if franka:
                entry = [str(scripts / "train_xiaomi_franka.py"), "--xr0-repo", str(repo), "--prepared", str(prepared),
                         *(["--optimizer-smoke"] if optimizer_smoke else [])]
            elif u8:
                entry = [str(scripts / "train_xiaomi_u8.py"), "--xr0-repo", str(repo), "--prepared", str(prepared),
                         *(["--freeze-vlm"] if frozen_vlm else [])]
            else:
                entry = ["tools/train.py", "data=earphone",
                         f"data.params.train_datasets.train_path=[{json.dumps(str(annotations))}]"]
            cmd = ["env", "-C", str(repo), "TOKENIZERS_PARALLELISM=false", f"PYTHONPATH={repo}",
                   str(python), "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={n_gpus}",
                   *entry, "model=XR0", "trainer.project=xr0",
                   f"trainer.exp_name={run_name}", f"trainer.default_root_dir={out}",
                   f"hydra.run.dir={out / 'hydra'}",
                   f"trainer.save_interval={min(eff_steps, 10000)}",
                   f"model.params.pretrained={pretrained}", *cfg_args,
                   "model.params.model.async_train=" + str(mode["id"] == "asynchronous").lower()]
            if prepares and n_gpus == 1 and not frozen_vlm:  # a frozen VLM leaves room for the optimizer on the GPU
                cmd += [
                    "+trainer.strategy.params.offload_optimizer=true",
                    "trainer.optimizer.type=deepspeed.ops.adam.DeepSpeedCPUAdam",
                ]
            setup = []
            if prepares:
                prepare_script = "prepare_xiaomi_franka_data.py" if franka else "prepare_xiaomi_u8_data.py"
                setup.append([str(python), str(scripts / prepare_script),
                              "--studio", os.environ.get("STUDIO_XIAOMI_SOURCE_URL", "http://127.0.0.1:8000"),
                              "--dataset", dataset_id, "--server-root", str(self.root),
                              "--output", str(prepared),
                              *(["--max-episodes", "4"] if optimizer_smoke else []),
                              *(["--cameras", ",".join(xr0_views)] if u8 else [])])
            if not weights.is_file():
                setup.append([
                    "env", "CUDA_VISIBLE_DEVICES=", f"HF_HOME={self.hf_home}",
                    str(python), str(scripts / "prepare_xiaomi_weights.py"), str(weights),
                ])
            if u8 and not pretrained.is_file():
                setup.append(["env", "CUDA_VISIBLE_DEVICES=", str(python), str(scripts / "widen_xiaomi_weights.py"),
                              str(weights), str(pretrained)])
            if setup:
                cmd = ["bash", "-ec", " && ".join([*(shlex.join(step) for step in setup), f"exec {shlex.join(cmd)}"])]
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
                if soft_local_env:
                    warnings.append(msg)
                    script_path = f"<{repo_env}>/{entrypoint}"
                else:
                    raise ValueError(msg)
            else:
                script_path = str(Path(repo_val) / entrypoint)
                if not soft_local_env and not Path(script_path).is_file():
                    raise ValueError(f"Không tìm thấy entrypoint '{script_path}' (kiểm tra {repo_env} trong .env).")
            launcher = (
                [py_val, "-m", "torch.distributed.run", f"--nproc_per_node={n_gpus}", script_path]
                if base_meta.get("use_torchrun")
                else [py_val, script_path]
            )
            base_flags: list[str] = []
            model_flag = base_meta.get("model_flag", "--model_name_or_path")
            if model_flag and base_val:
                base_flags.append(f"{model_flag}={base_val}")
            data_flag = base_meta.get("data_flag", "--data_path")
            if data_flag:
                base_flags.append(f"{data_flag}={dataset_path}")
            task_flag = base_meta.get("task_flag")
            if task_flag:
                base_flags.append(f"{task_flag}={dataset_id}")
            out_flag = base_meta.get("output_flag", "--output_dir")
            cmd = [*launcher, *base_flags, *cfg_args, f"{out_flag}={out}"]

        params_out = {
            "run": run_name,
            "dataset": dataset_id,
            "model": cfg["id"],
            "runner": runner,
            "mode": mode["id"],
            "mode_name": mode["name"],
            "modules": active_modules,
            "steps": eff_steps,
            "batch_size": eff_batch,
            "hyperparams": values,
            "cli_args": cfg_args,
            "vram_est_gib": vram_est,
            "gpu_id": resolved_gpu,
            "init": init,
            "dataset_path": ds["path"],
        }
        params_out.update(selection)
        if runner == "lerobot" and selection and preview:
            cmd = self.studio._with_train_root(cmd, run_name, {**params_out, "filtered_train_root": True})
        if init_model_id:
            params_out["init_model"] = init_model_id
        if remote:
            params_out["target"] = target
        if preview:
            return cmd, params_out, warnings
        return cmd, params_out

    def build_resume(self, jid: int, batch_size: int | None = None, steps: int | None = None):
        """Build a resume job from an existing interrupted/cancelled/failed train job."""
        with self.paths.session() as con:
            orig = one(con, "SELECT * FROM job WHERE id=?", (jid,))
        if not orig:
            raise ValueError(f"job #{jid} không tồn tại")
        info = resume_info(self.paths, orig)
        if not info["can_resume"]:
            raise ValueError(f"job #{jid} không có checkpoint hợp lệ để resume")
        params = jload(orig["params"], {})
        run_name = params["run"]
        model_type = params["model"]
        dataset_id = params["dataset"]
        eff_steps = int(steps) if steps is not None else int(params.get("steps") or 10000)
        eff_batch = int(batch_size) if batch_size is not None else int(params.get("batch_size") or 1)
        if not 1 <= eff_steps <= self.studio.max_steps or not 1 <= eff_batch <= self.studio.max_batch:
            raise ValueError("Resume steps or batch size exceeds the configured limit")
        out = catalog_path(self.paths.outputs, run_name)

        if model_type == "groot":
            cfg = train_configs.get_config(self.paths, "groot")
            hp = dict(params.get("hyperparams") or {})
            hp["resume_from_checkpoint"] = True
            hp["steps"] = eff_steps
            hp["batch_size"] = eff_batch
            mode, active_modules, values, cfg_args = self._resolve_mode_and_params(
                cfg, params.get("mode"), params.get("modules"), eff_steps, eff_batch, hp
            )
            if params.get("inputs"):
                source = catalog_path(self.root, params["dataset_path"])
                checkpoint = checkpoint_paths(out)[info["last_checkpoint"]]
                cmd = self.command(dataset_id, out, eff_steps, eff_batch, extra_args=cfg_args,
                                   source_dir=source, base_override=checkpoint, inputs=params["inputs"])
            else:
                cmd = self.command(dataset_id, out, eff_steps, eff_batch, extra_args=cfg_args)
            new_params = {
                **{k: v for k, v in params.items() if k != "selected_gpu"},
                "steps": eff_steps,
                "batch_size": eff_batch,
                "hyperparams": values,
                "modules": active_modules,
                "mode": mode["id"],
                "mode_name": mode["name"],
                "resumed_from_job": jid,
                "resumed_from_checkpoint": info["last_checkpoint"],
            }
            if new_params.get("normalization") == "train_episodes" and new_params.get("target", "local") == "local":
                if new_params.get("episodes") and not int(values.get("holdout_every") or 0):
                    cmd = self.studio._inject_groot_episodes(cmd, new_params["episodes"])
                cmd = self.studio._with_train_root(cmd, run_name, new_params)
            return cmd, new_params

        # LeRobot resume
        last_cfg = out / "checkpoints" / "last" / "pretrained_model" / "train_config.json"
        if not last_cfg.is_file():
            raise ValueError(f"Không tìm thấy {last_cfg} để resume LeRobot")
        cmd = [
            str(self.paths.train_python),
            "-m",
            "lerobot.scripts.lerobot_train",
            f"--config_path={last_cfg}",
            "--resume=true",
            f"--steps={eff_steps}",
            f"--batch_size={eff_batch}",
        ]
        new_params = {
            **{k: v for k, v in params.items() if k != "selected_gpu"},
            "steps": eff_steps,
            "batch_size": eff_batch,
            "resumed_from_job": jid,
            "resumed_from_checkpoint": info["last_checkpoint"],
        }
        return cmd, new_params

    def _resolve_embodiment(self, state_dim: int | None, robot_id: str | None = None) -> tuple[Path, str]:
        """Locate a matching `embodiment.yaml` (+ sibling URDF) and action_space for `robot_id` / `state_dim`."""
        candidates: list[tuple[Path, str]] = []
        repo_res = (
            self.root.parents[1] / "robot-resource" if len(self.root.parents) >= 2 else self.root / "robot-resource"
        )
        bundled = self.studio.scripts_dir / "embodiments"
        default_space = "arm_synergy_v1" if state_dim == 18 else "joint_full"
        if robot_id == "yellowarm_orca_dual_u8_pantilt":
            checkout_assets = self.studio.scripts_dir.parents[2] / "robot-resource"
            for base in (self.paths.design, checkout_assets, repo_res, bundled):
                candidates.append((base / robot_id / "embodiment_pan_tilt.yaml", "joint_full"))
        if robot_id:
            for base in (self.paths.design, repo_res, bundled):
                candidates.append((base / robot_id / "embodiment.yaml", default_space))

        if state_dim == 44:
            for base in (self.paths.design, repo_res, bundled):
                candidates.append((base / "yellowarm_orca_dual_u8" / "embodiment.yaml", "joint_full"))
        elif state_dim in (18, 46):
            space = "arm_synergy_v1" if state_dim == 18 else "joint_full"
            candidates.append(((self.paths.design / "yellowarm_orca_dual/embodiment.yaml"), space))
            for base in (self.paths.design, repo_res, bundled):
                candidates.append((base / "yellowarm_orca_dual" / "embodiment.yaml", space))
        else:
            candidates.append(((self.paths.design / "yellowarm_orca_dual/embodiment.yaml"), "joint_full"))
            for sub in ("yellowarm_orca_dual_u8", "yellowarm_orca_dual"):
                for base in (self.paths.design, repo_res, bundled):
                    candidates.append((base / sub / "embodiment.yaml", "joint_full"))

        for p, space in candidates:
            if p.is_file():
                try:
                    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
                    urdf = data.get("urdf") if isinstance(data, dict) else None
                    if urdf and (p.parent / urdf).is_file():
                        return p.resolve(), space
                except Exception:
                    continue
        raise ValueError(
            f"Không tìm thấy embodiment.yaml + URDF khớp state_dim={state_dim} "
            f"(kiểm tra STUDIO_DESIGN_DIR hoặc scripts/embodiments/)."
        )

    def build_export_bundle(
        self,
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

        with self.paths.session() as con:
            m = one(con, "SELECT * FROM model WHERE id=?", (model_id,))
            robot = one(con, "SELECT * FROM robot WHERE id=?", (robot_id,))
        if not m or not m.get("path"):
            raise ValueError(f"Không tìm thấy model '{model_id}'.")

        ckpt_dir = catalog_path(self.root, m["path"])
        if not ckpt_dir.is_dir():
            raise ValueError(f"Thư mục checkpoint không tồn tại trên đĩa: {m['path']}")

        metadata = model_input_metadata(self.root, m)
        if metadata.get("inputs"):
            missing = set(metadata["root_sensors"]) - robot_sensor_ids(robot or {})
            if missing:
                raise ValueError("Robot thiếu sensor: " + ", ".join(sorted(missing)))
        is_native_groot = (ckpt_dir / "processor_config.json").is_file() and (ckpt_dir / "embodiment_id.json").is_file()
        family = "groot" if is_native_groot else (m.get("model_type") or "smolvla")
        if metadata.get("extra_dim") and not is_native_groot:
            raise ValueError("Xuất bundle có vector hiện hỗ trợ checkpoint GR00T native")
        if family not in ("act", "smolvla", "groot"):
            raise ValueError(
                f"Robot Agent Monitor hiện hỗ trợ họ model act / smolvla / groot (model này là '{family}')."
            )

        state_dim = m.get("state_dim")
        chunk_size = m.get("chunk_size") or 40
        if is_native_groot and not state_dim:
            _, state_dim, _, _, ng_chunk, _ = _native_groot_dims(ckpt_dir, read_json(ckpt_dir / "config.json") or {})
            chunk_size = ng_chunk or chunk_size
        if not (1 <= int(exec_steps) <= int(chunk_size)):
            raise ValueError(f"exec_steps phải nằm trong khoảng 1..{chunk_size}.")

        emb_path, action_space = self._resolve_embodiment(state_dim, robot_id=robot_id)
        if metadata.get("inputs") and dataset_id and m.get("dataset_id") and dataset_id != m["dataset_id"]:
            raise ValueError("Chọn đúng dataset đã dùng để train checkpoint này")
        ds_id = dataset_id or m.get("dataset_id")
        cams_list = jload(m.get("cameras"), []) if isinstance(m.get("cameras"), str) else (m.get("cameras") or [])
        alias = {
            "base_0_rgb": "camera1",
            "left_wrist_0_rgb": "camera2",
            "right_wrist_0_rgb": "camera3",
            "head": "camera1",
        }
        default_cams = ",".join(alias.get(c, c) for c in cams_list) if cams_list else "camera1"
        cams_str = (cameras or default_cams).strip() or "camera1"
        if metadata.get("inputs") and is_native_groot:
            features = metadata["sources"]["features"]
            names = [key.split(".")[-1] for key in metadata["inputs"] if features[key]["kind"] == "video"]
            if cameras and cameras.split(",") != names:
                raise ValueError("Tên và thứ tự camera của bundle phải khớp đầu vào đã train: " + ", ".join(names))
            cams_str = ",".join(names)

        self.bundles.mkdir(parents=True, exist_ok=True)
        bundle_file = f"{bundle_id}_{version}.zip"
        out_zip = self.bundles / bundle_file
        if out_zip.exists() and not overwrite:
            raise ValueError(
                f"Bundle '{bundle_file}' đã có sẵn trong bundles/ (có thể bấm Tải ngay, hoặc tích 'Ghi đè bundle cũ')."
            )

        staging_name = f".export-{uuid.uuid4().hex}.zip"
        out_zip = self.bundles / staging_name
        resolved_gpu = resolve_gpu_id(gpu_id)
        runner_script = self.studio.scripts_dir / "run_export_bundle_job.py"

        if is_native_groot:
            if not ds_id:
                raise ValueError(
                    "Checkpoint GR00T chưa gắn dataset_id; chọn dataset đã dùng để train trên form xuất bundle."
                )
            prep_ds = self.prepared_path(ds_id, metadata.get("inputs"))
            if not (prep_ds / "meta/modality.json").is_file():
                raise ValueError(
                    f"Không tìm thấy thư mục dữ liệu chuẩn GR00T tại '{prep_ds}' (cần thiết để đối chiếu độ chính xác ONNX vs PyTorch)."
                )
            repo = env_path("STUDIO_GROOT_REPO", self.root.parent / "Isaac-GR00T")
            groot_py = os.environ.get("STUDIO_GROOT_PYTHON") or linux_path(repo / ".venv/bin/python")
            pkg_py = (
                str(self.paths.train_python)
                if (self.paths.train_python and self.paths.train_python.exists()) and not IS_WINDOWS
                else groot_py
            )
            prefix = _wsl_prefix(repo, f"studio-export-{bundle_id}-{version}")
            host_py = "python3" if IS_WINDOWS else sys.executable
            cmd = [
                *prefix,
                host_py,
                linux_path(runner_script),
                "--mode",
                "groot_native",
                "--checkpoint",
                linux_path(ckpt_dir),
                "--dataset",
                linux_path(prep_ds),
                "--out",
                linux_path(out_zip),
                "--id",
                bundle_id,
                "--version",
                version,
                "--family",
                "groot",
                "--robot-id",
                robot_id,
                "--sim-namespace",
                sim_namespace,
                "--exec-steps",
                str(int(exec_steps)),
                "--embodiment",
                linux_path(emb_path),
                "--cameras",
                cams_str,
                "--groot-python",
                groot_py,
                "--package-python",
                pkg_py,
            ]
        else:
            if not self.studio.can_train():
                raise ValueError(f"Thiếu môi trường Python LeRobot ({self.paths.train_python}) để xuất ONNX.")
            cmd = [
                sys.executable,
                str(runner_script),
                "--mode",
                "lerobot",
                "--checkpoint",
                str(ckpt_dir),
                "--out",
                str(out_zip),
                "--id",
                bundle_id,
                "--version",
                version,
                "--family",
                family,
                "--robot-id",
                robot_id,
                "--sim-namespace",
                sim_namespace,
                "--exec-steps",
                str(int(exec_steps)),
                "--embodiment",
                str(emb_path),
                "--action-space",
                action_space,
                "--train-python",
                str(self.paths.train_python),
            ]

        params = {
            "model_id": model_id,
            "run": m.get("run_id") or bundle_id,
            "dataset": ds_id,
            "model": family,
            "bundle_id": bundle_id,
            "version": version,
            "bundle_file": bundle_file,
            "staging_name": staging_name,
            "overwrite": overwrite,
            "robot_id": robot_id,
            "sim_namespace": sim_namespace,
            "exec_steps": int(exec_steps),
            "cameras": cams_str,
            "gpu_id": resolved_gpu,
        }
        return cmd, params

    def build_prepare_groot(self, dataset_id: str):
        """Build a CPU job to convert a Studio dataset into NVIDIA Isaac-GR00T native format."""
        with self.paths.session() as con:
            ds = one(con, "SELECT * FROM dataset WHERE id=?", (dataset_id,))
        if not ds:
            raise ValueError(f"dataset '{dataset_id}' không tồn tại")
        src = catalog_path(self.root, ds["path"])
        if not (src / "data").exists():
            raise ValueError(f"dataset '{dataset_id}' không có thư mục data/ trên máy này")
        from src.services.dataset_clone import derive_clone_groot

        derive_clone_groot(src, dataset_directory(self.groot_datasets_root(), dataset_id), self.groot_datasets_root())
        cmd = self.prepare_command(dataset_id, src)
        params = {"run": dataset_id, "dataset": dataset_id, "model": "groot_prepare"}
        return cmd, params
