"""Launch NVIDIA's native Isaac-GR00T fine-tuner and native dataset converter (WSL/Linux)."""
import os
import shlex
import subprocess
from pathlib import Path

from . import config as C

DATASET = "dual_orca_shop_v2_head"


def linux_path(path):
    if os.name != "nt":
        return str(path)
    resolved = Path(path).resolve()
    return f"/mnt/{resolved.drive[0].lower()}/" + "/".join(resolved.parts[1:])


def groot_datasets_root() -> Path:
    return C._path("STUDIO_GROOT_DATASETS", C.DATASETS.parent / "groot")


def prepared_datasets() -> list[str]:
    """Return dataset IDs that already have a prepared native GR00T folder with meta/modality.json."""
    root = groot_datasets_root()
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir() and (p / "meta/modality.json").is_file())


def _wsl_prefix(repo: Path, unit_name: str) -> list[str]:
    if os.name != "nt":
        return []
    distro = os.environ.get("STUDIO_GROOT_WSL_DISTRO", "Ubuntu-24.04")
    return [
        "wsl.exe", "-d", distro, "--exec", "systemd-run", "--quiet", "--wait", "--pipe",
        "--collect", "--service-type=exec", "--property=TimeoutStopSec=180",
        f"--working-directory={linux_path(repo)}", f"--unit={unit_name}",
    ]


def command(dataset, output, steps, batch, extra_args=None, source_dir: Path | None = None,
            cuda_devices: str | None = None, preview=False):
    repo = C._path("STUDIO_GROOT_REPO", C.ROOT.parent / "Isaac-GR00T")
    launcher = repo / "gr00t/experiment/launch_finetune.py"
    base = C._path("STUDIO_GROOT_BASE", C.MODELS / "GR00T-N1.7-3B")
    prepared = groot_datasets_root() / dataset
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
        modality_cfg = (C.ROOT / "scripts/groot_u8_config.py" if dataset == DATASET
                        else prepared / "groot_modality_config.py")
    if extra_args is not None:
        tail = list(extra_args)
    else:
        tail = ["--num-gpus=1", "--no-tune-diffusion-model", f"--global-batch-size={batch}",
                "--shard-size=64", "--dataloader-num-workers=1", f"--max-steps={steps}",
                f"--save-steps={min(steps, 10000)}"]

    groot_offline = os.environ.get("STUDIO_GROOT_HF_OFFLINE", "0")
    wrapper = C.ROOT / "scripts/groot_launch_wrapper.py"
    cuda_env = [f"CUDA_VISIBLE_DEVICES={cuda_devices}"] if cuda_devices else []
    train_argv = [
        "env", *cuda_env, f"HF_HOME={linux_path(C.HF_HOME)}", f"HF_HUB_OFFLINE={groot_offline}",
        "HOME=/root", "NO_ALBUMENTATIONS_UPDATE=1", "PYTHONUNBUFFERED=1",
        python, linux_path(wrapper), linux_path(launcher),
        "--base-model-path", linux_path(base),
        "--dataset-path", linux_path(prepared),
        "--embodiment-tag", "NEW_EMBODIMENT",
        "--modality-config-path", linux_path(modality_cfg),
        *tail, "--output-dir", linux_path(output),
    ]
    if not needs_prep or source_dir is None:
        return [*prefix, *train_argv]

    # Auto-prepare native NVIDIA GR00T dataset on first run before launching finetune
    conv_py = os.environ.get("STUDIO_GROOT_CONVERT_PYTHON", "/root/.venvs/studio-groot-convert/bin/python")
    prep_script = C.ROOT / ("scripts/prepare_groot_u8.py" if dataset == DATASET else "scripts/prepare_groot_native.py")
    prep_argv = ["env", "PYTHONUNBUFFERED=1", conv_py, linux_path(prep_script),
                 linux_path(repo), linux_path(source_dir), linux_path(prepared)]
    mod_file = shlex.quote(linux_path(prepared / "meta/modality.json"))
    bash_cmd = (
        f"set -e; "
        f"if [ ! -f {mod_file} ]; then "
        f"echo '[studio] [1/2] Đang chuẩn bị dữ liệu sang định dạng gốc NVIDIA Isaac-GR00T ({dataset})...'; "
        f"{shlex.join(prep_argv)}; "
        f"fi; "
        f"echo '[studio] [2/2] Bắt đầu fine-tune NVIDIA Isaac-GR00T...'; "
        f"exec {shlex.join(train_argv)}"
    )
    return [*prefix, "bash", "-c", bash_cmd]


def prepare_command(dataset_id: str, source_dir: Path) -> list[str]:
    """Build standalone command to convert a dataset into NVIDIA Isaac-GR00T native format."""
    repo = C._path("STUDIO_GROOT_REPO", C.ROOT.parent / "Isaac-GR00T")
    if not (repo / "scripts/lerobot_conversion/convert_v3_to_v2.py").is_file():
        raise ValueError(f"Không tìm thấy scripts/lerobot_conversion trong STUDIO_GROOT_REPO ({repo})")
    dest = groot_datasets_root() / dataset_id
    if (dest / "meta/modality.json").is_file():
        raise ValueError(f"Dataset '{dataset_id}' đã có sẵn bản chuẩn hóa NVIDIA GR00T tại {dest}")
    conv_py = os.environ.get("STUDIO_GROOT_CONVERT_PYTHON", "/root/.venvs/studio-groot-convert/bin/python")
    script = C.ROOT / ("scripts/prepare_groot_u8.py" if dataset_id == DATASET else "scripts/prepare_groot_native.py")
    prefix = _wsl_prefix(repo, f"studio-groot-prep-{dataset_id}")
    return [*prefix, "env", "PYTHONUNBUFFERED=1", conv_py, linux_path(script),
            linux_path(repo), linux_path(source_dir), linux_path(dest)]


def cancel_wsl(run):
    distro = os.environ.get("STUDIO_GROOT_WSL_DISTRO", "Ubuntu-24.04")
    subprocess.run(["wsl.exe", "-d", distro, "--exec", "systemctl", "stop",
                    f"studio-groot-{run}.service"], timeout=190, check=False)
    subprocess.run(["wsl.exe", "-d", distro, "--exec", "systemctl", "stop",
                    f"studio-groot-prep-{run}.service"], timeout=45, check=False)
