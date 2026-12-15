"""Job huấn luyện của Training app (ADR-012, spec 001).

Chép từ `apps/Training-Management-Server/backend/app/jobs.py` (bản cũ giữ nguyên để đối chiếu). Job chạy script có
sẵn bằng tiến trình con; app không chứa code huấn luyện (ADR-005, ADR-012). Một luồng worker chạy lần lượt từng job
`queued` (tối đa một job `running` trong app này, như bản cũ; không khóa GPU giữa hai app — FR-008).

Khác bản cũ, có chủ đích:
- Đường dẫn lấy từ `StudioPaths` (STUDIO_DATA_ROOT, STUDIO_TRAIN_PYTHON…) thay cho suy từ vị trí code (FR-010).
- Chạy được Windows và Linux: phần theo hệ điều hành nằm ở `launch_process` / `stop_process_tree` (research R5).
- FR-007a.2: câu báo thiếu môi trường train hướng dẫn kiểm tra STUDIO_TRAIN_PYTHON.
- FR-008a: lần đầu nhận một DB chưa có dấu `PRAGMA application_id`, job `queued` / `running` có sẵn → `interrupted`.
- Worker khởi động muộn khi DB được chuẩn bị sau lúc app khởi động (`ensure_started`, US3 kịch bản 6).
- Trạng thái nằm trong instance thay vì biến module, để test dựng runner riêng cho từng DB.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import IO, Any

from src.models.training import (
    JobLog,
    StudioConflictError,
    StudioIndexer,
    StudioInvalidError,
    StudioUnavailableError,
)
from src.services import trace
from src.services.data_check import check_dataset
from src.services.dataset_origin import read_origin, write_origin
from src.services.groot_weights import append_groot_weights, install_groot_weights
from src.services.policy_commands import (
    PolicyCommands,
    cancel_wsl,
    dataset_directory,
    gpu_free_gib_for,
    gpu_info,
    gpus_info,
    linux_path,
    resolve_gpu_id,
)
from src.services.studio_db import StudioPaths, jdump, jload, one, rows
from src.services.studio_indexer import checkpoint_paths, read_json
from src.services.train_metrics import _latest_trainer_state, _merge_hf, parse_log_metrics
from src.services.train_preflight import (
    OVER_BUDGET_EXIT,
    PREFLIGHT_TIMEOUT_EXIT,
    PreflightConfig,
    error_message,
    estimate,
    needs_preflight,
    over_budget_message,
    preflight_command,
    summary_line,
    timeout_message,
)
from src.services.train_stats import prepare_train_root, record_path, remove_train_root, stats_json, write_record
from src.services.training_inputs import LINEAGE_FIELDS


def time_limit_message(seconds: float | None) -> str:
    return f"Bản demo: job dùng GPU tối đa {(seconds or 0) / 60:g} phút, đã dừng"


NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{2,59}$")
TRAIN_MODULE = ["-m", "lerobot.scripts.lerobot_train"]
MODEL_TYPES = ("act", "smolvla", "turbovla")
FLOW_TYPES = frozenset({"generate", "combine", "simtest", "gate2", "deploy_build", "validate", "shelfbench", "shelfeval",
                        "rescore"})  # job của spec 005 (chạy cả luồng từ web); rescore: chấm lại fc-v2 (spec 009)
PHASE_TRAIN_SCRIPT = "phase_train.py"  # spec 009 US2: launcher lerobot với sampler theo khâu
TRAIN_EPISODES_NORM = "train_episodes"  # params.normalization: stats chuẩn hóa chỉ từ các episode train (train_stats.py)
# Runner nhận danh sách episode train: LeRobot (`--dataset.episodes`), GR00T (wrapper `--studio-episodes`).
SUBSET_RUNNERS = frozenset({"lerobot", "groot_native"})
CHUNK_DEFAULTS = {"act": 100, "smolvla": 50, "turbovla": 16}  # mặc định lerobot 0.6.1 / HORIZON của turbovla_policy.py

# Dấu "DB đã được backend mới nhận" (FR-008a, data-model.md): ghi vào header file SQLite, không thêm bảng / cột.
APP_ID = 0x47545331  # "GTS1"
LEGACY_JOB_RESULT = {"error": "job từ DB trước, không tự chạy (gửi lại nếu vẫn cần)"}

# Linux: hủy gửi SIGTERM cho cả nhóm, chờ tối đa chừng này giây rồi SIGKILL nếu nhóm còn sống (FR-008).
KILL_GRACE_SECONDS = 10.0

NO_TRAIN_ENV = (
    "máy này chưa có môi trường train (kiểm tra STUDIO_TRAIN_PYTHON: chưa điền hoặc không thấy file Python của môi "
    "trường train): app chỉ dùng để xem dữ liệu, không chạy được job train"
)


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


# ------------------------------------------------------------------------------------------------ theo hệ điều hành
Launcher = Callable[[list[str], Path, dict[str, str], IO[bytes]], subprocess.Popen]


def launch_process(cmd: list[str], cwd: Path, env: dict[str, str], out: IO[bytes]) -> subprocess.Popen:
    """Chạy lệnh trong nhóm tiến trình riêng để hủy dừng được cả tiến trình con."""
    kwargs: dict[str, Any] = {"cwd": str(cwd), "env": env, "stdout": out, "stderr": subprocess.STDOUT}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    else:
        kwargs["start_new_session"] = True  # pgid = pid
    return subprocess.Popen(cmd, **kwargs)


def stop_process_tree(p: subprocess.Popen) -> None:
    """Dừng tiến trình và mọi tiến trình con của nó.

    Windows: `taskkill /T /F` như bản cũ. Linux: SIGTERM cả nhóm, chờ có giới hạn rồi SIGKILL nếu nhóm còn sống
    (chạy ở luồng nền để request hủy không phải chờ).
    """
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
        return
    groups = _job_process_groups(p.pid)
    for group in tuple(groups):
        try:
            os.killpg(group, signal.SIGTERM)
        except ProcessLookupError:
            groups.remove(group)
    threading.Thread(
        target=_kill_groups_after_grace, args=(groups,), daemon=True, name=f"job-kill-{p.pid}"
    ).start()


def _job_process_groups(pid: int) -> set[int]:
    """Snapshot child groups before terminating the launcher that owns them."""
    groups = {pid}
    children: dict[int, list[tuple[int, int]]] = {}
    for proc in Path("/proc").glob("[0-9]*/stat"):
        try:
            _, parent, group, *_ = proc.read_text(encoding="utf-8", errors="replace").rsplit(")", 1)[1].split()
        except (OSError, IndexError, ValueError):
            continue
        children.setdefault(int(parent), []).append((int(proc.parent.name), int(group)))
    pending = [pid]
    while pending:
        for child, group in children.get(pending.pop(), ()):
            pending.append(child)
            groups.add(group)
    return groups


def _kill_groups_after_grace(groups: set[int]) -> None:
    deadline = time.monotonic() + KILL_GRACE_SECONDS
    while groups and time.monotonic() < deadline:
        for group in tuple(groups):
            try:
                os.killpg(group, 0)
            except ProcessLookupError:
                groups.remove(group)
        time.sleep(0.1)
    for group in groups:
        try:
            os.killpg(group, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _last_error_line(log: Path) -> str | None:
    if not log.is_file():
        return None
    tail = log.read_bytes()[-16_000:].decode("utf-8", errors="replace").splitlines()
    lines = [ln.strip() for ln in tail if ln.strip() and not ln.strip().startswith("[studio]")]
    for ln in reversed(lines):
        if any(
            k in ln
            for k in ("Error:", "Exception:", "RuntimeError", "ValueError", "CUDA out of memory", "FileNotFoundError")
        ):
            return ln[:240]
    return lines[-1][:240] if lines else None


def holdout_episodes(n: int, fraction: float) -> list[int]:
    """`ceil(n * fraction)` episode rải đều trên dataset (giữa mỗi đoạn n/k), để mọi phần được giữ lại một ít: dataset gộp
    xếp episode theo món, nên lấy k episode cuối sẽ chỉ còn một món. Không dùng `eval_split` của LeRobot: nó chia theo câu
    lệnh, mỗi câu ít nhất một episode, nên dataset có nhiều cách nói giữ lại quá nhiều (75 / 200 ở shop v3). Cần giữ lại
    ít nhất 1 và còn ít nhất 1 để train; không thì []."""
    import math

    k = math.ceil(n * fraction)
    if n < 2 or not 1 <= k < n:
        return []
    return sorted({min(n - 1, int((i + 0.5) * n / k)) for i in range(k)})


def gpu_free_gib() -> float | None:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        used, total = (float(x) for x in r.stdout.strip().splitlines()[0].split(","))
        return (total - used) / 1024
    except Exception:
        return None


@dataclass(frozen=True)
class TrainLaunch:
    """Tham số chạy job train mà máy chủ của lab cần chỉnh (cùng tên biến, cùng mặc định với backend cũ `config.py`).

    `num_workers`: `STUDIO_TRAIN_NUM_WORKERS`; `policy_device`: `STUDIO_POLICY_DEVICE` (chỉ ACT, SmolVLA lấy từ base);
    `gpu_min_free_gib`: `STUDIO_GPU_MIN_FREE_GIB`, GPU trống ít hơn thì job không chạy.
    `turbovla_python`: `STUDIO_TURBOVLA_PYTHON`, Python có lerobot + timm + gói `turbovla`; None = không train TurboVLA.
    """

    num_workers: int = 4
    policy_device: str = "cuda"
    gpu_min_free_gib: float = 4.0
    turbovla_python: Path | None = None


# ------------------------------------------------------------------------------------------------ log (US1)
class StudioJobLogs:
    """Hiện thực `JobLogReader`."""

    def __init__(self, paths: StudioPaths):
        self.paths = paths

    def tail_log(self, job_id: int, tail: int = 80) -> JobLog:
        p = self.paths.logs / "studio" / f"job_{job_id}.log"
        if not p.exists():
            return JobLog(lines=[])
        raw = p.read_bytes()[-200_000:].decode("utf-8", errors="replace")
        lines = [ln.rstrip() for part in raw.replace("\r", "\n").split("\n") for ln in [part] if ln.strip()]
        # collapse tqdm progress spam: keep only the last progress line
        out, last_bar = [], None
        for ln in lines:
            if ln.lstrip().startswith("Training:") or any(
                marker in ln for marker in ("it/s]", "it/s,", "step/s]", "step/s,")
            ):
                last_bar = ln
            else:
                out.append(ln)
        if last_bar:
            out.append(last_bar[-200:])
        return JobLog(lines=out[-tail:])


def _parse_gpu_ids(value: Any) -> list[int]:
    """Trích danh sách chỉ số GPU từ `selected_gpu` / `gpu_id` (int, '0,1', [0, 1], dict telemetry)."""
    if value is None or isinstance(value, bool):
        return []
    if isinstance(value, int):
        return [value]
    if isinstance(value, dict):
        return _parse_gpu_ids(value.get("index"))
    if isinstance(value, (list, tuple)):
        return [int(x) for x in value if isinstance(x, int) or (isinstance(x, str) and x.strip().isdigit())]
    raw = str(value).strip()
    if not raw or raw == "auto":
        return []
    return [int(x.strip()) for x in raw.split(",") if x.strip().isdigit()]


def _assigned_gpus(params: dict[str, Any]) -> set[int]:
    """Tập các chỉ số GPU đang bị job `running` giữ theo dữ liệu lưu trong DB (`params.selected_gpu` hoặc `params.gpu_id`)."""
    if params.get("selected_gpu") is not None:
        return set(_parse_gpu_ids(params["selected_gpu"]))
    return set(_parse_gpu_ids(params.get("gpu_id")))


# ------------------------------------------------------------------------------------------------ hàng đợi (US3)
class StudioJobs:
    """Hiện thực `JobRunner`. `launcher`, `gpu_probe` và `gpus_probe` thay được trong test (không cần GPU thật)."""

    def __init__(
        self,
        paths: StudioPaths,
        index: StudioIndexer,
        launcher: Launcher = launch_process,
        gpu_probe: Callable[[], float | None] = gpu_free_gib,
        max_steps: int = 200_000,
        max_batch: int = 64,
        preflight: PreflightConfig | None = None,
        launch: TrainLaunch | None = None,
        max_gpu_seconds: float | None = None,
        max_gpu_jobs: int | None = None,
        max_parallel_jobs: int | None = None,
        gpus_probe: Callable[[], list[dict[str, Any]]] | None = None,
    ):
        self.paths = paths
        # Bản demo: job dùng GPU chạy quá chừng này giây thì dừng, ghi `failed` kèm lý do. None = không giới hạn.
        self.max_gpu_seconds = max_gpu_seconds
        self.max_gpu_jobs = max_gpu_jobs
        self.max_parallel_jobs = max_parallel_jobs
        # Script chấm checkpoint trên bộ validation (job `validate`); `main.py` đổi theo STUDIO_SIM_SCRIPTS_DIR nếu có.
        self.scripts_dir = Path(__file__).resolve().parents[2] / "apps" / "Training-Management-Server" / "scripts"
        self.launch = launch or TrainLaunch()
        self.presets = PolicyCommands(self)
        self.index = index
        self.launcher = launcher
        self.gpu_probe = gpu_probe
        self.gpus_probe = gpus_probe
        # Trần steps / batch: `STUDIO_TRAIN_MAX_STEPS` / `STUDIO_TRAIN_MAX_BATCH` (cùng tên, cùng mặc định với backend cũ
        # sau PR #27 của Dũng). Mặc định 200000 / 64 thì câu lỗi trùng nguyên văn bản cũ.
        self.max_steps = max_steps
        self.max_batch = max_batch
        # Chạy thử chặn ngân sách GPU-giờ (spec 002). None = không chạy thử, như backend cũ (test cũ, bộ đối chiếu).
        self.preflight = preflight
        self._wake = threading.Event()
        self._worker_wakes: list[threading.Event] = []
        self._stop = threading.Event()
        self._procs: dict[int, subprocess.Popen] = {}
        # Nhật ký thao tác (spec 006): `main.py` nối `AccessService.job_event`; None = không ghi (test, công cụ dòng lệnh).
        self.on_event: Callable[[dict[str, Any], str, dict[str, Any] | None], None] | None = None
        self._cancel: set[int] = set()
        self._lock = threading.Lock()
        self._claim_lock = threading.Lock()
        self._reindex_lock = threading.Lock()
        self._start_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._threads: list[threading.Thread] = []

    def _query_gpus(self) -> list[dict[str, Any]]:
        if self.gpus_probe is not None:
            return list(self.gpus_probe() or [])
        if self.gpu_probe is gpu_free_gib:
            return list(gpus_info() or [])
        return []

    def _configured_max_parallel_jobs(self) -> int | None:
        if self.max_parallel_jobs is not None:
            return max(1, int(self.max_parallel_jobs))
        raw = os.environ.get("STUDIO_MAX_PARALLEL_JOBS", "").strip()
        if raw.isdigit() and int(raw) >= 1:
            return int(raw)
        return None

    def _notify_workers(self) -> None:
        self._wake.set()
        for ev in list(self._worker_wakes):
            ev.set()

    # ---------------------------------------------------------------- đường dẫn
    @property
    def job_logs(self) -> Path:
        return self.paths.logs / "studio"

    def can_train(self) -> bool:
        """True khi có Python của môi trường train (máy chỉ để xem dữ liệu thì không có)."""
        p = self.paths.train_python
        return bool(p and p.is_file())

    def smolvla_base(self) -> dict[int, Path]:
        """Checkpoint SmolVLA nền theo số chiều state (xem models/)."""
        models = self.paths.models
        return {16: models / "smolvla_base_humanoid", 8: models / "smolvla_base_yellowarm"}

    def resolve_smolvla_base(self, state_dim: int, action_dim: int | None) -> Path | None:
        """Base cho một dataset: bản đã chuyển cho đúng robot nếu có, không thì `models/smolvla_base` gốc.

        SmolVLA gốc tự đệm state / action tới `max_state_dim` / `max_action_dim` (config.json, 32 với `lerobot/smolvla_base`),
        nên dùng được cho robot chưa có bản chuyển riêng (vd YellowArm hai tay ORCA, 18 chiều) miễn số chiều không vượt giới hạn.
        """
        specific = self.smolvla_base().get(state_dim)
        if specific and specific.exists():
            return specific
        generic = self.paths.models / "smolvla_base"
        try:
            cfg = json.loads((generic / "config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        fits = state_dim <= int(cfg.get("max_state_dim", 0)) and (action_dim or 0) <= int(cfg.get("max_action_dim", 0))
        return generic if fits else None

    def dataset_features_base(self, base: Path) -> Path:
        """Bản của `base` có `input_features` / `output_features` rỗng, để checkpoint ghi đúng số chiều của dataset.

        LeRobot (`policies/factory.py`, `make_policy`) luôn lấy `output_features` từ dataset nhưng chỉ lấy `input_features`
        khi config chưa có. `lerobot/smolvla_base` khai state 6-D (SO-100), nên checkpoint fine-tune giữ `observation.state`
        6-D trong config.json dù train trên state của dataset (vd 18-D, SmolVLA tự đệm tới `max_state_dim`). Config sai đó
        làm cổng 1 (`dims_match`) fail và `export_bundle.py` xuất sai kích thước state. Trọng số và file processor liên kết
        cứng (không tốn chỗ), chép nếu ổ không hỗ trợ; tạo một lần, dùng lại cho mọi dataset.
        """
        out = base.parent / f"{base.name}_dataset_features"
        cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))
        cfg["input_features"], cfg["output_features"] = {}, {}
        out.mkdir(exist_ok=True)
        for f in base.iterdir():
            if not f.is_file() or f.suffix not in (".safetensors", ".json") or f.name == "config.json":
                continue
            target = out / f.name
            if target.exists() and target.stat().st_size == f.stat().st_size:
                continue
            target.unlink(missing_ok=True)
            try:
                os.link(f, target)
            except OSError:
                shutil.copy2(f, target)
        (out / "config.json").write_text(json.dumps(cfg, indent=4), encoding="utf-8")
        return out

    def turbovla_weights(self) -> Path:
        """Encoder nền của TurboVLA (`bert-base-uncased/`, `dinov3-vitb16-pretrain-lvd1689m/`) trong models/turbovla."""
        return self.paths.models / "turbovla"

    def turbovla_command(self) -> tuple[Path, list[str]]:
        """(Python, đầu lệnh) của job train TurboVLA: `scripts/turbovla_policy.py train`, cùng cờ như lerobot_train."""
        py = self.launch.turbovla_python
        if py is None or not py.is_file():
            raise StudioInvalidError("máy này chưa cài môi trường TurboVLA (STUDIO_TURBOVLA_PYTHON) nên không train "
                                     "được TurboVLA")
        w = self.turbovla_weights()
        missing = [n for n in ("bert-base-uncased", "dinov3-vitb16-pretrain-lvd1689m") if not (w / n).is_dir()]
        if missing:
            raise StudioInvalidError(f"thiếu encoder nền của TurboVLA trong {w}: {', '.join(missing)}")
        return py, ["-u", str(self.scripts_dir / "turbovla_policy.py"), "train"]

    def hf_env(self) -> dict[str, str]:
        root = self.paths.require_root()
        env = dict(os.environ)
        env.update(
            {
                "HF_HOME": str(self.paths.models / "hf_home"),
                "HF_HUB_OFFLINE": os.environ.get("STUDIO_HF_HUB_OFFLINE", "1"),
                "HF_DATASETS_CACHE": os.environ.get("HF_DATASETS_CACHE", str(Path(root.anchor) / "hfds")),  # short path: avoids WinError 206
                "PYTHONUTF8": "1",
                "PYTHONIOENCODING": "utf-8",
                "TOKENIZERS_PARALLELISM": "false",
            }
        )
        if self.launch.turbovla_python:  # policy_server.py / score_validation.py chuyển checkpoint TurboVLA sang Python này
            env["STUDIO_TURBOVLA_PYTHON"] = str(self.launch.turbovla_python)
            env.setdefault("STUDIO_TURBOVLA_WEIGHTS", str(self.turbovla_weights()))
        return env

    # ---------------------------------------------------------------- submit / control
    def build_train(
        self, dataset_id: str, model_type: str, steps: int, batch_size: int, run_name: str,
        init_model_id: str | None = None, lr: float | None = None, save_freq: int | None = None,
        target: str = "runner",
    ) -> tuple[list[str], dict[str, Any]]:
        """Trả (cmd, params) hoặc ném `StudioInvalidError` với thông báo cho người dùng (như bản cũ).
        `lr` (spec 008, tuỳ chọn): learning rate của optimizer; None = mặc định của model như bản cũ.
        `save_freq` (spec 008, tuỳ chọn): lưu checkpoint mỗi N bước; None = như bản cũ (min(steps, 10000))."""
        remote = target in ("colab", "runner")
        if not remote and not self.can_train():
            raise StudioInvalidError(NO_TRAIN_ENV)
        with self.paths.session() as con:
            ds = one(con, "SELECT * FROM dataset WHERE id=?", (dataset_id,))
        if not ds:
            raise StudioInvalidError(f"dataset '{dataset_id}' không tồn tại")
        root = self.paths.require_root()
        if not (root / ds["path"] / "data").exists():
            raise StudioInvalidError(
                f"dataset '{dataset_id}' trên máy này chỉ có metadata (không có data/video) nên không train được"
            )
        if ds["status"] == "superseded":
            raise StudioInvalidError("dataset là bản cũ đã được thay thế")
        if model_type not in MODEL_TYPES:
            raise StudioInvalidError("model_type hiện chỉ hỗ trợ 'act', 'smolvla' và 'turbovla'")
        if not NAME_RE.match(run_name or ""):
            raise StudioInvalidError("tên run phải gồm chữ/số/_/- (3–60 ký tự)")
        if (self.paths.outputs / run_name).exists():
            raise StudioInvalidError(f"outputs/{run_name} đã tồn tại; chọn tên khác (app không ghi đè kết quả cũ)")
        if not 1 <= steps <= self.max_steps or not 1 <= batch_size <= self.max_batch:
            raise StudioInvalidError(f"steps phải 1–{self.max_steps} và batch_size 1–{self.max_batch}")
        out = self.paths.outputs / run_name
        common = [
            f"--dataset.repo_id=local/{dataset_id}",
            f"--dataset.root={root / ds['path']}",
            "--dataset.video_backend=pyav",
            "--policy.push_to_hub=false",
            f"--batch_size={batch_size}",
            f"--num_workers={self.launch.num_workers}",
            f"--log_freq={max(1, min(200, steps // 10))}",
            "--wandb.enable=false",
            f"--steps={steps}",
            f"--save_freq={max(1, min(steps, save_freq or 10000))}",
            f"--output_dir={out}",
            f"--job_name={run_name}",
        ]
        init = "scratch (lerobot defaults)"
        python: Path | str = self.paths.train_python or "python"
        module = TRAIN_MODULE
        if model_type == "turbovla":
            init = "pretrained encoders (DINOv3 + BERT), fusion + head from scratch"
            if not remote:
                python, module = self.turbovla_command()
            else:
                python = self.launch.turbovla_python or "python"
                module = ["-u", str(self.scripts_dir / "turbovla_policy.py"), "train"]
        if init_model_id:  # huấn luyện tiếp từ checkpoint đã có (ADR-016): cùng loại model, cùng số chiều với dataset
            parent = self._parent_checkpoint(init_model_id, model_type, ds)
            head = [f"--policy.path={root / parent['path']}"]
            if model_type in ("act", "turbovla"):
                head.append(f"--policy.device={self.launch.policy_device}")
            init = parent["path"]  # đường dẫn checkpoint cha: chỉ mục nối run này vào dòng của model cha
        elif model_type == "act":
            head = ["--policy.type=act", f"--policy.device={self.launch.policy_device}"]
        elif model_type == "turbovla":
            head = [f"--policy.device={self.launch.policy_device}"]
        else:
            base = self.resolve_smolvla_base(ds["state_dim"], ds.get("action_dim"))
            if base is None:  # câu lỗi giữ nguyên văn bản cũ khi train local; trên Colab worker tự tải smolvla_base
                if not remote:
                    raise StudioInvalidError(f"không có base SmolVLA cho state {ds['state_dim']}-D")
                head = ["--policy.type=smolvla", f"--policy.device={self.launch.policy_device}"]
                init = "models/smolvla_base_dataset_features"
            else:
                if base == self.paths.models / "smolvla_base":  # base gốc khai state của SO-100: để LeRobot lấy từ dataset
                    base = self.dataset_features_base(base)
                head = [f"--policy.path={base}"]
                init = str(base.relative_to(root)).replace("\\", "/")
        if model_type == "turbovla":
            head.append(f"--policy.weights_dir={self.turbovla_weights()}")
        cmd = [str(python), *module, *head, *common]
        if lr is not None:  # spec 008: chỉ thêm cờ khi người dùng chọn, lệnh cũ không đổi
            if not 0 < lr < 1:
                raise StudioInvalidError("learning rate phải trong (0; 1)")
            cmd.append(f"--policy.optimizer_lr={lr:g}")
        params = {
            "run": run_name,
            "dataset": dataset_id,
            "model": model_type,
            "steps": steps,
            **({"lr": lr} if lr is not None else {}),
            **({"save_freq": save_freq} if save_freq is not None else {}),
            "batch_size": batch_size,
            "init": init,
            "dataset_path": ds["path"],
        }
        if init_model_id:
            params["init_model"] = init_model_id
        return cmd, params

    def _parent_checkpoint(self, model_id: str, model_type: str, ds: dict[str, Any]) -> dict[str, Any]:
        """Checkpoint cha phải có trong chỉ mục, cùng loại model, cùng số chiều state / action với dataset, có trên đĩa."""
        with self.paths.session() as con:
            m = one(con, "SELECT * FROM model WHERE id=? AND hidden=0", (model_id,))
        if not m or not m.get("path"):
            raise StudioInvalidError(f"không có checkpoint '{model_id}' để huấn luyện tiếp")
        if (m.get("model_type") or "").lower() != model_type:
            raise StudioInvalidError(f"checkpoint '{model_id}' là {m.get('model_type')}, không huấn luyện tiếp thành {model_type}")
        dims = [("state", m.get("state_dim"), ds.get("state_dim")), ("action", m.get("action_dim"), ds.get("action_dim"))]
        bad = [f"{k} {a}-D ≠ dataset {b}-D" for k, a, b in dims if a and b and a != b]
        if bad:
            raise StudioInvalidError(f"checkpoint '{model_id}' không khớp dataset: {'; '.join(bad)}")
        if not (self.paths.require_root() / m["path"]).is_dir():
            raise StudioInvalidError(f"thư mục checkpoint '{m['path']}' không có trên máy này")
        return m

    def submit_train(self, dataset_id: str, model_type: str, steps: int | None = None, batch_size: int | None = None,
                     run_name: str = "", init_model_id: str | None = None, validation_dataset_id: str | None = None,
                     validation_holdout: float | None = None, lr: float | None = None,
                     save_freq: int | None = None, episodes: list[int] | None = None,
                     extra_params: dict[str, Any] | None = None, target: str = "runner",
                     mode_id: str | None = None, modules: dict[str, bool] | None = None,
                     params: dict[str, Any] | None = None, gpu_id: str | None = None,
                     inputs: list[str] | None = None) -> int:
        """`POST /api/jobs/train`: hỗ trợ chọn mode_id / modules / params / gpu_id chạy trên cả `local` và `colab` (A100).
        `validation_dataset_id`: kiểm ngay (có, là bộ validation, cùng robot / số chiều); train xong thì xếp job `validate`.
        `validation_holdout`: giữ lại phần đó của episode, rải đều trên dataset (`holdout_episodes`); train chỉ trên phần
        còn lại (`--dataset.episodes`), train xong job `validate` chấm checkpoint trên đúng các episode giữ lại."""
        if validation_dataset_id and validation_holdout:
            raise StudioInvalidError("chọn một: bộ validation đi cùng hoặc giữ lại một phần episode, không cả hai")
        if validation_holdout is not None and not 0 < validation_holdout <= 0.3:
            raise StudioInvalidError("phần episode giữ lại làm validation phải trong (0; 0,3]")
        if episodes is not None and not episodes:  # spec 008: lọc DR lúc train
            raise StudioInvalidError("bộ lọc không còn episode nào để train")
        self.check_dataset_data(dataset_id)
        use_presets = self.presets.has_config(model_type) and (
            model_type not in MODEL_TYPES or any(x is not None for x in (mode_id, modules, params, gpu_id))
        )
        if use_presets:
            merged_user_params = dict(params or {})
            if lr is not None:
                merged_user_params.setdefault("lr", lr)
            if save_freq is not None:
                merged_user_params.setdefault("save_steps", save_freq)
            try:
                cmd, built_params = self.presets.build_train(
                    dataset_id, model_type, steps, batch_size, run_name,
                    mode_id=mode_id, modules=modules, extra_params=merged_user_params or None,
                    gpu_id=gpu_id, init_model_id=init_model_id, target=target,
                    **({"inputs": inputs} if inputs is not None else {}),
                )
            except ValueError as exc:
                raise StudioInvalidError(str(exc)) from exc
            if validation_dataset_id and built_params.get("runner") != "lerobot":
                raise StudioInvalidError(
                    f"chấm validation tự động hiện chỉ hỗ trợ model chạy trên LeRobot "
                    f"(model '{model_type}' dùng runner '{built_params.get('runner')}')"
                )
        else:
            eff_steps = 100 if steps is None else steps
            eff_batch = 8 if batch_size is None else batch_size
            cmd, built_params = self.build_train(
                dataset_id, model_type, eff_steps, eff_batch, run_name, init_model_id, lr, save_freq, target=target
            )
            with self.paths.session() as con:
                dataset = one(con, "SELECT * FROM dataset WHERE id=?", (dataset_id,))
            if inputs is not None or dataset.get("features") or (self.paths.require_root() / dataset["path"] / "meta/sources.json").is_file():
                try:
                    built_params.update(self.presets.training_inputs(
                        dataset, inputs, "lerobot" if model_type in {"act", "smolvla"} else model_type, target
                    ))
                except ValueError as exc:
                    raise StudioInvalidError(str(exc)) from exc
            if gpu_id is not None and target == "local" and (gpu_id or "").strip() not in ("", "auto"):
                try:
                    built_params["gpu_id"] = resolve_gpu_id(gpu_id, gpus=self._query_gpus())
                except ValueError as exc:
                    raise StudioInvalidError(str(exc)) from exc
        filtered_root = built_params.get("inputs") and built_params.get("runner", "lerobot") == "lerobot"
        if filtered_root:
            if built_params.get("extra_dim") and model_type != "act":
                raise StudioInvalidError("Đầu vào vector hỗ trợ GR00T native và ACT")
            if built_params.get("extra_dim") and init_model_id:
                raise StudioInvalidError("ACT có vector bổ sung cần khởi tạo run từ đầu")
            if validation_dataset_id or validation_holdout:
                raise StudioInvalidError("Validation tự động của LeRobot chưa hỗ trợ lựa chọn đầu vào")
            built_params["filtered_train_root"] = True
        explicit_subset = validation_holdout is not None or episodes is not None
        subset_runner = built_params.get("runner", "lerobot")
        if explicit_subset and subset_runner not in SUBSET_RUNNERS:
            # Dataset root của run chỉ thay stats.json, dữ liệu vẫn link đủ mọi episode: runner không nhận danh sách episode
            # (OpenPI, Xiaomi / lệnh ngoài) sẽ train cả episode "giữ lại", nên số validation và `params.episodes` sai.
            raise StudioInvalidError(
                f"lọc episode / giữ lại validation hiện chỉ hỗ trợ LeRobot và GR00T "
                f"(model '{model_type}' dùng runner '{subset_runner}')"
            )
        if validation_dataset_id:
            built_params["validation"] = self._validation_dataset(validation_dataset_id, dataset_id)
        elif validation_holdout:
            # Giữ lại trên đúng các episode sẽ train: cả dataset, hoặc các episode khớp bộ lọc DR (spec 008), để val loss
            # đo trên cùng phân bố với phần train.
            if episodes is None:
                with self.paths.session() as con:
                    n = (one(con, "SELECT episodes FROM dataset WHERE id=?", (dataset_id,)) or {}).get("episodes") or 0
                pool = list(range(int(n)))
            else:
                pool = sorted(episodes)
            held = [pool[i] for i in holdout_episodes(len(pool), validation_holdout)]
            if not held:
                raise StudioInvalidError(f"chỉ có {len(pool)} episode để train: quá ít để giữ lại một phần làm validation")
            episodes = [e for e in pool if e not in set(held)]
            built_params["validation"] = {
                "id": dataset_id, "path": built_params["dataset_path"], "holdout": validation_holdout, "episodes": held
            }
        elif episodes is None and built_params.get("runner") == "groot_native":
            holdout_every = int((built_params.get("hyperparams") or {}).get("holdout_every") or 0)
            if holdout_every >= 2:
                with self.paths.session() as con:
                    n = int((one(con, "SELECT episodes FROM dataset WHERE id=?", (dataset_id,)) or {}).get("episodes") or 0)
                held = [i for i in range(n) if i % holdout_every == holdout_every - 1]
                if held:
                    episodes = [i for i in range(n) if i % holdout_every != holdout_every - 1]
                    if not episodes:
                        raise StudioInvalidError(f"chỉ có {n} episode để train: quá ít cho holdout_every={holdout_every}")
        if episodes is not None:  # chỉ các episode khớp bộ lọc DR (spec 008) / còn lại sau khi giữ lại validation
            runner = built_params.get("runner", "lerobot")
            if runner == "lerobot":
                cmd = [*cmd, f"--dataset.episodes=[{','.join(map(str, episodes))}]"]
            elif runner == "groot_native" and explicit_subset:
                cmd = self._inject_groot_episodes(cmd, episodes)
            built_params["episodes"] = episodes
            # stats chuẩn hóa chỉ từ các episode này: policy đọc dataset root riêng của run (dựng khi job chạy);
            # Colab nhận stats qua claim và tự dựng thư mục tương tự
            built_params["normalization"] = TRAIN_EPISODES_NORM
            if target == "local":
                cmd = self._with_train_root(cmd, run_name, built_params)
        if filtered_root and episodes is None:
            cmd = self._with_train_root(cmd, run_name, built_params)
        if target != "local":
            built_params["target"] = target
        extra_params = dict(extra_params or {})
        ps = extra_params.get("phase_sampling")
        if isinstance(ps, dict) and ps.get("enabled"):  # spec 009 US2: lấy mẫu theo khâu
            cmd, extra_params["phase_sampling"] = self._with_phase_plan(
                cmd, model_type, run_name, int(built_params["batch_size"]), ps
            )
        built_params.update({key: value for key, value in extra_params.items() if key not in {
            'inputs', 'root_sensors', 'generators', 'unknown_inputs', 'extra_dim', 'sources', 'filtered_train_root',
        }})
        with self.paths.session() as con:
            dup = one(
                con,
                "SELECT id FROM job WHERE type='train' AND status IN ('queued','running') AND "
                "json_extract(params, '$.run')=?",
                (run_name,),
            )
        if dup:
            raise StudioConflictError(f"đã có job train '{run_name}' đang chờ/chạy (#{dup['id']})")
        return self.submit("train", run_name, cmd, built_params)

    def preview_train(
        self,
        dataset_id: str,
        model_type: str = "act",
        steps: int | None = None,
        batch_size: int | None = None,
        run_name: str = "preview_run",
        mode_id: str | None = None,
        modules: dict[str, bool] | None = None,
        params: dict[str, Any] | None = None,
        gpu_id: str | None = None,
        init_model_id: str | None = None,
        target: str = "runner",
        inputs: list[str] | None = None,
    ) -> dict[str, Any]:
        """Xem trước lệnh, ước lượng VRAM, tham số đã giải và cảnh báo trước khi gửi job train."""
        try:
            cmd, params_out, warnings = self.presets.build_train(
                dataset_id, model_type, steps, batch_size, run_name or "preview_run",
                mode_id=mode_id, modules=modules, extra_params=params, gpu_id=gpu_id,
                init_model_id=init_model_id, target=target, preview=True,
                **({"inputs": inputs} if inputs is not None else {}),
            )
        except ValueError as exc:
            raise StudioInvalidError(str(exc)) from exc
        gpu_prefix = f"CUDA_VISIBLE_DEVICES={params_out['gpu_id']} " if params_out.get("gpu_id") else ""
        return {
            "cmd": cmd,
            "cmd_str": gpu_prefix + " ".join(map(str, cmd)),
            "params": params_out,
            "warnings": warnings,
        }

    def submit_export_bundle(
        self,
        *,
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
    ) -> tuple[int, str]:
        try:
            cmd, params = self.presets.build_export_bundle(
                model_id=model_id, bundle_id=bundle_id, version=version, robot_id=robot_id,
                sim_namespace=sim_namespace, exec_steps=exec_steps, cameras=cameras,
                dataset_id=dataset_id, gpu_id=gpu_id, overwrite=overwrite,
            )
        except ValueError as exc:
            raise StudioInvalidError(str(exc)) from exc
        jname = f"export_{params['bundle_file'][:-4]}"
        return self.submit("export_bundle", jname, cmd, params, gpu=True), params["bundle_file"]

    def submit_prepare_groot(self, dataset_id: str) -> int:
        try:
            cmd, params = self.presets.build_prepare_groot(dataset_id)
        except ValueError as exc:
            raise StudioInvalidError(str(exc)) from exc
        name = f"prepare_groot_{dataset_id}"
        return self.submit("prepare_groot", name, cmd, params, gpu=False)

    def install_groot_weights(self, archive: str, component: str) -> None:
        install_groot_weights(Path(archive), self.paths.models, self.presets.hf_home, component)

    def append_groot_weights(self, part: str, component: str, upload_id: str, offset: int, total: int) -> int:
        return append_groot_weights(Path(part), self.paths.models, self.presets.hf_home, component, upload_id, offset, total)

    def submit_resume(self, jid: int, batch_size: int | None = None, steps: int | None = None) -> tuple[int, dict[str, Any]]:
        try:
            cmd, params = self.presets.build_resume(jid, batch_size=batch_size, steps=steps)
        except ValueError as exc:
            raise StudioInvalidError(str(exc)) from exc
        run_name = params["run"]
        with self.paths.session() as con:
            dup = one(
                con,
                "SELECT id FROM job WHERE type='train' AND status IN ('queued','running') AND "
                "json_extract(params, '$.run')=?",
                (run_name,),
            )
        if dup:
            raise StudioConflictError(f"đã có job train '{run_name}' đang chờ/chạy (#{dup['id']})")
        return self.submit("train", run_name, cmd, params), params

    def train_root_path(self, run_name: str, *, filtered: bool = False) -> Path:
        """`<data_root>/cache/train_roots/<run>/`: dataset root tạm của run (meta/ riêng với stats.json của episode train,
        dữ liệu là link tới dataset gốc). Không đặt trong `outputs/`: chỉ mục coi mọi thư mục ở đó là một run."""
        if filtered and os.name == "nt":
            import tempfile

            # Junctions require an NTFS destination, even when the dataset lives on exFAT.
            scope = hashlib.sha256(str(self.paths.require_root()).encode()).hexdigest()[:16]
            return Path(tempfile.gettempdir()) / "studio-train-inputs" / scope / run_name
        return self.paths.require_root() / "cache" / "train_roots" / run_name

    def train_stats_path(self, run_name: str) -> Path:
        """`outputs/<run>.train_stats.json`: bản ghi lâu dài stats chuẩn hóa run đã dùng (đối chiếu với checkpoint)."""
        return record_path(self.paths.outputs, run_name)

    @staticmethod
    def _inject_groot_episodes(cmd: list[str], episodes: list[int]) -> list[str]:
        """Thay `--studio-holdout-every=...` bằng danh sách `--studio-episodes=...` cho wrapper GR00T."""
        cleaned = [a for a in cmd if not a.startswith("--studio-holdout-every=")]
        ep_arg = f"--studio-episodes={','.join(map(str, episodes))}"
        if "--output-dir" in cleaned:
            idx = cleaned.index("--output-dir")
            return [*cleaned[:idx], ep_arg, *cleaned[idx:]]
        return [*cleaned, ep_arg]

    def _with_train_root(self, cmd: list[str], run_name: str, params: dict[str, Any] | None = None) -> list[str]:
        """Đổi cờ đường dẫn dataset sang dataset root tạm của run cho LeRobot, GR00T, OpenPI (pi0/pi05) và Xiaomi/external."""
        dest = self.train_root_path(run_name, filtered=bool((params or {}).get("filtered_train_root")))
        runner = (params or {}).get("runner", "lerobot")
        if runner == "lerobot":
            flag = "--dataset.root="
            if sum(c.startswith(flag) for c in cmd) != 1:
                raise StudioInvalidError("stats chuẩn hóa theo episode train: lệnh train không có đúng một --dataset.root")
            return [f"{flag}{dest}" if c.startswith(flag) else c for c in cmd]
        if runner == "openpi_native":
            flag = "--data.repo-id="
            if sum(c.startswith(flag) for c in cmd) != 1:
                raise StudioInvalidError("stats chuẩn hóa theo episode train: lệnh OpenPI không có đúng một --data.repo-id")
            return [f"{flag}{dest}" if c.startswith(flag) else c for c in cmd]
        if runner == "groot_native":
            out = list(cmd)
            indices = [i for i, c in enumerate(out) if c == "--dataset-path" and i + 1 < len(out)]
            if len(indices) != 1:
                raise StudioInvalidError("stats chuẩn hóa theo episode train: lệnh GR00T không có đúng một --dataset-path")
            idx = indices[0]
            old_prepared = out[idx + 1]
            out[idx + 1] = linux_path(dest)
            out.insert(idx, f"--studio-prepared-source={old_prepared}")
            return out
        # Xiaomi XR-0 (tools/train.py) hoặc external_cmd (--data_path=...)
        xr0_prefix = "data.params.train_datasets.train_path="
        if any(c.startswith(xr0_prefix) for c in cmd):
            return [
                f"{xr0_prefix}[{json.dumps(str(dest / 'data/json'))}]" if c.startswith(xr0_prefix) else c
                for c in cmd
            ]
        if params and params.get("dataset_path"):
            src = str(catalog_root := (self.paths.require_root() / str(params["dataset_path"])).resolve())
            src_raw = str(self.paths.require_root() / str(params["dataset_path"]))
            replaced = []
            hits = 0
            for c in cmd:
                if "=" in c and c.split("=", 1)[1] in (src, src_raw):
                    k = c.split("=", 1)[0]
                    replaced.append(f"{k}={dest}")
                    hits += 1
                else:
                    replaced.append(c)
            if hits == 1:
                _ = catalog_root
                return replaced
        raise StudioInvalidError("stats chuẩn hóa theo episode train: không nhận diện được cờ đường dẫn dataset trong lệnh train")

    def _prepare_train_root(self, params: dict[str, Any], log: Path) -> str | None:
        """Dựng dataset root của run và ghi bản ghi stats; trả câu lỗi (None = xong). Không có stats từng episode thì
        không train (thà dừng còn hơn train với stats gồm cả episode validation)."""
        run, episodes = str(params["run"]), params.get("episodes") or []
        src = self.paths.require_root() / str(params["dataset_path"])
        try:
            stats = stats_json(src, episodes) if episodes else read_json(src / "meta/stats.json")
            if stats is None:
                raise ValueError(f"{src}: thiếu meta/stats.json")
            if episodes:
                self.paths.outputs.mkdir(parents=True, exist_ok=True)
                write_record(self.train_stats_path(run), str(params.get("dataset")), episodes, stats)
            if params.get("runner") == "groot_native":
                from src.services.training_inputs import prepared_dataset_id

                prepared = dataset_directory(
                    self.presets.groot_datasets_root(), prepared_dataset_id(str(params["dataset"]), params.get("inputs"))
                )
                if not params.get("inputs") and (prepared / "meta" / "modality.json").is_file():
                    prepare_train_root(prepared, episodes, self.train_root_path(run), stats)
            else:
                prepare_train_root(src, episodes, self.train_root_path(run, filtered=bool(params.get("filtered_train_root"))),
                                   stats, inputs=params.get("inputs"))
        except (OSError, ValueError) as exc:
            msg = f"không dựng được stats chuẩn hóa từ {len(episodes)} episode train: {exc}"
            self._append(log, f"[studio] {msg}\n".encode())
            return msg
        self._append(log, f"[studio] stats chuẩn hóa từ {len(episodes)} episode train: "
                          f"{self.train_root_path(run)}\n".encode())
        return None

    def phase_plan_path(self, run_name: str) -> Path:
        """`outputs/<run>.phase_plan.json`: cạnh thư mục run, không ở trong (lerobot từ chối output_dir đã có)."""
        return self.paths.outputs / f"{run_name}.phase_plan.json"

    def _with_phase_plan(self, cmd: list[str], model_type: str, run_name: str, batch_size: int,
                         ps: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
        """Ghi kế hoạch lấy mẫu (data-model "PhaseSamplingConfig", gồm trọng số từng episode) rồi đổi lệnh: lerobot chạy
        qua `scripts/phase_train.py --phase-plan=<file>` (cùng mọi cờ); TurboVLA nhận `--phase-plan` trên script riêng.
        Job chỉ giữ bản gọn (không có trọng số từng episode)."""
        plan_file = self.phase_plan_path(run_name)
        plan_file.parent.mkdir(parents=True, exist_ok=True)
        plan = {**ps, "batch_size": batch_size}
        plan_file.write_text(json.dumps(plan), encoding="utf-8")
        flag = f"--phase-plan={plan_file}"
        if model_type == "turbovla":
            cmd = [*cmd, flag]
        else:
            n = len(TRAIN_MODULE)
            if cmd[1:1 + n] != TRAIN_MODULE:
                raise StudioInvalidError("lấy mẫu theo khâu: không nhận ra lệnh train lerobot")
            cmd = [cmd[0], str(self.scripts_dir / PHASE_TRAIN_SCRIPT), flag, *cmd[1 + n:]]
        slim = {k: v for k, v in plan.items() if k != "episodes"}
        slim["plan_file"] = plan_file.relative_to(self.paths.require_root()).as_posix() \
            if plan_file.is_relative_to(self.paths.require_root()) else str(plan_file)
        return cmd, slim

    def chunk_size_for(self, model_type: str | None, init_model_id: str | None = None) -> int:
        """Số action mỗi lần dự đoán của policy (lead-in của lấy mẫu theo khâu, research R6): `chunk_size` trong
        `config.json` của checkpoint cha khi train tiếp; không thì mặc định của loại model."""
        if init_model_id:
            with self.paths.session() as con:
                m = one(con, "SELECT path FROM model WHERE id=?", (init_model_id,))
            if m and m.get("path"):
                try:
                    cfg = json.loads((self.paths.require_root() / m["path"] / "config.json").read_text(encoding="utf-8"))
                    if cfg.get("chunk_size"):
                        return int(cfg["chunk_size"])
                except (OSError, ValueError):
                    pass
        return CHUNK_DEFAULTS.get((model_type or "act").lower(), CHUNK_DEFAULTS["act"])

    def _validation_dataset(self, val_id: str, train_id: str) -> dict[str, Any]:
        """Bộ validation phải có trong chỉ mục, có dữ liệu trên máy, khác bộ train, gắn nhãn validation (ADR-015), cùng robot
        và số chiều với bộ train. Trả id + đường dẫn để job `validate` dùng."""
        if val_id == train_id:
            raise StudioInvalidError("bộ validation phải khác bộ huấn luyện")
        with self.paths.session() as con:
            val = one(con, "SELECT * FROM dataset WHERE id=?", (val_id,))
            train = one(con, "SELECT * FROM dataset WHERE id=?", (train_id,))
        if not val:
            raise StudioInvalidError(f"bộ validation '{val_id}' không tồn tại")
        split = (read_origin(self.paths.require_root() / val["path"]) or {}).get("split")  # `meta/studio.json`, ADR-015
        if split != "validation":
            raise StudioInvalidError(f"'{val_id}' không phải bộ validation (split = {split or 'chưa gắn'})")
        same = ("robot_id", "state_dim", "action_dim")
        if train and tuple(val.get(k) for k in same) != tuple(train.get(k) for k in same):
            raise StudioInvalidError(f"bộ validation '{val_id}' khác robot hoặc số chiều với bộ huấn luyện '{train_id}'")
        if not (self.paths.require_root() / val["path"] / "data").exists():
            raise StudioInvalidError(f"bộ validation '{val_id}' trên máy này chỉ có metadata, không chấm được")
        return {"id": val_id, "path": val["path"]}

    def _queue_validation(self, params: dict[str, Any]) -> None:
        """Train xong (có checkpoint): xếp job GPU `validate` chấm mọi checkpoint của run trên bộ validation đã chọn."""
        val = params.get("validation") or {}
        script = self.scripts_dir / "score_validation.py"
        if not val or not script.is_file() or self.paths.train_python is None:
            return
        root = self.paths.require_root()
        run = params["run"]
        result = f"results/validation/{run}.json"
        cmd = [str(self.paths.train_python), "-u", str(script), "--run-dir", str(self.paths.outputs / run),
               "--dataset-root", str(root / val["path"]), "--repo-id", f"local/{val['id']}", "--out", str(root / result)]
        if val.get("episodes"):
            cmd += ["--episodes", ",".join(map(str, val["episodes"]))]
        label = f"{val['id']} (giữ lại {val['holdout']:.0%})" if val.get("holdout") else val["id"]
        self.submit("validate", f"{run} · {label}", cmd, {"run": run, "validation": val["id"], "result": result,
                                                          **({"holdout": val["holdout"]} if val.get("holdout") else {})})

    def check_dataset_data(self, dataset_id: str) -> None:
        """Kiểm dữ liệu trước train, theo Khoa (UI flow v5, spec FR-007b): dataset thiếu thống kê chuẩn hóa → 400, không ghi
        job. Chạy trước mọi kiểm khác như bản của Khoa. Dataset không có trong chỉ mục: để `build_train` trả lỗi như bản cũ.
        """
        with self.paths.session() as con:
            ds = one(con, "SELECT id, stats FROM dataset WHERE id=?", (dataset_id,))
        if ds is None:
            return
        check = check_dataset(ds["id"], jload(ds["stats"]))
        if check.status == "fail":
            raise StudioInvalidError(
                f"Không chạy huấn luyện: kiểm tra dữ liệu không đạt. {check.reason}. Bước nên làm: {check.next_step}"
            )

    # Hạn mức của người dùng phổ thông (ADR-027): main gắn hàm (actor, params, loại job) -> None, raise QuotaExceededError.
    quota_check: Callable[[str | None, dict[str, Any], str], None] | None = None

    @staticmethod
    def self_hosted(params: dict[str, Any], own_runners: set[str]) -> bool:
        """Job chạy (hoặc được gửi tới) máy của chính người dùng: runner riêng của họ hay Colab của họ. Như runner self-hosted
        của GitHub / GitLab: không tính vào hạn mức GPU của lab."""
        if params.get("target") == "colab":
            return True
        rid = params.get("assigned_runner_id") or params.get("runner_id")
        return bool(rid) and str(rid) in own_runners

    def gpu_usage(self, actor: str, since: str, own_runners: set[str] | None = None,
                  now: datetime | None = None) -> tuple[float, int]:
        """(GPU-giờ đã dùng trên máy của lab từ `since`, số job GPU đang xếp / chạy trên máy của lab) của người bấm `actor`
        (lưu trong params._trace). Job self-hosted (runner riêng, Colab của họ) không tính. Giờ của job đang chạy tính tới
        bây giờ; job chưa chạy chưa tính."""
        own = own_runners or set()
        now = now or datetime.now()
        hours, active = 0.0, 0
        with self.paths.session() as con:
            rows = con.execute("SELECT status, params, started, ended FROM job WHERE gpu=1 AND created>=?", (since,)).fetchall()
        for r in rows:
            p = jload(r["params"], {}) or {}
            if str((p.get("_trace") or {}).get("actor") or "").lower() != actor.lower():
                continue
            if self.self_hosted(p, own):
                continue
            if r["status"] in ("queued", "running"):
                active += 1
            if r["started"]:
                try:
                    t0 = datetime.fromisoformat(str(r["started"]))
                    t1 = datetime.fromisoformat(str(r["ended"])) if r["ended"] else now
                    hours += max(0.0, (t1 - t0).total_seconds() / 3600)
                except ValueError:
                    continue
        return round(hours, 3), active

    def submit(self, jtype: str, name: str, cmd: list[str], params: dict[str, Any], gpu: bool = True) -> int:
        # Worker phải chạy (và DB cũ phải được nhận, FR-008a) trước khi ghi job, kể cả khi DB có sau lúc app khởi động.
        self.ensure_started()
        ctx = trace.current()
        if gpu and self.quota_check is not None:
            self.quota_check(ctx["actor"], params, jtype)
        if ctx["request_id"] or ctx["actor"]:  # để lần từ cú bấm tới job (spec 006); params là JSON nên không đổi schema
            params = {**params, "_trace": ctx}
        with self.paths.session() as con:
            con.execute("BEGIN IMMEDIATE")
            if jtype in ("train", "prepare_groot", "export_bundle"):
                active = con.execute(
                    "SELECT id FROM job WHERE type=? AND name=? AND status IN ('queued','running') LIMIT 1",
                    (jtype, name),
                ).fetchone()
                if active:
                    raise StudioConflictError(f"Job {name!r} already queued or running (#{active[0]})")
            if gpu and self.max_gpu_jobs is not None:
                active = con.execute(
                    "SELECT COUNT(*) FROM job WHERE gpu=1 AND status IN ('queued', 'running')"
                ).fetchone()[0]
                if active >= self.max_gpu_jobs:
                    raise StudioConflictError(
                        f"Bản demo chỉ cho phép tối đa {self.max_gpu_jobs} job GPU đang chạy hoặc chờ trong hàng đợi"
                    )
            cur = con.execute(
                "INSERT INTO job (type, name, status, command, params, gpu, created) VALUES (?,?,?,?,?,?,?)",
                (jtype, name, "queued", jdump(cmd), jdump(params), int(gpu), now()),
            )
            jid = cur.lastrowid
        self._emit({"id": jid, "type": jtype, "name": name, "params": params}, "queued")
        self._notify_workers()
        return jid

    def _emit(self, job: dict[str, Any], event: str, detail: dict[str, Any] | None = None) -> None:
        if self.on_event is None:
            return
        params = job["params"] if isinstance(job.get("params"), dict) else jload(job.get("params"), {})
        try:
            self.on_event({**job, "trace": (params or {}).get("_trace")}, event, detail)
        except Exception as exc:  # noqa: BLE001 - nhật ký hỏng không được làm dừng worker
            print(f"[studio] không ghi được nhật ký job {job.get('id')}: {exc}")

    def _emit_by_id(self, job_id: int, event: str, detail: dict[str, Any] | None = None) -> None:
        if self.on_event is None:
            return
        with self.paths.session() as con:
            j = one(con, "SELECT id, type, name, params FROM job WHERE id=?", (job_id,))
        if j:
            self._emit(j, event, detail)

    def cancel_requested(self, job_id: int | None) -> bool:
        """Job đang chạy trên runner có bị bấm Hủy không (runner hỏi qua heartbeat, ADR-025)."""
        if job_id is None:
            return False
        with self._lock:
            return job_id in self._cancel

    def cancel(self, job_id: int) -> str | None:
        with self.paths.session() as con:
            j = one(con, "SELECT status, type, params FROM job WHERE id=?", (job_id,))
            if not j:
                return None
            queued = j["status"] == "queued"
            if queued:
                con.execute("UPDATE job SET status='cancelled', ended=? WHERE id=?", (now(), job_id))
        if queued:
            self._emit_by_id(job_id, "finished", {"status": "cancelled", "while": "queued"})
            return "cancelled"
        if j["status"] == "running":
            jparams = jload(j.get("params"), {})
            is_wsl_groot = sys.platform == "win32" and (
                j.get("type") == "prepare_groot" or jparams.get("model") in ("groot", "groot_prepare")
            )
            with self._lock:
                self._cancel.add(job_id)
                p = self._procs.get(job_id)
            if is_wsl_groot:
                run_unit = jparams.get("run") or jparams.get("dataset")
                if run_unit:
                    threading.Thread(
                        target=cancel_wsl, args=(str(run_unit),), daemon=True, name=f"wsl-stop-{job_id}"
                    ).start()
                return "saving_and_stopping"
            if p and p.poll() is None:
                stop_process_tree(p)
            return "cancelling"
        return j["status"]

    # ---------------------------------------------------------------- worker
    def _run(self, job: dict[str, Any]) -> None:
        jid = job["id"]
        cmd = jload(job["command"])
        params = jload(job["params"], {})
        target_gpu = params.get("gpu_id")
        selected = job.get("selected_gpu")
        if selected:
            cuda_devices = selected.get("uuid") or str(selected["index"])
        elif target_gpu is not None and str(target_gpu) != "":
            cuda_devices = str(target_gpu)
        elif params.get("selected_gpu") is not None and str(params.get("selected_gpu")) != "":
            cuda_devices = str(params["selected_gpu"])
        else:
            cuda_devices = None
        root = self.paths.require_root()
        self.job_logs.mkdir(parents=True, exist_ok=True)
        log = self.job_logs / f"job_{jid}.log"
        if job["gpu"] and not selected:
            use_per_gpu = self.gpu_probe is gpu_free_gib and bool(target_gpu)
            free = gpu_free_gib_for(str(target_gpu)) if use_per_gpu else self.gpu_probe()
            need = self.launch.gpu_min_free_gib
            if free is not None and free < need:
                gpu_label = f"GPU #{target_gpu}" if use_per_gpu else "GPU"
                log.write_text(
                    f"[studio] {gpu_label} chỉ còn {free:.1f} GiB trống (cần ≥ {need:g}): có tiến trình khác đang dùng GPU. "
                    "Không chạy.\n",
                    encoding="utf-8",
                )
                self._finish(job, 3, "failed", None)
                return
        env = self.hf_env()
        if cuda_devices:
            env["CUDA_VISIBLE_DEVICES"] = str(cuda_devices)
        extra = None
        if job["type"] == "train" and params.get("inputs"):
            self.paths.outputs.mkdir(parents=True, exist_ok=True)
            lineage = {key: params[key] for key in LINEAGE_FIELDS}
            path = self.paths.outputs / f"{params['run']}.studio_inputs.json"
            tmp = path.with_suffix(f".{jid}.tmp")
            tmp.write_text(json.dumps(lineage), encoding="utf-8")
            tmp.replace(path)
        if job["type"] == "train" and (params.get("normalization") == TRAIN_EPISODES_NORM or params.get("filtered_train_root")):
            error = self._prepare_train_root(params, log)
            if error:
                self._finish(job, 1, "failed", None, {"error": error})
                return
        if job["type"] == "train" and params.get("runner", "lerobot") == "lerobot" and needs_preflight(self.preflight, int(params.get("steps", 0))):
            outcome, extra, code = self._run_preflight(job, cmd, root, log, params, env)
            if outcome == "cancelled":
                with self._lock:
                    self._cancel.discard(jid)
                self._finish(job, code, "cancelled", None)
                return
            if outcome != "ok":  # vượt ngân sách / quá giờ / lỗi: không train thật, không tóm tắt
                self._finish(job, code, "failed", None, extra)
                return
            with self._lock:  # lệnh hủy đến đúng lúc chuyển giai đoạn: không khởi động train thật
                if jid in self._cancel:
                    self._cancel.discard(jid)
                    self._finish(job, code, "cancelled", None)
                    return
        t0 = time.time()  # sau chạy thử: `wall_hours` của tóm tắt chỉ tính train thật (so được với ước lượng)
        with open(log, "ab") as lf:
            lf.write(f"[studio] {now()} job {jid} start: {' '.join(map(str, cmd))}\n".encode())
            tr = params.get("_trace") or {}
            if selected:
                lf.write(f"[studio] GPU #{selected['index']} ({selected['free_gib']:.1f} GiB VRAM trống)\n".encode())
            if tr.get("request_id"):
                lf.write(f"[studio] request {tr['request_id']} by {tr.get('actor') or '?'}\n".encode())
                env["STUDIO_REQUEST_ID"] = str(tr["request_id"])
            lf.flush()
            self._emit(job, "started")
            p = self.launcher(cmd, root, env, lf)
            self._register(jid, p, log, root)
            self._stop_if_cancelled(jid, p)
            limit = self.max_gpu_seconds if job["gpu"] else None
            try:
                code = p.wait(timeout=limit)
                over = False
            except subprocess.TimeoutExpired:
                over = True
                stop_process_tree(p)
                code = p.wait()
                lf.write(f"[studio] {now()} {time_limit_message(limit)}\n".encode())
        with self._lock:
            self._procs.pop(jid, None)
            was_cancelled = jid in self._cancel
            self._cancel.discard(jid)
        if over and not was_cancelled:
            extra = {**(extra or {}), "error": time_limit_message(limit), "stage": "time_limit"}
            self._finish(job, code, "failed", time.time() - t0, extra)
            return
        status = "cancelled" if was_cancelled else ("succeeded" if code == 0 else "failed")
        self._finish(job, code, status, time.time() - t0, extra)

    def _register(self, jid: int, p: subprocess.Popen, log: Path, root: Path) -> None:
        """Ghi tiến trình đang chạy của job (chạy thử hoặc train thật) để `cancel()` dừng được; job → `running`.
        `started` giữ thời điểm bắt đầu đầu tiên (lúc chạy thử nếu có)."""
        with self._lock:
            self._procs[jid] = p
        with self.paths.session() as con:
            con.execute(
                "UPDATE job SET status='running', pid=?, started=COALESCE(started, ?), log=? WHERE id=?",
                (p.pid, now(), str(log.relative_to(root)).replace("\\", "/"), jid),
            )

    def _stop_if_cancelled(self, jid: int, p: subprocess.Popen) -> None:
        """Lệnh hủy đến trước khi tiến trình được đăng ký (job vừa chuyển `running`) thì `cancel()` chưa thấy nó: dừng."""
        with self._lock:
            cancelled = jid in self._cancel
        if cancelled and p.poll() is None:
            stop_process_tree(p)

    @staticmethod
    def _append(log: Path, data: bytes) -> None:
        with open(log, "ab") as lf:
            lf.write(data)

    def _run_preflight(
        self, job: dict[str, Any], cmd: list[str], root: Path, log: Path, params: dict[str, Any], env: dict[str, str]
    ) -> tuple[str, dict[str, Any] | None, int]:
        """Chạy thử (spec 002, research R2–R8). Trả (kết cục, extra cho `result`, mã thoát); kết cục `ok` / `over` /
        `timeout` / `error` / `cancelled`. Log chạy thử ra file trong thư mục tạm; chép nguyên vào log job khi không train thật (giữ để host phân
        tích), khi đạt chỉ ghi dòng tóm tắt (không lẫn dòng `step:` vào tóm tắt huấn luyện / đường loss)."""
        cfg = self.preflight
        assert cfg is not None
        jid = job["id"]
        tmp = self.job_logs / f"preflight_{jid}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)  # chỉ thư mục cha: lerobot từ chối `--output_dir` đã có
        pf_log = tmp / "preflight.log"
        pcmd = preflight_command(cmd, cfg, tmp / "out", f"preflight_{jid}")
        try:
            self._append(
                log,
                f"[studio] {now()} job {jid} preflight: {cfg.steps} bước (bỏ {cfg.skip} bước đầu) để ước lượng "
                f"GPU-giờ: {' '.join(map(str, pcmd))}\n".encode(),
            )
            t0 = time.time()
            timed_out = False
            with open(pf_log, "wb") as pl:
                p = self.launcher(pcmd, root, env, pl)
                self._register(jid, p, log, root)
                self._stop_if_cancelled(jid, p)
                try:
                    code = p.wait(timeout=cfg.timeout_s)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    stop_process_tree(p)
                    code = p.wait()
            wall = time.time() - t0
            with self._lock:
                self._procs.pop(jid, None)
                cancelled = jid in self._cancel
            text = pf_log.read_bytes()
            if cancelled:
                self._append(log, text)
                return "cancelled", None, code
            if timed_out:
                self._append(log, text)
                self._append(log, f"[studio] preflight: quá {cfg.timeout_s:g} s, đã dừng\n".encode())
                return "timeout", {"error": timeout_message(cfg), "stage": "preflight"}, PREFLIGHT_TIMEOUT_EXIT
            if code != 0:
                self._append(log, text)
                return "error", {"error": error_message(code), "stage": "preflight"}, code
            est = estimate(text, cfg, int(params["steps"]), wall)
            extra = {"preflight": est.as_result(cfg, wall)}
            if est.over(cfg):
                self._append(log, text)
                self._append(log, (summary_line(est, cfg) + "\n").encode())
                extra["error"] = over_budget_message(est, cfg, int(params["steps"]), int(params["batch_size"]))
                return "over", extra, OVER_BUDGET_EXIT
            self._append(log, (summary_line(est, cfg) + "\n").encode())
            return "ok", extra, 0
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def _finish(
        self, job: dict[str, Any], code: int, status: str, seconds: float | None, extra: dict[str, Any] | None = None
    ) -> None:
        """`seconds=None`: không có train thật (GPU bận, chạy thử chặn / lỗi / hủy) nên không ghi tóm tắt huấn luyện.
        `extra` (chạy thử: `preflight`, `error`, `stage`) gộp vào `result`."""
        jid = job["id"]
        params = jload(job["params"], {})
        if job["type"] == "train" and (params.get("normalization") == TRAIN_EPISODES_NORM or params.get("filtered_train_root")) and params.get("run"):
            try:  # dataset root của run chỉ cần lúc train; stats còn trong checkpoint và outputs/<run>.train_stats.json
                remove_train_root(self.train_root_path(str(params["run"]), filtered=bool(params.get("filtered_train_root"))))
            except OSError as exc:
                self._append(self.job_logs / f"job_{jid}.log", f"[studio] không xóa được thư mục tạm: {exc}\n".encode())
        summary = None
        if job["type"] == "train" and status in ("succeeded", "failed", "cancelled") and seconds is not None:
            summary = self._write_train_summary(job, params, code, seconds)
            if status == "succeeded" and summary.get("checkpoints") and params.get("runner", "lerobot") == "lerobot":
                self._queue_validation(params)
        timed_out = bool(extra) and extra.get("stage") == "time_limit"  # vẫn ghi kết quả dở dang của job
        if job["type"] == "eval" and (extra is None or timed_out):
            extra = {**(self._eval_result(params) or {}), **(extra or {})}
        if job["type"] in FLOW_TYPES and (extra is None or timed_out):
            extra = {**(self._flow_result(job["type"], params) or {}), **(extra or {})}
        if job["type"] in ("generate", "combine") and status == "succeeded":
            self._mark_origin(jid, params)
        if job["type"] == "export_bundle":
            log_path = self.job_logs / f"job_{jid}.log"
            name = params["bundle_file"]
            bundle = self.presets.bundles / name
            staging = self.presets.bundles / params["staging_name"] if params.get("staging_name") else None
            if status == "succeeded":
                try:
                    source = staging or bundle
                    summary = {"bundle": name, "size_bytes": source.stat().st_size,
                               "download_url": f"/api/bundles/{name}/download", "wall_seconds": round(seconds or 0, 1)}
                    if staging:
                        with staging.open("rb") as archive:
                            summary["sha256"] = hashlib.file_digest(archive, "sha256").hexdigest()
                        if params.get("overwrite"):
                            staging.replace(bundle)
                        else:
                            os.link(staging, bundle)
                except OSError as exc:
                    status, code, summary = "failed", 1, None
                    extra = {"error": f"Cannot publish exported bundle: {exc}"}
            elif code != 0:
                err_hint = _last_error_line(log_path)
                if err_hint:
                    extra = {**(extra or {}), "error_hint": err_hint}
            if staging:
                staging.unlink(missing_ok=True)
        result = {**(summary or {}), **(extra or {})} or None
        with self.paths.session() as con:
            con.execute(
                "UPDATE job SET status=?, exit_code=?, ended=?, result=? WHERE id=?",
                (status, code, now(), jdump(result) if result else None, jid),
            )
        self._notify_workers()
        self._emit(job, "finished", {"status": status, "exit_code": code, "result": result})
        if job["type"] == "train" or job["type"] in FLOW_TYPES:  # dataset / kết quả mới hiện ngay ở app (spec 005)
            with self._reindex_lock:
                try:
                    self.index.reindex()
                except Exception:
                    logging.getLogger(__name__).warning("Post-job reindex failed for job #%s", jid, exc_info=True)

    def _mark_origin(self, jid: int, params: dict[str, Any]) -> None:
        """Dataset vừa sinh ghi tác vụ + split + dải seed vào `meta/studio.json` (ADR-015), trước khi chỉ mục đọc lại."""
        ds = self.paths.require_root() / str(params.get("result", ""))
        if not params.get("result") or not (ds / "meta" / "info.json").is_file():
            return  # convert không ra dataset: không có gì để gắn nhãn
        try:
            write_origin(ds, task_id=str(params.get("task_id", "")), split=str(params.get("seed_range", "train")),
                         randomize=bool(params.get("randomize")), job_id=jid,
                         source=str(params.get("origin_source", "generate")))
        except (OSError, ValueError) as exc:  # không chặn kết quả job vì nhãn; ghi lại để biết vì sao thiếu
            self._append(self.job_logs / f"job_{jid}.log", f"[studio] không ghi được meta/studio.json: {exc}\n".encode())

    def _flow_result(self, jtype: str, params: dict[str, Any]) -> dict[str, Any] | None:
        """Job của spec 005: tóm tắt ngắn cho màn Jobs; số chi tiết nằm trong file kết quả (chỉ mục đọc)."""
        root = self.paths.require_root()
        if jtype == "generate":
            raw = root / "datasets" / "raw" / str(params.get("dataset", ""))
            return {"result": params.get("result"), "episodes": len(list(raw.glob("episode_*.npz"))) if raw.is_dir()
                    else 0, "episodes_planned": params.get("episodes")}
        if jtype in ("shelfbench", "shelfeval"):  # shelf picking: số kịch bản đã sinh / đã chạy
            f = root / str(params.get("result", ""))
            if jtype == "shelfbench":
                try:
                    n = len(json.loads(f.read_text(encoding="utf-8")).get("scenarios", []))
                except (OSError, ValueError):
                    n = 0
            else:
                n = sum(1 for _ in f.open(encoding="utf-8")) if f.is_file() else 0
            return {"result": params.get("result"), "scenarios": n, "final": bool(params.get("final"))}
        if jtype == "combine":
            try:
                info = json.loads((root / params["result"] / "meta" / "info.json").read_text(encoding="utf-8"))
            except (OSError, ValueError, KeyError):
                return {"result": params.get("result"), "episodes": 0}
            return {"result": params.get("result"), "episodes": info.get("total_episodes"),
                    "item_code": bool(params.get("item_code"))}
        if jtype == "deploy_build":
            try:
                r = json.loads((root / params["result"]).read_text(encoding="utf-8"))
            except (OSError, ValueError, KeyError):
                return {"result": params.get("result"), "status": None}
            return {"result": params.get("result"), "status": r.get("status"), "seconds": r.get("seconds")}
        if jtype == "validate":
            try:
                r = json.loads((root / params["result"]).read_text(encoding="utf-8"))
            except (OSError, ValueError, KeyError):
                return {"result": params.get("result"), "complete": False}
            return {"result": params.get("result"), "validation": params.get("validation"), "best": r.get("best"),
                    "scored": len(r.get("scores") or []), "complete": bool(r.get("complete"))}
        if jtype == "simtest":
            try:
                r = json.loads((root / params["result"]).read_text(encoding="utf-8"))
            except (OSError, ValueError, KeyError):
                return {"result": params.get("result"), "complete": False}
            return {"result": params.get("result"), "n_success": r.get("n_success"), "n_episodes": r.get("n_episodes"),
                    "wilson95": r.get("wilson95"), "complete": bool(r.get("complete")),
                    "stopped_early": bool(r.get("stopped_early"))}
        status = None
        try:
            status = json.loads((root / params["status"]).read_text(encoding="utf-8"))
        except (OSError, ValueError, KeyError):
            pass
        return {"result": params.get("result"), "steps": (status or {}).get("steps")}

    def _eval_result(self, params: dict[str, Any]) -> dict[str, Any] | None:
        """Job đánh giá (spec 003): tóm tắt từ `report.json` mà runner ghi (không import module eval vào đây)."""
        try:
            rep = json.loads((self.paths.require_root() / params["report"]).read_text(encoding="utf-8"))
        except (OSError, ValueError, KeyError):
            return {"report": params.get("report"), "complete": False}
        return {"report": params.get("report"), "suites_done": rep.get("suites_done"),
                "suites_total": rep.get("suites_total"), "complete": rep.get("status") == "complete"}

    def _write_train_summary(self, job: dict[str, Any], params: dict[str, Any], code: int, seconds: float) -> dict:
        root = self.paths.require_root()
        run = params["run"]
        log = self.job_logs / f"job_{job['id']}.log"
        by_step: dict[int, dict[str, Any]] = {}
        if log.exists():
            raw = log.read_bytes()[-2_000_000:].decode("utf-8", errors="replace")
            by_step = parse_log_metrics(raw)
        run_dir = self.paths.outputs / run
        for entry in (_latest_trainer_state(run_dir) or {}).get("log_history", []):
            if "step" in entry:
                _merge_hf(by_step.setdefault(int(entry["step"]), {}), entry)
        sorted_steps = sorted(by_step.items())
        pts = [(s, r["loss"]) for s, r in sorted_steps if r.get("loss") is not None]
        mems = [r["mem_gb"] for _, r in sorted_steps if r.get("mem_gb") is not None]
        ckpts = list(checkpoint_paths(run_dir))
        finished = code == 0 and (
            (bool(ckpts) and int(ckpts[-1]) >= params["steps"]) or (bool(pts) and pts[-1][0] >= params["steps"])
        )
        err_hint = _last_error_line(log) if code != 0 else None
        steps_per_s = (
            round(params["steps"] / seconds, 2)
            if finished and seconds > 0
            else (round(pts[-1][0] / seconds, 2) if pts and seconds > 0 else None)
        )
        summary = {
            # giữ nguyên chuỗi của bản cũ: file kết quả của hai bản cùng dạng
            "generated_by": "backend/app/jobs.py (Training Studio)",
            "run": run,
            "model": params["model"],
            "init": params["init"],
            "dataset": f"datasets/lerobot/{params['dataset']}",
            "steps": params["steps"],
            "batch_size": params["batch_size"],
            "mode": params.get("mode") or "studio",
            "exit_code": code,
            "finished": finished,
            "wall_hours": round(seconds / 3600, 3),
            # cùng công thức với scripts/train_pipeline.py của Dũng: số bước / thời gian chạy (gồm cả lúc nạp model, dữ liệu)
            "steps_per_s": steps_per_s,
            "peak_mem_gb_logged": max(mems) if mems else None,
            "last_logged_step": f"{int(pts[-1][0])}" if pts else None,
            "final_loss_mean_last5_logs": round(sum(v for _, v in pts[-5:]) / len(pts[-5:]), 4) if pts else None,
            "loss_first_log": pts[0][1] if pts else None,
            "checkpoints": ckpts,
            "command": " ".join(map(str, jload(job["command"]))),
            "log": str(log.relative_to(root)).replace("\\", "/"),
        }
        if params.get("inputs"):
            metadata = {key: params[key] for key in LINEAGE_FIELDS}
            summary.update(metadata)
            for checkpoint in checkpoint_paths(run_dir).values():
                (checkpoint / "studio_inputs.json").write_text(json.dumps(metadata), encoding="utf-8")
        if err_hint:
            summary["error_hint"] = err_hint
        self.paths.results.mkdir(parents=True, exist_ok=True)
        (self.paths.results / f"train_{run}.json").write_text(
            json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8"
        )
        out = {
            "summary": f"results/train_{run}.json",
            "finished": finished,
            "checkpoints": ckpts,
            "final_loss": summary["final_loss_mean_last5_logs"],
        }
        if err_hint:
            out["error_hint"] = err_hint
        return out

    def _next_job(self, worker_gpu: int | None = None, cpu_only: bool = False) -> dict[str, Any] | None:
        """Giành job chờ phù hợp nhất cho worker hiện tại trong một giao dịch DB (`BEGIN IMMEDIATE` + `WHERE status='queued'`):
        - `cpu_only=True`: chỉ lấy job `gpu=0`, chạy ngay không chờ và không chiếm card GPU nào.
        - `worker_gpu=k`: chỉ lấy job `gpu=1` khi trong DB không có job `running` nào đang giữ GPU `k`, khớp `params.gpu_id`
          nếu có (nhiều card thì chờ tất cả card đó rảnh và đánh dấu tất cả bận), và đủ VRAM trống theo `nvidia-smi`;
          ghi ngay `params.selected_gpu` vào DB trong câu `UPDATE`.
        - `worker_gpu=None, cpu_only=False`: chế độ 1 worker tuần tự (không có GPU hoặc `STUDIO_MAX_PARALLEL_JOBS=1`).
        """
        live_gpus: dict[int, dict[str, Any]] = {}
        if not cpu_only and (self.gpus_probe is not None or self.gpu_probe is gpu_free_gib):
            live_gpus = {int(g["index"]): g for g in self._query_gpus()}

        with self._claim_lock, self.paths.session() as con:
            con.execute("BEGIN IMMEDIATE")
            if cpu_only:
                job = one(
                    con,
                    "SELECT * FROM job WHERE status='queued' AND gpu=0 "
                    "AND COALESCE(json_extract(params, '$.target'), 'local') = 'local' "
                    "ORDER BY id LIMIT 1",
                )
                if job is None:
                    return None
                won = con.execute(
                    "UPDATE job SET status='running', started=COALESCE(started, ?) WHERE id=? AND status='queued'",
                    (now(), job["id"]),
                ).rowcount
                return job if won == 1 else None

            if worker_gpu is not None:
                running_rows = rows(con, "SELECT id, params FROM job WHERE status='running' AND gpu=1")
                busy_gpus: set[int] = set()
                for r in running_rows:
                    busy_gpus |= _assigned_gpus(jload(r["params"], {}))
                if worker_gpu in busy_gpus:
                    return None
                cap = self._configured_max_parallel_jobs()
                if cap is not None and len(running_rows) >= cap:
                    return None
                queued_rows = rows(
                    con,
                    "SELECT * FROM job WHERE status='queued' AND gpu=1 "
                    "AND COALESCE(json_extract(params, '$.target'), 'local') = 'local' "
                    "ORDER BY id",
                )
                for cand in queued_rows:
                    cparams = jload(cand["params"], {})
                    need = max(self.launch.gpu_min_free_gib, float(cparams.get("vram_est_gib") or 0))
                    wanted_list = _parse_gpu_ids(cparams.get("gpu_id"))
                    if wanted_list:
                        wanted = set(wanted_list)
                        if worker_gpu not in wanted:
                            continue
                        if wanted & busy_gpus:
                            continue
                        if live_gpus and any(g not in live_gpus or live_gpus[g]["free_gib"] < need for g in wanted_list):
                            continue
                        assigned_val: int | str = (
                            wanted_list[0] if len(wanted_list) == 1 else ",".join(map(str, wanted_list))
                        )
                        if len(wanted_list) == 1:
                            selected_meta = live_gpus.get(wanted_list[0]) or {
                                "index": wanted_list[0],
                                "free_gib": 0.0,
                                "uuid": None,
                            }
                        else:
                            free_min = min((live_gpus[g]["free_gib"] for g in wanted_list if g in live_gpus), default=0.0)
                            selected_meta = {"index": assigned_val, "free_gib": free_min, "uuid": assigned_val}
                    else:
                        ginfo = live_gpus.get(worker_gpu)
                        if ginfo is not None and ginfo["free_gib"] < need:
                            continue
                        assigned_val = worker_gpu
                        selected_meta = ginfo or {"index": worker_gpu, "free_gib": 0.0, "uuid": None}

                    updated_params = jdump({**cparams, "selected_gpu": assigned_val})
                    won = con.execute(
                        "UPDATE job SET status='running', started=COALESCE(started, ?), params=? "
                        "WHERE id=? AND status='queued'",
                        (now(), updated_params, cand["id"]),
                    ).rowcount
                    if won == 1:
                        cand["params"] = updated_params
                        cand["selected_gpu"] = selected_meta
                        return cand
                return None

            # Chế độ 1 worker tuần tự (không có GPU hoặc STUDIO_MAX_PARALLEL_JOBS=1)
            queued_rows = rows(
                con,
                "SELECT * FROM job WHERE status='queued' "
                "AND COALESCE(json_extract(params, '$.target'), 'local') = 'local' "
                "ORDER BY id",
            )
            for cand in queued_rows:
                cparams = jload(cand["params"], {})
                selected_meta = None
                updated_params = cand["params"]
                if cand["gpu"] and (self.gpus_probe is not None or self.gpu_probe is gpu_free_gib):
                    need = max(self.launch.gpu_min_free_gib, float(cparams.get("vram_est_gib") or 0))
                    wanted_list = _parse_gpu_ids(cparams.get("gpu_id"))
                    if wanted_list:
                        if live_gpus and any(g not in live_gpus or live_gpus[g]["free_gib"] < need for g in wanted_list):
                            continue
                        assigned_val = wanted_list[0] if len(wanted_list) == 1 else ",".join(map(str, wanted_list))
                        if len(wanted_list) == 1 and wanted_list[0] in live_gpus:
                            selected_meta = live_gpus[wanted_list[0]]
                        elif live_gpus:
                            free_min = min(live_gpus[g]["free_gib"] for g in wanted_list)
                            selected_meta = {"index": assigned_val, "free_gib": free_min, "uuid": assigned_val}
                        updated_params = jdump({**cparams, "selected_gpu": assigned_val})
                    elif cand["type"] == "train":
                        selected_meta = gpu_info(gpus=list(live_gpus.values())) if self.gpus_probe is not None else gpu_info()
                        if selected_meta and selected_meta["free_gib"] < need:
                            continue
                        if selected_meta:
                            updated_params = jdump({**cparams, "selected_gpu": selected_meta["index"]})
                won = con.execute(
                    "UPDATE job SET status='running', started=COALESCE(started, ?), params=? "
                    "WHERE id=? AND status='queued'",
                    (now(), updated_params, cand["id"]),
                ).rowcount
                if won == 1:
                    cand["params"] = updated_params
                    if selected_meta:
                        cand["selected_gpu"] = selected_meta
                    return cand
            return None

    def _loop(
        self,
        wake_ev: threading.Event | None = None,
        worker_gpu: int | None = None,
        cpu_only: bool = False,
    ) -> None:
        ev = wake_ev or self._wake
        while not self._stop.is_set():
            ev.wait(timeout=2)
            ev.clear()
            while not self._stop.is_set():
                try:
                    job = self._next_job(worker_gpu=worker_gpu, cpu_only=cpu_only)
                except StudioUnavailableError:
                    # DB bị gỡ / hỏng sau khi worker chạy: giữ worker sống, thử lại ở lần thức sau thay vì chết lặng
                    # (job mới vẫn phải chạy được khi DB dùng lại được, FR-008).
                    break
                if not job:
                    break
                try:
                    self._run(job)
                except Exception as e:  # keep the worker alive whatever a single job does
                    with self.paths.session() as con:
                        con.execute(
                            "UPDATE job SET status='failed', ended=?, result=? WHERE id=?",
                            (now(), jdump({"error": str(e)}), job["id"]),
                        )
                    self._notify_workers()

    # ---------------------------------------------------------------- khởi động
    def _take_over_db(self) -> None:
        """Ghi trạng thái job trước khi worker chạy (không quét dữ liệu, research R3).

        DB chưa có dấu của backend mới (FR-008a): mọi job `queued` / `running` có sẵn → `interrupted` kèm lý do, rồi
        đặt dấu, trong cùng một giao dịch. DB đã có dấu: như bản cũ, chỉ job `running` lúc dừng app → `interrupted`.
        """
        with self.paths.session() as con:
            marked = con.execute("PRAGMA application_id").fetchone()[0] == APP_ID
            if marked:
                con.execute("UPDATE job SET status='interrupted', ended=? WHERE status='running'", (now(),))
            else:
                con.execute(
                    "UPDATE job SET status='interrupted', ended=?, result=? WHERE status IN ('queued','running')",
                    (now(), jdump(LEGACY_JOB_RESULT)),
                )
                con.execute(f"PRAGMA application_id = {APP_ID}")

    def _clean_preflight_dirs(self) -> None:
        """Thư mục tạm chạy thử còn sót (backend dừng giữa chừng): lúc khởi động không có job nào đang chạy nên xóa hết."""
        try:
            leftovers = list(self.job_logs.glob("preflight_*"))
        except StudioUnavailableError:  # chưa cấu hình STUDIO_DATA_ROOT
            return
        for d in leftovers:
            shutil.rmtree(d, ignore_errors=True)

    def start(self) -> None:
        """Khởi động worker một lần cho runner này. Chưa có DB / DB hỏng → `StudioUnavailableError`, lần sau thử lại."""
        with self._start_lock:
            if self._thread is not None:
                return
            self._take_over_db()
            self._clean_preflight_dirs()
            gpus = self._query_gpus()
            cap = self._configured_max_parallel_jobs()
            specs: list[tuple[str, int | None, bool]]
            if not gpus or cap == 1:
                specs = [("job-worker", None, False)]
            else:
                specs = [(f"job-worker-gpu{int(g['index'])}", int(g["index"]), False) for g in gpus]
                specs.append(("job-worker-cpu", None, True))
            threads: list[threading.Thread] = []
            wakes: list[threading.Event] = []
            for name, gpu_idx, cpu_only in specs:
                ev = threading.Event()
                ev.set()  # kiểm tra hàng chờ ngay khi vừa khởi động
                t = threading.Thread(target=self._loop, args=(ev, gpu_idx, cpu_only), daemon=True, name=name)
                wakes.append(ev)
                threads.append(t)
            self._worker_wakes = wakes
            self._threads = threads
            self._thread = threads[0]
            for t in threads:
                t.start()

    def ensure_started(self) -> None:
        """Như `start()`; gọi trước khi ghi job để worker chạy cả khi DB được chuẩn bị sau lúc app khởi động."""
        self.start()

    @property
    def started(self) -> bool:
        return self._thread is not None

    def stop(self, timeout: float = 10.0) -> None:
        """Dừng worker sau job đang chạy (test dùng để dọn luồng; app chạy thật không gọi, như bản cũ)."""
        self._stop.set()
        self._notify_workers()
        for t in list(self._threads):
            t.join(timeout)
        if self._thread is not None and self._thread not in self._threads:
            self._thread.join(timeout)
