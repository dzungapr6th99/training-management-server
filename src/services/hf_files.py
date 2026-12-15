"""File nhỏ của checkpoint / dataset trên Hugging Face cho kiểm tra tĩnh, ở đúng commit đã ghim.

Phần lớn checkpoint của lab chỉ có trên Hugging Face (`model.path` = `hf:<repo>@<commit>`): máy chạy backend không có thư
mục `pretrained_model`, nên các mục cần file (phương sai 0, độ phân giải ảnh, dấu vân tay chuẩn hóa) bị bỏ qua. Ở đây tải
**chỉ** các file vài KB mà các mục đó đọc: `config.json`, `train_config.json`, `policy_*.json`, bộ chuẩn hóa
(`*normalizer*.safetensors`), không tải `model.safetensors`; và `meta/stats.json`, `meta/info.json` của dataset mà
`train_config.json` ghi. Commit đã ghim không đổi nên file tải một lần là dùng mãi.

Kiểm tra tĩnh được gọi cho mọi checkpoint mỗi lần mở bảng, nên không chờ mạng: `checkpoint()` / `dataset()` trả ngay thứ đã
có trong cache, chưa có thì xếp một lượt tải nền và trả `None` (mục đó tạm `skip`, lần mở sau có kết quả). `prefetch()` cho
phép tải trước mọi checkpoint lúc khởi động.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

HF_PATH_RE = re.compile(r"^hf:(?P<repo>[A-Za-z0-9][\w.-]*/[\w.-]+)@(?P<commit>[0-9a-f]{7,64})$")
# Chỉ file nhỏ ở thư mục checkpoint: cấu hình và bộ chuẩn hóa. Trọng số (model.safetensors) không bao giờ tải.
SMALL_FILE_RE = re.compile(r"^(?:config|train_config|policy_preprocessor|policy_postprocessor)\.json$"
                           r"|^policy_(?:pre|post)processor_step_\d+_\w*normalizer_processor\.safetensors$")
RETRY_AFTER_S = 600.0  # lỗi mạng / mất quyền: thử lại sau 10 phút, không gọi lại mỗi lần mở bảng


def parse_hf_path(path: str | None) -> tuple[str, str] | None:
    """`hf:org/repo@commit` → (repo, commit); đường dẫn khác → None."""
    m = HF_PATH_RE.match(path or "")
    return (m["repo"], m["commit"]) if m else None


def checkpoint_folder(files: list[str], step: str) -> str | None:
    """Thư mục chứa config.json của checkpoint `step` trong kho: gốc ("") hoặc `…/<step>/pretrained_model/`."""
    if "config.json" in files:
        return ""
    nested = sorted(f[: -len("config.json")] for f in files
                    if f == "pretrained_model/config.json" or f.endswith("/pretrained_model/config.json"))
    exact = [f for f in nested if f == f"{step}/pretrained_model/" or f.endswith(f"/{step}/pretrained_model/")]
    if exact:
        return exact[0]
    return nested[0] if len(nested) == 1 else None


class NotLeRobotError(Exception):
    """Kho không phải checkpoint LeRobot (vd. GR00T gốc): các mục đọc bộ chuẩn hóa LeRobot không áp dụng."""


@dataclass(frozen=True)
class HfCheckpoint:
    """Thư mục cục bộ chứa file nhỏ của một checkpoint, cùng thông tin dataset huấn luyện đọc từ train_config.json."""

    dir: Path
    repo: str
    commit: str
    dataset_repo: str | None = None
    dataset_revision: str | None = None
    train_episodes: int | None = None
    dataset_name: str | None = None  # tên dataset như train_config.json ghi (vd. `local/shelf_local_pool2000`)


@dataclass(frozen=True)
class HfRobot:
    """`embodiment.yaml` (và URDF nó trỏ tới) của robot đã nhập từ Hugging Face, cùng danh sách file của kho."""

    dir: Path
    repo: str
    commit: str
    files: tuple[str, ...]

    def has(self, ext: str) -> bool:
        return any(f.lower().endswith(ext) for f in self.files)


@dataclass(frozen=True)
class HfDataset:
    """`meta/stats.json` và `meta/info.json` của dataset trên Hugging Face ở một commit."""

    repo: str
    commit: str
    stats: Any
    info: dict[str, Any]
    info_path: Path

    @property
    def name(self) -> str:
        return self.repo.split("/", 1)[-1]


def _hub_list(repo: str, revision: str, repo_type: str) -> list[str]:
    from huggingface_hub import HfApi

    return HfApi().list_repo_files(repo, revision=revision, repo_type=repo_type)


def _hub_download(repo: str, filename: str, revision: str, repo_type: str, local_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo, filename, revision=revision, repo_type=repo_type, local_dir=str(local_dir)))


def _hub_exists(repo: str, repo_type: str) -> bool:
    from huggingface_hub import HfApi

    return HfApi().repo_exists(repo, repo_type=repo_type)


def name_variants(name: str) -> list[str]:
    """`local/shelf_local_pool2000` → [`shelf_local_pool2000`, `shelf-local-pool2000`]: chỉ đổi `_` ↔ `-`, không đoán xa hơn
    (gắn nhầm dataset tệ hơn bỏ qua)."""
    base = name.split("/")[-1].strip()
    out = [base, base.replace("_", "-"), base.replace("-", "_")]
    return [v for i, v in enumerate(out) if v and v not in out[:i]]


def is_fusion_gate(name: str) -> bool:
    """Tensor cổng nối của TurboVLA: `…fusion_layers.<i>.gamma_v` (ảnh nhận từ câu lệnh) và `gamma_l` (câu lệnh nhận từ ảnh)."""
    return ".fusion_layers." in name and name.rsplit(".", 1)[-1] in ("gamma_v", "gamma_l")


def _hub_gates(repo: str, filename: str, revision: str) -> dict[str, float]:
    from src.services.safetensor_peek import hub_reader, mean_abs

    return mean_abs(hub_reader(repo, filename, revision), is_fusion_gate)


def _hub_sha(repo: str, revision: str, repo_type: str) -> str:
    from huggingface_hub import HfApi

    return HfApi().repo_info(repo, revision=revision, repo_type=repo_type).sha


class HfSmallFiles:
    def __init__(
        self,
        cache_dir: Path,
        *,
        list_files: Callable[[str, str, str], list[str]] = _hub_list,
        download: Callable[[str, str, str, str, Path], Path] = _hub_download,
        resolve_sha: Callable[[str, str, str], str] = _hub_sha,
        repo_exists: Callable[[str, str], bool] = _hub_exists,
        known_datasets: Callable[[], list[tuple[str, str, str]]] | None = None,
        known_robots: Callable[[], list[tuple[str, str, str, str | None]]] | None = None,
        robot_alias: Callable[[str], str] | None = None,
        read_gates: Callable[[str, str, str], dict[str, float]] = _hub_gates,
        background: bool = True,
    ):
        """`known_datasets`: các dataset đã nhập (tên trong lab, kho, commit đã ghim), dò trước khi thử kho cùng tổ chức."""
        self.cache_dir = cache_dir
        self._list, self._download, self._sha = list_files, download, resolve_sha
        self._exists, self._known = repo_exists, known_datasets
        # Robot đã nhập: (tên trong lab, kho, commit, embodiment "loại@phiên bản"); `robot_alias`: loại robot → id registry
        self._robots, self._alias = known_robots, robot_alias or (lambda x: x)
        self._gates = read_gates
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="hf-small") if background else None
        self._lock = threading.Lock()
        self._pending: set[str] = set()
        self._failed: dict[str, float] = {}
        self._errors: dict[str, str] = {}

    # ------------------------------------------------------------------ checkpoint
    def checkpoint(self, path: str | None, step: str) -> HfCheckpoint | None:
        ref = parse_hf_path(path)
        if ref is None:
            return None
        repo, commit = ref
        done = self._ckpt_dir(repo, commit, step)
        if (done / ".ok").exists():
            return self._read_ckpt(done, repo, commit)
        self._schedule(f"ckpt:{repo}@{commit}/{step}", lambda: self._fetch_ckpt(repo, commit, step))
        return self._read_ckpt(done, repo, commit) if (done / ".ok").exists() else None

    def error(self, path: str | None, step: str) -> str | None:
        """Lý do lần tải gần nhất của checkpoint hỏng (để báo đúng thay vì "đang tải"); None nếu chưa hỏng."""
        ref = parse_hf_path(path)
        if ref is None:
            return None
        with self._lock:
            return self._errors.get(f"ckpt:{ref[0]}@{ref[1]}/{step}")

    def fusion_gates(self, ck: HfCheckpoint, step: str) -> dict[str, float] | None:
        """Trung bình |trọng số| các cổng nối của checkpoint TurboVLA, đọc bằng vài request Range trong `model.safetensors`
        (không tải trọng số). Chưa có thì xếp đọc nền và trả None, như `checkpoint()`."""
        f = ck.dir / "fusion_gates.json"
        if not f.exists():
            self._schedule(f"gates:{ck.repo}@{ck.commit}/{step}", lambda: self._fetch_gates(ck, step))
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return {str(k): float(v) for k, v in data.items()} if isinstance(data, dict) else None

    def _fetch_gates(self, ck: HfCheckpoint, step: str) -> None:
        folder = checkpoint_folder(self._list(ck.repo, ck.commit, "model"), step) or ""
        gates = self._gates(ck.repo, f"{folder}model.safetensors", ck.commit)
        tmp = ck.dir / "fusion_gates.json.tmp"
        tmp.write_text(json.dumps(gates, indent=1), encoding="utf-8")
        tmp.replace(ck.dir / "fusion_gates.json")

    def _ckpt_dir(self, repo: str, commit: str, step: str) -> Path:
        return self.cache_dir / "checkpoint" / repo.replace("/", "--") / commit / step

    def _fetch_ckpt(self, repo: str, commit: str, step: str) -> None:
        files = self._list(repo, commit, "model")
        folder = checkpoint_folder(files, step)
        if folder is None:
            if "processor_config.json" in files and "statistics.json" in files:
                raise NotLeRobotError("Checkpoint GR00T gốc (không có config.json và bộ chuẩn hóa LeRobot): mục này chỉ áp dụng "
                                 "cho checkpoint LeRobot")
            raise FileNotFoundError(f"Kho {repo}@{commit[:8]} không có config.json (gốc kho hay …/pretrained_model/)")
        dest = self._ckpt_dir(repo, commit, step)
        stage = self.cache_dir / "_stage" / f"{repo.replace('/', '--')}-{commit}-{step}"
        wanted = [f for f in files if f.startswith(folder) and SMALL_FILE_RE.match(f[len(folder):])]
        for f in wanted:
            self._download(repo, f, commit, "model", stage)
        dest.mkdir(parents=True, exist_ok=True)
        for f in wanted:
            (stage / f).replace(dest / f[len(folder):])
        (dest / ".ok").write_text(f"{repo}@{commit}\n", encoding="utf-8")

    @staticmethod
    def _read_ckpt(d: Path, repo: str, commit: str) -> HfCheckpoint:
        ds_repo = rev = None
        episodes = None
        try:
            tcfg = json.loads((d / "train_config.json").read_text(encoding="utf-8"))
            ds = tcfg.get("dataset") if isinstance(tcfg, dict) else None
            if isinstance(ds, dict):
                ds_repo = str(ds.get("repo_id") or "") or None
                rev = str(ds.get("revision") or "") or None
                eps = ds.get("episodes")
                episodes = len(eps) if isinstance(eps, list) and eps else None
        except (OSError, ValueError):
            pass
        name = ds_repo
        if ds_repo and ("/" not in ds_repo or ds_repo.startswith("local/")):  # tên trên máy train, chưa phải kho
            ds_repo = None
        return HfCheckpoint(d, repo, commit, ds_repo, rev, episodes, name)

    # ------------------------------------------------------------------ robot
    def robot(self, robot_id: str | None, design_dir: str | None = None) -> HfRobot | None:
        """Robot `robot_id` của model, lấy từ bản đã nhập (commit đã ghim). Khớp theo tên trong lab, thư mục design, hoặc loại
        embodiment quy về id registry; nhiều bản khớp mà không bản nào trùng tên thì không chọn (không đoán)."""
        if not robot_id or self._robots is None:
            return None
        try:
            recs = self._robots()
        except Exception:
            return None
        def ids(local: str, emb: str | None) -> set[str]:
            base = (emb or "").split("@", 1)[0]
            return {local, self._alias(local), *([base, self._alias(base)] if base else [])}
        exact = [r for r in recs if r[0] in (robot_id, design_dir)]
        cands = exact or [r for r in recs if robot_id in ids(r[0], r[3])]
        if len(cands) != 1:
            return None
        _, repo, commit, _ = cands[0]
        d = self.cache_dir / "robot" / repo.replace("/", "--") / commit
        if not (d / ".ok").exists():
            self._schedule(f"robot:{repo}@{commit}", lambda: self._fetch_robot(repo, commit, d))
        if not (d / ".ok").exists():
            return None
        try:
            files = tuple(json.loads((d / "files.json").read_text(encoding="utf-8")))
        except (OSError, ValueError):
            files = ()
        return HfRobot(d, repo, commit, files)

    def _fetch_robot(self, repo: str, commit: str, d: Path) -> None:
        files, rtype = None, "dataset"
        for rtype in ("dataset", "model"):  # kho robot có thể là dataset hay model (REPO_TYPES của màn nhập)
            try:
                files = self._list(repo, commit, rtype)
                break
            except Exception:
                continue
        if files is None:
            raise FileNotFoundError(f"Không đọc được kho robot {repo}@{commit[:8]}")
        for f in ("embodiment.yaml", "embodiment_pan_tilt.yaml"):
            if f in files:
                self._download(repo, f, commit, rtype, d)
        if not (d / "embodiment.yaml").exists():
            raise FileNotFoundError(f"Kho robot {repo}@{commit[:8]} không có embodiment.yaml")
        spec = json.loads((d / "embodiment.yaml").read_text(encoding="utf-8"))
        urdf = spec.get("urdf") if isinstance(spec, dict) else None
        if isinstance(urdf, str) and urdf in files and ".." not in urdf:
            self._download(repo, urdf, commit, rtype, d)
        (d / "files.json").write_text(json.dumps(sorted(files)), encoding="utf-8")
        (d / ".ok").write_text(f"{repo}@{commit}\n", encoding="utf-8")

    # ------------------------------------------------------------------ dataset
    def dataset_for(self, ck: HfCheckpoint) -> HfDataset | None:
        """Dataset huấn luyện của checkpoint: kho train_config.json ghi; tên của máy train thì dò bản đã nhập vào lab
        (`hf_import`, commit đã ghim), rồi kho cùng tổ chức với checkpoint; chỉ khớp tên (đổi `_` ↔ `-`)."""
        if ck.dataset_repo:
            return self.dataset(ck.dataset_repo, ck.dataset_revision)
        if not ck.dataset_name:
            return None
        ref = self._resolve_name(ck.dataset_name, ck.repo.split("/", 1)[0], schedule=True)
        return self.dataset(*ref) if ref else None

    def _resolve_name(self, name: str, owner: str, schedule: bool) -> tuple[str, str] | None:
        variants = name_variants(name)
        if self._known is not None:
            try:
                known = {local: (repo, commit) for local, repo, commit in self._known()}
            except Exception:
                known = {}
            for v in variants:
                if v in known:
                    return known[v]
        pin = self.cache_dir / "dataset-names" / f"{owner}--{variants[0]}.txt"
        if pin.exists():
            found = pin.read_text(encoding="utf-8").strip()
            return (found, "main") if found else None

        def probe() -> None:
            found = next((f"{owner}/{v}" for v in variants if self._exists(f"{owner}/{v}", "dataset")), "")
            pin.parent.mkdir(parents=True, exist_ok=True)
            pin.write_text(found, encoding="utf-8")

        if schedule:
            self._schedule(f"name:{owner}/{variants[0]}", probe)
        else:
            probe()
        if pin.exists():
            found = pin.read_text(encoding="utf-8").strip()
            return (found, "main") if found else None
        return None

    def dataset(self, repo: str | None, revision: str | None) -> HfDataset | None:
        if not repo:
            return None
        rev = revision or "main"
        pin = self.cache_dir / "dataset" / repo.replace("/", "--") / f"{rev}.sha"
        if pin.exists():
            commit = pin.read_text(encoding="utf-8").strip()
            d = self.cache_dir / "dataset" / repo.replace("/", "--") / commit
            if (d / ".ok").exists():
                return self._read_dataset(d, repo, commit)
        self._schedule(f"ds:{repo}@{rev}", lambda: self._fetch_dataset(repo, rev, pin))
        if pin.exists():
            commit = pin.read_text(encoding="utf-8").strip()
            d = self.cache_dir / "dataset" / repo.replace("/", "--") / commit
            if (d / ".ok").exists():
                return self._read_dataset(d, repo, commit)
        return None

    def _fetch_dataset(self, repo: str, rev: str, pin: Path) -> None:
        commit = self._sha(repo, rev, "dataset")
        d = self.cache_dir / "dataset" / repo.replace("/", "--") / commit
        for f in ("meta/info.json", "meta/stats.json"):
            self._download(repo, f, commit, "dataset", d)
        (d / ".ok").write_text(f"{repo}@{commit}\n", encoding="utf-8")
        pin.parent.mkdir(parents=True, exist_ok=True)
        pin.write_text(commit, encoding="utf-8")

    @staticmethod
    def _read_dataset(d: Path, repo: str, commit: str) -> HfDataset | None:
        try:
            info = json.loads((d / "meta" / "info.json").read_text(encoding="utf-8"))
            stats = json.loads((d / "meta" / "stats.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return HfDataset(repo, commit, stats, info if isinstance(info, dict) else {}, d / "meta" / "info.json")

    # ------------------------------------------------------------------ chạy nền
    def _schedule(self, key: str, job: Callable[[], None]) -> None:
        with self._lock:
            if key in self._pending or time.monotonic() - self._failed.get(key, -RETRY_AFTER_S) < RETRY_AFTER_S:
                return
            self._pending.add(key)

        def run() -> None:
            try:
                job()
                with self._lock:
                    self._failed.pop(key, None)
                    self._errors.pop(key, None)
            except Exception as exc:  # mạng, mất quyền, kho bị xóa: mục đó tạm skip, thử lại sau
                log.warning("hf-small %s: %s", key, exc)
                why = str(exc) if isinstance(exc, (NotLeRobotError, FileNotFoundError)) else (
                    f"Không tải được file nhỏ từ Hugging Face ({exc.__class__.__name__}); thử lại sau 10 phút")
                with self._lock:
                    self._failed[key] = time.monotonic()
                    self._errors[key] = why
            finally:
                with self._lock:
                    self._pending.discard(key)

        if self._pool is None:
            run()
        else:
            self._pool.submit(run)

    def prefetch(self, paths: list[tuple[str | None, str]]) -> None:
        """Xếp tải trước file nhỏ của các checkpoint (đường dẫn, bước) và dataset của chúng; không chờ."""
        def all_() -> None:  # chạy tuần tự trong một luồng nền: tải checkpoint xong mới biết dataset để tải
            for path, step in paths:
                ref = parse_hf_path(path)
                if ref is None:
                    continue
                repo, commit = ref
                d = self._ckpt_dir(repo, commit, step)
                try:
                    if not (d / ".ok").exists():
                        self._fetch_ckpt(repo, commit, step)
                    ck = self._read_ckpt(d, repo, commit)
                    ref = ((ck.dataset_repo, ck.dataset_revision or "main") if ck.dataset_repo else
                           self._resolve_name(ck.dataset_name, repo.split("/", 1)[0], schedule=False)
                           if ck.dataset_name else None)
                    if ref:
                        pin = self.cache_dir / "dataset" / ref[0].replace("/", "--") / f"{ref[1]}.sha"
                        if not pin.exists():
                            self._fetch_dataset(ref[0], ref[1], pin)
                except Exception as exc:  # một kho lỗi không chặn các kho khác
                    log.warning("hf-small prefetch %s: %s", path, exc)

        if self._pool is None:
            all_()
        else:
            self._pool.submit(all_)
