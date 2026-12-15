"""Nhập robot, kịch bản, dataset, checkpoint từ Hugging Face (spec 011, ADR-024). Luật ở `src/models/hf_import.py`.

Hai bước, cùng một hàm kiểm:

1. `inspect`: đổi nhánh thành commit SHA, đọc vài file nhận diện (embodiment.yaml / meta/*.json / manifest.json), tìm tác
   vụ và robot liên kết, chạy các phép kiểm. Không ghi gì.
2. `run`: kiểm lại ở đúng commit đó (kho có thể đã đổi tác vụ của app), có phép chặn thì 409; không thì tải cả kho vào
   thư mục tạm, kiểm như tải lên, đặt vào chỗ của nó (design/, datasets/lerobot/, benchmarks/, outputs/), lập chỉ mục, ghi bảng
   `hf_import` (cạnh quyền sở hữu: Neon khi có DATABASE_URL, không thì SQLite).

Token: token Hugging Face riêng của người nhập, không có thì HF_TOKEN của app (`token_for`).
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from src.models.hf_import import (
    CONSENT_TEXT,
    CheckResult,
    ImportCheck,
    ImportInspectRequest,
    ImportKind,
    ImportPreview,
    ImportRecord,
    ImportRequest,
    needs_data_consent,
)
from src.models.training import DatasetDetail, StudioConflictError, StudioInvalidError, StudioUnavailableError
from src.services import shelf_local as sl
from src.services.data_check import check_dataset
from src.services.dataset_origin import ORIGIN_FILE, SPLIT_SEEDS
from src.services.embodiment_check import EmbodimentError, check_joint_convention, load_embodiment
from src.services.flow_jobs import SHOP2_CASES_SCHEMA
from src.services.hf_sync import HfRepoState, HfRepoUnreadableError, download_artifact, read_repo_file, resolve_repo
from src.services.robot_upload import ID_RE as ROBOT_ID_RE
from src.services.robot_upload import USD, moving_joints, parse_urdf
from src.services.sql_backend import SqlBackend
from src.services.studio_indexer import native_groot_dims
from src.services.studio_jobs import MODEL_TYPES
from src.services.studio_manage import UPLOAD_MARKER

_SCHEMA = """
CREATE TABLE IF NOT EXISTS hf_import (
  kind TEXT NOT NULL, local_id TEXT NOT NULL, repo TEXT NOT NULL, commit_sha TEXT NOT NULL, task_id TEXT,
  embodiment TEXT, imported_by TEXT, imported_at TEXT NOT NULL, checks TEXT NOT NULL, meta TEXT,
  PRIMARY KEY (kind, local_id)
);
"""
# Bảng tạo trước khi có cột meta (Neon của prod): Postgres thêm được "nếu chưa có"; SQLite thì kiểm lúc khởi tạo.
_PG_SCHEMA = _SCHEMA + "ALTER TABLE hf_import ADD COLUMN IF NOT EXISTS meta TEXT;\n"
REPO_TYPES: dict[str, tuple[str, ...]] = {"robot": ("model", "dataset"), "dataset": ("dataset",),
                                          "scenario": ("dataset",), "checkpoint": ("model",)}
IDENTIFY = {"robot": "embodiment.yaml", "dataset": "meta/info.json", "scenario": "manifest.json",
            "checkpoint": "config.json"}
# Checkpoint: chỉ các file phẳng .json / .safetensors ở gốc kho (như gói nộp, screening_package); README, .gitattributes bỏ.
CKPT_FILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*\.(json|safetensors)$")
CKPT_REQUIRED = ("config.json", "model.safetensors")
# Checkpoint GR00T gốc (Isaac-GR00T, thư mục checkpoint-<step>): nhận ra bằng hai file này, config.json có thể thiếu.
# Giữ file phẳng .json / .safetensors ở gốc và experiment_cfg/; bundle ONNX kèm theo (bundle/*.zip) vào bundles/ của lab.
GROOT_FILES = ("processor_config.json", "statistics.json")
GROOT_KEEP_RE = re.compile(r"^(?:[A-Za-z0-9][A-Za-z0-9_.-]*\.(?:json|safetensors)"
                           r"|experiment_cfg/[A-Za-z0-9][A-Za-z0-9_.-]*\.(?:json|yaml))$")
BUNDLE_RE = re.compile(r"^bundle/([A-Za-z0-9][A-Za-z0-9_.-]*\.zip)$")
# Bộ case FR2 của tác vụ shop2 (shop2_sim.py --fr2-build): cases/*.json vào eval/ của lab, nơi flow_jobs tìm.
FR2_CASES_RE = re.compile(r"^cases/([A-Za-z0-9][A-Za-z0-9_.-]*\.json)$")
FR2_TASK = "shop2"
HF_CKPT_MARKER = "HF_IMPORTED.json"
DATASET_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{2,79}$")
VERSION_RE = re.compile(r"^v[0-9]{1,4}$")
SCENE_SUITES = tuple(s for s in sl.SUITE_ORDER
                     if s not in sl.FAULT_SUITES and s not in sl.BASELINE_SUITES and s not in sl.POSE_SUITES)
ROBOT_FIELDS = ("id", "version", "urdf", "joint_groups", "cameras", "control_hz")


def _identifies(kind: ImportKind, files: Any) -> bool:
    if IDENTIFY[kind] in files:
        return True
    if kind == "checkpoint":
        return all(f in files for f in GROOT_FILES)
    if kind == "scenario":
        return any(FR2_CASES_RE.match(f) for f in files)
    return False


def _is_groot(files: Any) -> bool:
    return all(f in files for f in GROOT_FILES)


def _repo_name(repo_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", repo_id.split("/", 1)[1]).strip("_.-") or "model"


def _int(v: Any) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None


def checkpoint_meta(cfg: dict[str, Any], tcfg: dict[str, Any]) -> dict[str, Any]:
    """Loại model, số chiều, camera, chunk, số bước và tên dataset train từ `config.json` / `train_config.json` của
    checkpoint LeRobot. Xem trước khi nhập và `backfill_checkpoint_meta` dùng chung để hai bên đọc giống nhau.
    `dataset_id` ở đây là tên trong train_config.json (có thể là dataset ở máy khác); ai lưu thì tự kiểm lab có không."""
    inp = cfg.get("input_features") if isinstance(cfg.get("input_features"), dict) else {}
    outp = cfg.get("output_features") if isinstance(cfg.get("output_features"), dict) else {}

    def dim(feature: Any) -> int | None:
        shape = feature.get("shape") if isinstance(feature, dict) else None
        return _int(shape[0]) if isinstance(shape, list) and shape else None

    ds = tcfg.get("dataset") if isinstance(tcfg.get("dataset"), dict) else {}
    return {"model_type": str(cfg.get("type") or "") or None,
            "state_dim": dim(inp.get("observation.state")), "action_dim": dim(outp.get("action")),
            "cameras": sorted(k.rsplit(".", 1)[-1] for k in inp if k.startswith("observation.images.")),
            "chunk_size": _int(cfg.get("chunk_size")), "n_action_steps": _int(cfg.get("n_action_steps")),
            "steps": _int(tcfg.get("steps")), "dataset_id": str(ds.get("repo_id") or "").split("/")[-1] or None,
            "robot_id": None}


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _gb(n: int) -> str:
    return f"{n / (1 << 30):.1f} GB" if n >= 1 << 30 else f"{n / (1 << 20):.0f} MB"


def _num(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def _emb_key(emb: dict | None) -> str | None:
    if isinstance(emb, dict) and emb.get("id") is not None and emb.get("version") is not None:
        return f"{emb['id']}@{emb['version']}"
    return None


def _flat_names(feature: Any) -> list[str] | None:
    """`names` của một đặc trưng LeRobot: list, hoặc dict {"motors": [...]} → list phẳng."""
    names = feature.get("names") if isinstance(feature, dict) else None
    if isinstance(names, list):
        return [str(n) for n in names]
    if isinstance(names, dict):
        return [str(n) for v in names.values() if isinstance(v, list) for n in v]
    return None


def _overlap(a: tuple[int, int], b: tuple[int, int]) -> int:
    return max(0, min(a[1], b[1]) - max(a[0], b[0]) + 1)


def _check(title: str, result: CheckResult, detail: str, fix: str | None = None, key: str | None = None,
           short: str | None = None) -> ImportCheck:
    """`short`: cụm ngắn cho khung "Chưa nhập được" (chỉ phép Chặn)."""
    return ImportCheck(key=key, title=title, result=result, detail=detail, fix=fix, short=short)


class HfImportService:
    def __init__(
        self,
        paths,
        reader,
        manager,
        index,
        *,
        db_path: str | Path | None = None,
        database_url: str | None = None,
        database_url_unpooled: str | None = None,
        token_for: Callable[[str | None], str | None] = lambda _email: None,
        max_bytes: int = 32 << 30,  # checkpoint GR00T gốc ~12,6 GB, kèm bundle ONNX ~24 GB
        resolve: Callable[..., HfRepoState] = resolve_repo,
        read_file: Callable[..., bytes | None] = read_repo_file,
        download: Callable[..., Path] = download_artifact,
    ):
        """`reader`: StudioReader (robot, tác vụ, dataset). `manager`: StudioManage (tạo robot). `index`: StudioIndex.
        `resolve` / `read_file` / `download`: hàm của `hf_sync`, thay được trong test."""
        self.paths, self.reader, self.manager, self.index = paths, reader, manager, index
        self.token_for = token_for
        self.max_bytes = max_bytes
        self._resolve, self._read, self._download = resolve, read_file, download
        self._db = SqlBackend(db_path, sqlite_schema=_SCHEMA, postgres_schema=_PG_SCHEMA, database_url=database_url,
                              database_url_unpooled=database_url_unpooled)
        if not self._db.is_postgres:
            with self._db.session() as con:
                if "meta" not in {r["name"] for r in con.execute("PRAGMA table_info(hf_import)").fetchall()}:
                    con.execute("ALTER TABLE hf_import ADD COLUMN meta TEXT")

    # ------------------------------------------------------------------------------------------ đọc kho
    def _state(self, kind: ImportKind, repo: str, revision: str, token: str | None) -> HfRepoState:
        try:
            state = self._resolve(repo, revision, REPO_TYPES[kind], token=token)
        except HfRepoUnreadableError as exc:
            raise StudioInvalidError(str(exc)) from exc
        if not _identifies(kind, state.files):
            what = {"robot": "robot", "dataset": "dataset LeRobot", "scenario": "kịch bản (hay cases/*.json của FR2)",
                    "checkpoint": "checkpoint LeRobot (hay GR00T gốc có processor_config.json, statistics.json)"}[kind]
            raise StudioInvalidError(f"Kho {repo} không có {IDENTIFY[kind]} ở gốc, nên không phải {what}.")
        return state

    def _json(self, state: HfRepoState, path: str, token: str | None, *, required: bool = False) -> Any:
        raw = self._read(state, path, token=token)
        if raw is None:
            if required:
                raise StudioInvalidError(f"Kho thiếu {path}.")
            return None
        try:
            return yaml.safe_load(raw.decode("utf-8")) if path.endswith((".yaml", ".yml")) else json.loads(raw)
        except (ValueError, yaml.YAMLError, UnicodeDecodeError) as exc:
            raise StudioInvalidError(f"{path} không đọc được: {exc}") from exc

    # ------------------------------------------------------------------------------------------ app
    def _tasks(self) -> dict[str, Any]:
        return {t.id: t for t in self.reader.list_tasks()}

    def _robot(self, robot_id: str | None) -> Any:
        if not robot_id:
            return None
        detail = self.reader.get_robot(robot_id)
        return detail.robot if detail is not None else None

    def _robots_with(self, emb_id: str) -> list[Any]:
        out = []
        for r in self.reader.list_robots(include_hidden=True):
            full = self._robot(r.id)
            emb = getattr(full, "embodiment", None)
            if isinstance(emb, dict) and str(emb.get("id")) == emb_id:
                out.append(full)
        return out

    def _root(self) -> Path:
        return self.paths.require_root()

    def _design(self) -> Path | None:
        """Thư mục design/ của robot; chưa cấu hình STUDIO_ASSETS_ROOT → None (K1 chỉ so số chiều)."""
        try:
            return self.paths.design
        except StudioUnavailableError:
            return None

    def _scenario_spans(self, task_id: str) -> list[tuple[str, str, tuple[int, int]]]:
        """(phiên bản, split, dải seed) của các kịch bản của tác vụ đang có trên đĩa."""
        if task_id != sl.TASK:
            return []
        base = self._root() / "benchmarks" / sl.TASK
        out = []
        for m_path in sorted(base.glob("v*/*/manifest.json")) if base.is_dir() else []:
            version, split = m_path.parent.parent.name, m_path.parent.name
            try:
                m = json.loads(m_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                m = {}
            span = self._span(m, version, split)
            if span:
                out.append((version, split, span))
        return out

    @staticmethod
    def _span(manifest: dict, version: str, split: str) -> tuple[int, int] | None:
        try:
            first = int(manifest["seed_base"]) if manifest.get("seed_base") is not None else sl.seed_base(split, version)
        except (TypeError, ValueError):
            return None
        idx = [sl.SUITE_ORDER.index(s) for s in manifest.get("suites", []) if s in sl.SUITE_ORDER]
        width = sl.SLOT_STRIDE * ((max(idx) + 1) if idx else len(SCENE_SUITES))
        return first, first + width - 1

    # ------------------------------------------------------------------------------------------ xem trước
    def inspect(self, req: ImportInspectRequest, *, email: str | None) -> ImportPreview:
        token = self.token_for(email)
        state = self._state(req.kind, req.repo, req.revision, token)
        return self._preview(req.kind, state, req.revision, req.task_id, token)

    def _preview(self, kind: ImportKind, state: HfRepoState, revision: str, task_id: str | None,
                 token: str | None) -> ImportPreview:
        size = sum(v for v in state.files.values() if isinstance(v, int)) or None
        build = {"robot": self._preview_robot, "dataset": self._preview_dataset, "scenario": self._preview_scenario,
                 "checkpoint": self._preview_checkpoint}
        p = build[kind](state, revision, task_id, token)
        p.size_bytes = size
        if size and size > self.max_bytes:
            p.checks.insert(0, _check("Dung lượng", "fail", f"Kho nặng {_gb(size)}, vượt giới hạn {_gb(self.max_bytes)}.",
                                      "Tách kho, hoặc nhờ admin nâng giới hạn nhập.",
                                      short="Kho vượt giới hạn dung lượng"))
        order = {"fail": 0, "warn": 1, "none": 2, "pass": 3}
        p.checks.sort(key=lambda c: order[c.result])
        p.can_import = not any(c.result == "fail" for c in p.checks) and (kind == "robot" or p.task_id is not None)
        return p

    def _base(self, kind: ImportKind, state: HfRepoState, revision: str, **kw) -> ImportPreview:
        return ImportPreview(kind=kind, repo=state.repo_id, revision=revision, commit=state.sha, can_import=False,
                             needs_consent=needs_data_consent(state.repo_id), **kw)

    def _link_task(self, from_meta: str | None, chosen: str | None) -> tuple[Any, str]:
        """(tác vụ, nguồn): người nhập chọn thắng metadata của kho."""
        tasks = self._tasks()
        if chosen:
            if chosen not in tasks:
                raise StudioInvalidError(f"Tác vụ '{chosen}' không có.")
            return tasks[chosen], "chosen"
        if from_meta and from_meta in tasks:
            return tasks[from_meta], "metadata"
        return None, "none"

    # --- robot
    def _preview_robot(self, state: HfRepoState, revision: str, task_id: str | None, token: str | None) -> ImportPreview:
        emb = self._json(state, "embodiment.yaml", token, required=True)
        if not isinstance(emb, dict):
            raise StudioInvalidError("embodiment.yaml phải là một object (id, version, urdf, joint_groups…).")
        key = _emb_key(emb)
        groups = emb.get("joint_groups") if isinstance(emb.get("joint_groups"), dict) else {}
        joints = sum(len(v) for v in groups.values() if isinstance(v, list))
        cams = list(emb.get("cameras") or {}) if isinstance(emb.get("cameras"), dict | list) else []
        summary = f"{joints} khớp · {len(cams)} camera · {emb.get('control_hz', '?')} Hz"
        p = self._base("robot", state, revision, local_id=self._robot_id(emb), title=key or str(emb.get("id", "?")),
                       summary=summary, embodiment=key)
        lacking = [f for f in ROBOT_FIELDS if emb.get(f) in (None, "", [], {})]
        urdf = emb.get("urdf")
        usd = emb.get("usd")
        if lacking:
            p.checks.append(_check("Đủ file robot", "fail", f"embodiment.yaml thiếu {', '.join(lacking)}.",
                                   "Thêm các trường đó (theo embodiment.yaml của franka_fr3) rồi nhập lại.",
                                   short="embodiment.yaml thiếu trường bắt buộc"))
        elif urdf not in state.files:
            p.checks.append(_check("Đủ file robot", "fail", f"embodiment.yaml trỏ tới {urdf} nhưng kho không có file này.",
                                   "Đẩy file URDF lên kho rồi nhập lại.", short="Thiếu file URDF"))
        elif not usd or usd not in state.files:
            p.checks.append(_check("Đủ file robot", "warn", "Chưa có USD: xem 3D được nhưng chưa chạy được mô phỏng."))
        else:
            p.checks.append(_check("Đủ file robot", "pass", f"embodiment.yaml, {urdf} và {usd} đều có."))
        if emb.get("id") is not None:
            p.checks.append(self._robot_versions(emb, key))
        if self._design() is None:  # không có design/ thì không có chỗ đặt robot: báo ngay, đừng để tới lúc bấm Nhập
            p.checks.append(_check("Nơi lưu robot trên máy chủ", "fail", "Máy chủ chưa cấu hình thư mục lưu robot.",
                                   "Người vận hành đặt STUDIO_HOME rồi khởi động lại backend.",
                                   short="Máy chủ chưa có nơi lưu robot"))
        return p

    def _robot_versions(self, emb: dict, key: str | None) -> ImportCheck:
        title = "So với robot đang có"
        same = self._robots_with(str(emb["id"]))
        if not same:
            return _check(title, "pass", f"Robot mới: app chưa có robot nào mang embodiment {emb['id']}.")
        have = {_emb_key(r.embodiment): r for r in same}
        if key in have:
            return _check(title, "fail", f"{key} đã có (robot {have[key].id}).",
                          "Tăng version trong embodiment.yaml: mỗi phiên bản robot không ghi đè.",
                          short=f"App đã có robot {key}")
        old = max(same, key=lambda r: int(r.embodiment.get("version") or 0))
        old_groups = old.embodiment.get("joint_groups") or {}
        new_groups = emb.get("joint_groups") or {}
        current = ", ".join(sorted(k for k in have if k))
        if old_groups != new_groups or old.embodiment.get("control_hz") != emb.get("control_hz"):
            return _check(title, "warn", f"Tên khớp hoặc control_hz khác {_emb_key(old.embodiment)}: dataset và kịch bản "
                          "của bản cũ không dùng được cho bản này.")
        return _check(title, "pass", f"Phiên bản mới của {emb['id']} (đang có {current}); tên khớp, control_hz giữ nguyên.",
                      "Tác vụ đang dùng bản cũ giữ nguyên; admin đổi tác vụ sang bản mới khi muốn.")

    def _robot_id(self, emb: dict) -> str:
        """Id robot trong app: `robot_id` của embodiment.yaml nếu có (id mà tác vụ trỏ tới, khác id embodiment dài của
        sim), không thì suy từ id embodiment."""
        base = re.sub(r"[^a-z0-9_-]", "_", str(emb.get("robot_id") or emb.get("id", "robot")).lower()).strip("_-")[:36]
        base = base or "robot"
        if not ROBOT_ID_RE.match(base):
            base = f"r_{base}"[:36]
        taken = {r.id for r in self.reader.list_robots(include_hidden=True)}
        design = self._design()
        if base not in taken and not (design is not None and (design / base).exists()):
            return base
        return f"{base}_v{emb.get('version', 2)}"

    # --- dataset
    def _preview_dataset(self, state: HfRepoState, revision: str, task_id: str | None, token: str | None) -> ImportPreview:
        info = self._json(state, "meta/info.json", token, required=True)
        if not isinstance(info, dict):
            raise StudioInvalidError("meta/info.json phải là một object.")
        origin = self._json(state, str(ORIGIN_FILE), token) or {}
        origin = origin if isinstance(origin, dict) else {}
        scope = self._json(state, "meta/scope.json", token) if "meta/scope.json" in state.files else None
        stats = self._json(state, "meta/stats.json", token) if "meta/stats.json" in state.files else None
        local_id = state.repo_id.split("/", 1)[1]
        feats = info.get("features") if isinstance(info.get("features"), dict) else {}
        cams = sorted(k.rsplit(".", 1)[-1] for k, v in feats.items()
                      if k.startswith("observation.image") and isinstance(v, dict) and v.get("dtype") in ("video", "image"))
        seeds = self._dataset_seeds(origin, scope)
        split = origin.get("split") if origin.get("split") in SPLIT_SEEDS else "train"
        parts = [f"LeRobot {info.get('codebase_version', '?')}", f"{info.get('total_episodes', '?')} episode",
                 f"{info.get('fps', '?')} fps", f"{len(cams)} camera"]
        parts.append(f"seed {_num(seeds[0])}–{_num(seeds[1])}" if seeds else "không có dải seed")
        task, linked = self._link_task(origin.get("task_id"), task_id)
        robot = self._robot(getattr(task, "robot_id", None)) if task else None
        p = self._base("dataset", state, revision, local_id=local_id, title=f"{local_id} · {split}",
                       summary=" · ".join(parts), linked_from=linked)  # type: ignore[arg-type]
        if task is not None:
            p.task_id, p.task_name, p.robot_id = task.id, task.name, task.robot_id
            p.embodiment = _emb_key(getattr(robot, "embodiment", None))
        else:
            if not origin:
                p.missing_link = "Kho không có meta/studio.json, nên chưa biết dataset thuộc tác vụ nào."
            elif not origin.get("task_id"):
                p.missing_link = "meta/studio.json không ghi tác vụ, nên chưa biết dataset thuộc tác vụ nào."
            else:
                p.missing_link = f"meta/studio.json ghi tác vụ \"{origin['task_id']}\" mà app chưa có."
        if not str(info.get("codebase_version", "")).startswith("v3"):
            p.checks.append(_check("Định dạng LeRobot", "fail",
                                   f"Cần LeRobot v3, kho có '{info.get('codebase_version') or '?'}'.",
                                   "Chuyển bằng script convert của LeRobot rồi đẩy lại.", short="Chưa phải LeRobot v3"))
        lacking = [k for k in ("observation.state", "action") if k not in feats]
        if lacking:
            p.checks.append(_check("Định dạng LeRobot", "fail", f"meta/info.json thiếu {', '.join(lacking)}.",
                                   short="meta/info.json thiếu state hoặc action"))
        if not DATASET_ID_RE.match(local_id):
            p.checks.append(_check("Tên dataset", "fail", f"Tên kho '{local_id}' không dùng làm id dataset được.",
                                   "Đổi tên kho: chữ, số, _, - hoặc ., 3–80 ký tự.", short="Tên kho không dùng làm id được"))
        elif (self.paths.datasets / local_id).exists():
            p.checks.append(_check("Tên dataset", "fail", f"Đã có dataset '{local_id}'.",
                                   "App không ghi đè dữ liệu cũ: đổi tên kho, hoặc xóa dataset cũ trước.",
                                   short=f"App đã có dataset {local_id}"))
        if not origin.get("split") and origin:
            p.checks.append(_check("Split", "warn", "meta/studio.json không ghi split, app coi là train."))
        p.checks.append(self._k1(info, origin, robot, cams, stats))
        p.checks.append(self._k3_dataset(task, seeds, scope is not None))
        return p

    @staticmethod
    def _dataset_seeds(origin: dict, scope: Any) -> tuple[int, int] | None:
        a, b = origin.get("seed_first"), origin.get("seed_last")
        if isinstance(a, int) and isinstance(b, int) and not isinstance(a, bool):
            return a, b
        rows = scope.get("per_episode") if isinstance(scope, dict) else None
        seeds = [r["seed"] for r in rows or [] if isinstance(r, dict) and isinstance(r.get("seed"), int)]
        return (min(seeds), max(seeds)) if seeds else None

    def _k1(self, info: dict, origin: dict, robot: Any, cams: list[str], stats: Any) -> ImportCheck:
        title = "Dataset ↔ robot"
        if robot is None:
            return _check(title, "none", "Chọn tác vụ để kiểm với robot của tác vụ.", key="K1")
        emb = robot.embodiment if isinstance(robot.embodiment, dict) else None
        claimed = origin.get("embodiment")
        if claimed and emb and claimed != _emb_key(emb):
            note = f"meta/studio.json ghi {claimed}, robot của tác vụ là {_emb_key(emb)}. "
        else:
            note = ""
        feats = info.get("features") or {}
        state_names = _flat_names(feats.get("observation.state"))
        action_names = _flat_names(feats.get("action"))
        want_cams = sorted(emb.get("cameras") or {}) if emb and isinstance(emb.get("cameras"), dict) else list(
            robot.cameras or [])
        cam_missing = [c for c in want_cams if c not in cams]
        design = self._design()
        path = (design / robot.design_dir / "embodiment.yaml") if robot.design_dir and design is not None else None
        if path is not None and path.is_file() and state_names and action_names:
            try:
                e = load_embodiment(path)
            except EmbodimentError as exc:
                return _check(title, "none", f"embodiment.yaml của robot {robot.id} không đọc được: {exc}", key="K1")
            detail = DatasetDetail(id="import", fps=info.get("fps"), stats=stats,
                                   feature_names={"state": state_names, "action": action_names})
            g = check_joint_convention(e, detail)
            result: CheckResult = {"pass": "pass", "warn": "warn", "fail": "fail"}.get(g.status, "none")  # type: ignore[assignment]
            text = g.reason if g.status == "pass" else ("; ".join(g.details) or g.reason)
        else:
            dims_ok = (len(state_names or []) == robot.state_dim if robot.state_dim else True) and (
                len(action_names or []) == robot.action_dim if robot.action_dim else True)
            result = "warn" if dims_ok else "fail"
            text = (f"Robot {robot.id} chưa có embodiment.yaml: chỉ so được số chiều (dataset {len(state_names or [])} "
                    f"state / {len(action_names or [])} action, robot {robot.state_dim or '?'} / {robot.action_dim or '?'}).")
        if cam_missing:
            result = "fail"
            have = f"dataset có {', '.join(cams)}" if cams else "dataset không có camera nào"
            text = f"{text} Thiếu camera {', '.join(cam_missing)} ({have})."
        elif cams and want_cams and result == "pass":
            text = f"{text.rstrip('.')}. Camera {', '.join(cams)}."
        fix = None
        if result == "fail":
            fix = "Nhập vào một tác vụ của đúng robot đó, hoặc chọn kho khác."
        return _check(title, result, (note + text).strip(), fix, key="K1",
                      short="Dataset không khớp robot của tác vụ" if result == "fail" else None)

    def _k3_dataset(self, task: Any, seeds: tuple[int, int] | None, has_scope: bool) -> ImportCheck:
        title = "Dataset ↔ kịch bản của tác vụ"
        if task is None:
            return _check(title, "none", "Chọn tác vụ để so với kịch bản của tác vụ.", key="K3")
        spans = self._scenario_spans(task.id)
        if not spans:
            return _check(title, "pass", "Tác vụ chưa có kịch bản nào để trùng cảnh.", key="K3")
        if seeds is None:
            return _check(title, "warn", "Không có dải seed: chưa biết phạm vi, có thể trùng cảnh với kịch bản.", key="K3")
        hits = [(v, s, _overlap(seeds, span)) for v, s, span in spans if _overlap(seeds, span)]
        test = [h for h in hits if h[1] == "test"]
        if test:
            names = ", ".join(f"{v} test ({_num(n)} cảnh)" for v, _, n in test)
            return _check(title, "fail", f"Dải seed {_num(seeds[0])}–{_num(seeds[1])} trùng kịch bản {names}.",
                          "Dữ liệu train không được trùng cảnh với kịch bản test: sinh lại với dải seed khác.", key="K3",
                          short="Trùng cảnh với kịch bản test")
        if hits:
            names = ", ".join(f"{v} dev ({_num(n)} cảnh)" for v, _, n in hits)
            return _check(title, "warn", f"Trùng kịch bản {names}; các cảnh này bị loại khi chấm.", key="K3")
        return _check(title, "pass", f"Dải seed {_num(seeds[0])}–{_num(seeds[1])} không giao {len(spans)} kịch bản "
                      "của tác vụ.", key="K3")

    # --- kịch bản
    def _preview_scenario(self, state: HfRepoState, revision: str, task_id: str | None,
                          token: str | None) -> ImportPreview:
        if "manifest.json" not in state.files:
            return self._preview_fr2_cases(state, revision, task_id, token)
        m = self._json(state, "manifest.json", token, required=True)
        if not isinstance(m, dict) or not isinstance(m.get("suites"), list):
            raise StudioInvalidError("manifest.json không có danh sách suites: không phải kịch bản.")
        version, split = str(m.get("version", "")), str(m.get("split", ""))
        suites = [str(s) for s in m["suites"]]
        span = self._span(m, version, split) if VERSION_RE.match(version) and split in ("dev", "test") else None
        summary = f"{len(suites)} nhóm ({', '.join(suites[:3])}{'…' if len(suites) > 3 else ''})"
        if span:
            summary += f" · seed {_num(span[0])}–{_num(span[1])}"
        task, linked = self._link_task(m.get("task_id") or m.get("task"), task_id)
        robot = self._robot(getattr(task, "robot_id", None)) if task else None
        p = self._base("scenario", state, revision, local_id=f"{version}/{split}", title=f"{version} · {split}",
                       summary=summary, linked_from=linked)  # type: ignore[arg-type]
        if task is not None:
            p.task_id, p.task_name, p.robot_id = task.id, task.name, task.robot_id
            p.embodiment = _emb_key(getattr(robot, "embodiment", None))
        else:
            named = m.get("task_id") or m.get("task")
            p.missing_link = (f"manifest.json ghi tác vụ \"{named}\" mà app chưa có." if named else
                              "manifest.json không ghi tác vụ, nên chưa biết kịch bản thuộc tác vụ nào.")
        if not VERSION_RE.match(version) or split not in ("dev", "test"):
            p.checks.append(_check("Phiên bản", "fail", f"manifest.json ghi version '{version}', split '{split}'.",
                                   "Cần version dạng v1, v2… và split dev hoặc test.", short="Sai version hoặc split"))
        elif task is not None and task.id == sl.TASK and (self._root() / "benchmarks" / sl.TASK / version / split).exists():
            p.checks.append(_check("Phiên bản", "fail", f"Tác vụ đã có kịch bản {version} {split}.",
                                   "Mỗi phiên bản không ghi đè: tăng version trong manifest.json.",
                                   short=f"App đã có kịch bản {version} {split}"))
        missing = [s for s in suites if s in SCENE_SUITES and f"scenes/{s}.jsonl" not in state.files]
        if missing:
            p.checks.append(_check("Đủ file cảnh", "fail", f"Thiếu scenes/{', scenes/'.join(missing)}.jsonl.",
                                   "Đẩy đủ thư mục scenes/ lên kho rồi nhập lại.", short="Thiếu file cảnh"))
        if task is not None and task.id != sl.TASK:
            p.checks.append(_check("Tác vụ chạy được kịch bản", "fail", "Chưa hỗ trợ tác vụ này.",
                                   short="Tác vụ chưa hỗ trợ nhập kịch bản"))
        p.checks.append(self._k2(m, task, robot))
        p.checks.append(self._k4(m, task))
        p.checks.append(self._k3_scenario(task, split, span))
        return p

    def _preview_fr2_cases(self, state: HfRepoState, revision: str, task_id: str | None,
                           token: str | None) -> ImportPreview:
        """Bộ case FR2 của shop2 (cases/*.json, schema shop2-fr2-cases/1): mỗi file là cảnh, đèn, công tắc sim và danh
        sách case single / chain; nhập vào eval/ của lab, nơi FR2 và cổng 2 của shop2 đọc."""
        names = sorted(m.group(1) for f in state.files if (m := FR2_CASES_RE.match(f)))
        docs: dict[str, dict] = {}
        bad = []
        for name in names:
            d = self._json(state, f"cases/{name}", token)
            ok = isinstance(d, dict) and d.get("schema") == SHOP2_CASES_SCHEMA and isinstance(d.get("cases"), list)
            if ok:
                docs[name] = d
            else:
                bad.append(name)
        kinds = Counter(c.get("kind") for d in docs.values() for c in d["cases"] if isinstance(c, dict))
        task, linked = self._link_task(FR2_TASK, task_id)
        p = self._base("scenario", state, revision, local_id=f"fr2/{_repo_name(state.repo_id)}",
                       title=f"FR2 · {_repo_name(state.repo_id)}", linked_from=linked,  # type: ignore[arg-type]
                       summary=f"{len(docs)} bộ case · {kinds['single']} single · {kinds['chain']} chain")
        if task is not None:
            robot = self._robot(getattr(task, "robot_id", None))
            p.task_id, p.task_name, p.robot_id = task.id, task.name, task.robot_id
            p.embodiment = _emb_key(getattr(robot, "embodiment", None))
        else:
            p.missing_link = f"App chưa có tác vụ {FR2_TASK}, nơi bộ case FR2 chạy."
        if bad:
            p.checks.append(_check("Đủ file cảnh", "fail", f"cases/{', cases/'.join(bad)} không phải bộ case "
                                   f"{SHOP2_CASES_SCHEMA}.", "Tạo lại bằng shop2_sim.py --fr2-build rồi nhập lại.",
                                   short="File case sai định dạng"))
        else:
            p.checks.append(_check("Đủ file cảnh", "pass", f"{len(docs)} file đúng định dạng {SHOP2_CASES_SCHEMA}."))
        taken = [n for n in docs if (self._root() / "eval" / n).exists()]
        if taken:
            p.checks.append(_check("Tên bộ case", "fail", f"Lab đã có eval/{', eval/'.join(taken)}.",
                                   "Bộ case không ghi đè: đổi tên file trong kho, hoặc xóa bộ cũ trước.",
                                   short="Lab đã có bộ case cùng tên"))
        if task is not None and task.id != FR2_TASK:
            p.checks.append(_check("Tác vụ chạy được kịch bản", "fail", f"Bộ case FR2 chỉ chạy với tác vụ {FR2_TASK}.",
                                   short="Bộ case FR2 chỉ cho tác vụ shop2"))
        return p

    @staticmethod
    def _k2(m: dict, task: Any, robot: Any) -> ImportCheck:
        title = "Kịch bản ↔ robot của tác vụ"
        if task is None:
            return _check(title, "none", "Chọn tác vụ để kiểm.", key="K2")
        want = _emb_key(getattr(robot, "embodiment", None))
        got = m.get("embodiment")
        if not got:
            return _check(title, "warn", "manifest.json không ghi robot đã dùng (trường embodiment), app coi là robot của "
                          "tác vụ.", key="K2")
        if want and got != want:
            return _check(title, "fail", f"Kịch bản sinh cho robot {got}, còn tác vụ dùng robot {want}.",
                          "Nhập vào tác vụ của đúng robot đó.", key="K2", short="Kịch bản sinh cho robot khác")
        return _check(title, "pass", f"embodiment trong manifest là {got}, trùng robot của tác vụ.", key="K2")

    @staticmethod
    def _k4(m: dict, task: Any) -> ImportCheck:
        title = "Kịch bản ↔ gói mô phỏng"
        if task is None:
            return _check(title, "none", "Chọn tác vụ để kiểm.", key="K4")
        current = f"{m.get('map')}+{m.get('fc_version')}+{sl.SIM_REVISION}+{sl.TRIAL_RULE_VERSION}"
        got = m.get("sim_version")
        if not got:
            return _check(title, "warn", "manifest.json không ghi bản mô phỏng (trường sim_version): chưa chắc cảnh sinh lại "
                          "giống hệt.", key="K4")
        if got != current:
            return _check(title, "fail", "Kịch bản sinh bằng một bản mô phỏng khác với bản tác vụ đang dùng.",
                          "Kết quả sẽ không so được với các lượt khác: sinh lại kịch bản bằng nút Sinh kịch bản của trang này.",
                          key="K4", short="Khác bản mô phỏng của tác vụ")
        return _check(title, "pass", f"Cùng phiên bản mô phỏng {got}.", key="K4")

    def _k3_scenario(self, task: Any, split: str, span: tuple[int, int] | None) -> ImportCheck:
        title = "Kịch bản ↔ dataset của tác vụ"
        if task is None:
            return _check(title, "none", "Chọn tác vụ để kiểm.", key="K3")
        if span is None:
            return _check(title, "none", "Không tính được dải seed của kịch bản.", key="K3")
        datasets = self.reader.list_datasets(task=task.id)
        unknown = [d.id for d in datasets if d.seed_first is None or d.seed_last is None]
        hits = [(d.id, _overlap(span, (d.seed_first, d.seed_last))) for d in datasets
                if d.seed_first is not None and d.seed_last is not None and _overlap(span, (d.seed_first, d.seed_last))]
        if hits:
            names = ", ".join(f"{i} ({_num(n)} cảnh)" for i, n in hits)
            if split == "test":
                return _check(title, "fail", f"Seed trùng dataset {names}: kịch bản test không được trùng cảnh train.",
                              "Sinh lại với seed_base khác.", key="K3", short="Trùng cảnh với dataset train")
            return _check(title, "warn", f"Trùng dataset {names}; các cảnh này bị loại khi chấm.", key="K3")
        if unknown:
            shown = ", ".join(unknown[:3]) + (f" và {len(unknown) - 3} dataset khác" if len(unknown) > 3 else "")
            return _check(title, "warn", f"Dataset {shown} không có dải seed: chưa biết có trùng cảnh không.", key="K3")
        if not datasets:
            return _check(title, "pass", "Tác vụ chưa có dataset nào để trùng cảnh.", key="K3")
        return _check(title, "pass", f"Không trùng cảnh với {len(datasets)} dataset của tác vụ.", key="K3")

    # --- checkpoint
    def _lab_dataset(self, name: str | None) -> Any:
        """Dataset trên lab mang tên mà train_config.json ghi (phần sau dấu /), không có thì None."""
        if not name:
            return None
        return next((d for d in self.reader.list_datasets() if d.id == name), None)

    @staticmethod
    def _checkpoint_run(repo_id: str) -> str:
        return f"hf_{_repo_name(repo_id)}"[:100]

    def _groot_meta(self, state: HfRepoState, token: str | None) -> tuple[dict[str, Any], list[ImportCheck]]:
        """Checkpoint GR00T gốc: số chiều đọc như indexer của lab (native_groot_dims), số bước từ trainer_state.json;
        weight là model.safetensors hoặc các phần mà model.safetensors.index.json liệt kê."""
        def obj(path: str) -> dict:
            v = self._json(state, path, token) if path in state.files else None
            return v if isinstance(v, dict) else {}

        cfg = obj("config.json") or obj("experiment_cfg/final_model_config.json")
        dims = native_groot_dims(cfg, obj("processor_config.json"), obj("statistics.json"))
        meta = dims | {"n_action_steps": None, "steps": _int(obj("trainer_state.json").get("global_step")),
                       "dataset_id": None, "robot_id": None}
        if "model.safetensors" in state.files:
            shards, missing = ["model.safetensors"], []
        else:
            wmap = obj("model.safetensors.index.json").get("weight_map")
            shards = sorted(set(wmap.values())) if isinstance(wmap, dict) else []
            missing = [f for f in shards if f not in state.files]
        if not shards or missing:
            what = (f"thiếu {', '.join(missing)}" if missing else
                    "không có model.safetensors hay model.safetensors.index.json")
            checks = [_check("Đủ file checkpoint", "fail", f"Checkpoint GR00T {what}.",
                             "Đẩy cả thư mục checkpoint-<step> (mọi phần model-*.safetensors) lên gốc kho rồi nhập lại.",
                             short="Thiếu file checkpoint")]
        else:
            checks = [_check("Đủ file checkpoint", "pass",
                             f"processor_config.json, statistics.json và {len(shards)} file weight.")]
        bundles = sorted(m.group(1) for f in state.files if (m := BUNDLE_RE.match(f)))
        meta["bundles"] = bundles
        taken = [b for b in bundles if (self._root() / "bundles" / b).exists()]
        if taken:
            checks.append(_check("Bundle ONNX", "fail", f"Lab đã có bundles/{', bundles/'.join(taken)}.",
                                 "App không ghi đè bundle cũ: đổi tên file trong kho, hoặc xóa bundle cũ trước.",
                                 short="Lab đã có bundle cùng tên"))
        elif bundles:
            checks.append(_check("Loại model", "pass", f"GR00T gốc, kèm bundle {', '.join(bundles)}: đánh giá FR2 "
                                                       "chạy bằng bundle này."))
        else:
            checks.append(_check("Loại model", "warn", "GR00T gốc, không kèm bundle ONNX: cần xuất bundle trước khi "
                                                       "đánh giá trên sim hay Jetson."))
        return meta, checks

    def _preview_checkpoint(self, state: HfRepoState, revision: str, task_id: str | None,
                            token: str | None) -> ImportPreview:
        """Liên kết là tác vụ (cho ra robot), như dataset và kịch bản. Dataset huấn luyện là tùy chọn: checkpoint thường
        train ở máy khác trên dữ liệu lab không có; có thì gắn để tách kết quả trong / ngoài phạm vi train."""
        groot = _is_groot(state.files)
        if groot:
            meta, file_checks = self._groot_meta(state, token)
        else:
            cfg = self._json(state, "config.json", token, required=True)
            if not isinstance(cfg, dict):
                raise StudioInvalidError("config.json phải là một object (type, input_features, output_features…).")
            tcfg = self._json(state, "train_config.json", token) if "train_config.json" in state.files else None
            meta, file_checks = checkpoint_meta(cfg, tcfg if isinstance(tcfg, dict) else {}), []
        mtype = meta["model_type"] or ""
        sd, ad, cams, steps = meta["state_dim"], meta["action_dim"], meta["cameras"], meta["steps"]
        run = self._checkpoint_run(state.repo_id)
        local_id = f"{run}/{steps if steps is not None else 0:06d}"
        from_meta = meta["dataset_id"]
        ds = self._lab_dataset(from_meta)
        task, linked = self._link_task(getattr(ds, "task_id", None), task_id)
        if ds is not None and (task is None or ds.task_id != task.id):
            ds = None  # dataset của tác vụ khác: không gắn, tránh tách phạm vi theo dữ liệu không liên quan
        parts = [mtype or "?", f"{sd or '?'} state / {ad or '?'} action", f"{len(cams)} camera"]
        if steps is not None:
            parts.append(f"{_num(steps)} bước")
        p = self._base("checkpoint", state, revision, local_id=local_id, title=f"{mtype or '?'} · {local_id}",
                       summary=" · ".join(parts), linked_from=linked)  # type: ignore[arg-type]
        robot = self._robot(getattr(task, "robot_id", None)) if task else None
        if task is not None:
            p.task_id, p.task_name, p.robot_id = task.id, task.name, task.robot_id
            p.embodiment = _emb_key(getattr(robot, "embodiment", None))
            p.dataset_id = ds.id if ds is not None else None
        else:
            p.missing_link = "Chọn tác vụ mà checkpoint này làm: app kiểm số chiều và camera với robot của tác vụ."

        missing = [f for f in CKPT_REQUIRED if f not in state.files]
        if groot:
            p.checks.extend(file_checks)
        elif missing:
            p.checks.append(_check("Đủ file checkpoint", "fail", f"Kho thiếu {', '.join(missing)} ở gốc.",
                                   "Đẩy thư mục pretrained_model/ của checkpoint lên gốc kho rồi nhập lại.",
                                   short="Thiếu file checkpoint"))
        else:
            n = sum(1 for f in state.files if "/" not in f and CKPT_FILE_RE.match(f))
            p.checks.append(_check("Đủ file checkpoint", "pass", f"config.json, model.safetensors và {n - 2} file kèm."))
        if groot:
            pass  # loại model (GR00T gốc, có bundle hay không) đã kiểm trong _groot_meta
        elif not mtype:
            p.checks.append(_check("Loại model", "fail", "config.json không ghi type.",
                                   "Lưu checkpoint bằng LeRobot (policy.save_pretrained) để config.json có type.",
                                   short="config.json không ghi loại model"))
        elif mtype in MODEL_TYPES:
            p.checks.append(_check("Loại model", "pass", f"{mtype}: lab đánh giá được."))
        else:
            p.checks.append(_check("Loại model", "warn",
                                   f"Lab chưa train {mtype}: nhập được, nhưng đánh giá có thể chưa chạy được."))
        if (self.paths.outputs / run).exists():
            p.checks.append(_check("Tên checkpoint", "fail", f"Lab đã có run '{run}'.",
                                   "App không ghi đè checkpoint cũ: đổi tên kho, hoặc xóa run cũ trước.",
                                   short=f"Lab đã có run {run}"))
        p.checks.append(self._k1_checkpoint(task, robot, sd, ad, cams))
        p.checks.append(self._train_dataset_check(task, ds, from_meta))
        # dataset chỉ ghi khi lab có (đã kiểm ở trên), không phải tên dataset ở máy train
        p._meta = meta | {"dataset_id": p.dataset_id, "robot_id": p.robot_id}
        return p

    @staticmethod
    def _train_dataset_check(task: Any, ds: Any, from_meta: str | None) -> ImportCheck:
        title = "Dataset huấn luyện"
        if ds is not None:
            return _check(title, "pass", f"Train trên {ds.id}, có trên lab: kết quả tách được trong / ngoài phạm vi train.")
        if task is None:
            return _check(title, "none", "Chọn tác vụ trước.")
        what = (f"train_config.json ghi dataset \"{from_meta}\" mà lab chưa có" if from_meta else
                "Kho không cho biết dataset huấn luyện")
        return _check(title, "warn", f"{what}: vẫn nhập được, nhưng kết quả không tách được trong / ngoài phạm vi train.")

    @staticmethod
    def _k1_checkpoint(task: Any, robot: Any, sd: int | None, ad: int | None, cams: list[str]) -> ImportCheck:
        title = "Checkpoint ↔ robot"
        if task is None:
            return _check(title, "none", "Chọn tác vụ để kiểm với robot của tác vụ.", key="K1")
        if robot is None:
            return _check(title, "none", f"Tác vụ {task.id} chưa có robot trên lab: chưa kiểm được số chiều.", key="K1")
        emb = robot.embodiment if isinstance(robot.embodiment, dict) else None
        want_cams = sorted(emb.get("cameras") or {}) if emb and isinstance(emb.get("cameras"), dict) else list(
            robot.cameras or [])
        bad = []
        if robot.state_dim and sd and sd != robot.state_dim:
            bad.append(f"state {sd} chiều, robot {robot.state_dim}")
        if robot.action_dim and ad and ad != robot.action_dim:
            bad.append(f"action {ad} chiều, robot {robot.action_dim}")
        cam_missing = [c for c in want_cams if c not in cams]
        if cam_missing:
            bad.append(f"thiếu camera {', '.join(cam_missing)}")
        if bad:
            return _check(title, "fail", f"Không khớp robot {robot.id}: {'; '.join(bad)}.",
                          "Chọn tác vụ của đúng robot mà checkpoint đã train, hoặc chọn kho khác.", key="K1",
                          short="Checkpoint không khớp robot")
        if not sd or not ad:
            return _check(title, "warn", "config.json không ghi số chiều state / action: chưa so được với robot.",
                          key="K1")
        cam_text = f" Camera {', '.join(cams)}." if cams else ""
        return _check(title, "pass", f"{sd} state / {ad} action, khớp robot {robot.id}.{cam_text}", key="K1")

    # ------------------------------------------------------------------------------------------ nhập
    def run(self, req: ImportRequest, *, email: str | None) -> ImportRecord:
        if needs_data_consent(req.repo) and not req.data_consent:  # quy định dữ liệu: kiểm trước khi đọc kho
            raise StudioInvalidError("Kho ngoài tổ chức GraspTransfer: đánh dấu xác nhận quyền sử dụng dữ liệu rồi nhập lại.")
        token = self.token_for(email)
        state = self._state(req.kind, req.repo, req.commit, token)
        if state.sha != req.commit:
            raise StudioConflictError("Commit đã đổi so với lúc xem trước: xem trước lại.")
        p = self._preview(req.kind, state, req.commit, req.task_id, token)
        if not p.can_import:
            blocked = next((c for c in p.checks if c.result == "fail"), None)
            raise StudioConflictError(f"Chưa nhập được: {blocked.title}: {blocked.detail}" if blocked else
                                      "Chưa nhập được: chọn tác vụ trước.")
        place = {"robot": self._place_robot, "dataset": self._place_dataset, "scenario": self._place_scenario,
                 "checkpoint": self._place_checkpoint}
        local_id = place[req.kind](state, p, token)
        checks = list(p.checks)
        if p.needs_consent:  # lời xác nhận đi cùng bản ghi nhập: ai, lúc nào, cho kho nào
            checks.append(_check("Quyền dữ liệu", "pass", f"{email or 'Người nhập'} xác nhận: {CONSENT_TEXT}"))
        record = ImportRecord(kind=req.kind, local_id=local_id, repo=state.repo_id, commit=state.sha, task_id=p.task_id,
                              embodiment=p.embodiment, imported_by=email, imported_at=_now(), checks=checks,
                              meta=p._meta)
        self._save(record)
        return record

    def _fetch(self, state: HfRepoState, token: str | None, incoming: Path) -> Path:
        incoming.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix="hf-", dir=incoming))
        try:
            self._download(state.repo_id, revision=state.sha, repo_type=state.repo_type, local_dir=stage, token=token)
        except Exception as exc:
            shutil.rmtree(stage, ignore_errors=True)
            raise StudioInvalidError(f"Không tải được kho {state.repo_id}: {exc}") from exc
        shutil.rmtree(stage / ".cache", ignore_errors=True)  # thư mục đệm của snapshot_download
        return stage

    def _place_robot(self, state: HfRepoState, p: ImportPreview, token: str | None) -> str:
        design = self.paths.design
        robot_id = p.local_id
        target = design / robot_id
        if target.exists():
            raise StudioConflictError(f"design/{robot_id} đã có: xem trước lại.")
        stage = self._fetch(state, token, design / ".incoming")
        try:
            emb = yaml.safe_load((stage / "embodiment.yaml").read_text(encoding="utf-8"))
            urdf = str(emb["urdf"])
            root = parse_urdf((stage / urdf).read_text(encoding="utf-8", errors="replace"))
            usd = emb.get("usd") if emb.get("usd") and str(emb["usd"]).lower().endswith(USD) and (
                stage / str(emb["usd"])).is_file() else None
            spaces = [j for g in (emb.get("joint_groups") or {}).values() if isinstance(g, list) for j in g]
            (stage / UPLOAD_MARKER).write_text(json.dumps(
                {"robot_id": robot_id, "uploaded_at": _now(), "source": f"hf:{state.repo_id}@{state.sha}"}),
                encoding="utf-8")
            stage.rename(target)
            stage = None
        finally:
            if stage is not None:
                shutil.rmtree(stage, ignore_errors=True)
        cams = emb.get("cameras")
        data = {"id": robot_id, "name": str(emb.get("name") or emb.get("id") or robot_id), "kind": emb.get("kind") or "arm",
                "status": "design", "description": emb.get("description"), "design_dir": robot_id, "urdf": urdf,
                "state_dim": len(spaces) or moving_joints(root) or None, "action_dim": len(spaces) or None,
                "cameras": list(cams) if isinstance(cams, dict | list) else [],
                "notes": f"Nhập từ Hugging Face {state.repo_id}@{state.sha[:7]}"}
        if usd:
            data["usd"] = usd
        try:
            self.manager.create_robot(data, require_usd=False)
        except Exception:
            shutil.rmtree(target, ignore_errors=True)
            raise
        return robot_id

    def _place_dataset(self, state: HfRepoState, p: ImportPreview, token: str | None) -> str:
        target = self.paths.datasets / p.local_id
        if target.exists():
            raise StudioConflictError(f"Dataset '{p.local_id}' đã có: xem trước lại.")
        stage = self._fetch(state, token, self.paths.datasets.parent / ".incoming")
        try:
            if not any(f.suffix == ".parquet" for f in (stage / "data").rglob("*")) if (stage / "data").is_dir() else True:
                raise StudioInvalidError("Kho không có file parquet nào trong data/.")
            try:
                stats = json.loads((stage / "meta" / "stats.json").read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise StudioInvalidError("Kho thiếu meta/stats.json hoặc file không đọc được.") from exc
            dc = check_dataset(p.local_id, stats)
            if dc.status == "fail":
                raise StudioInvalidError(f"Kiểm tra dữ liệu không đạt: {dc.reason}")
            origin_path = stage / ORIGIN_FILE
            try:
                origin = json.loads(origin_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                origin = {}
            origin = origin if isinstance(origin, dict) else {}
            if origin.get("split") not in SPLIT_SEEDS:
                origin["split"] = "train"
            origin.setdefault("seed_first", None)
            origin.setdefault("seed_last", None)
            origin.update({"task_id": p.task_id, "source": "hf", "embodiment": p.embodiment,
                           "hf": {"repo": state.repo_id, "commit": state.sha}})
            origin_path.parent.mkdir(parents=True, exist_ok=True)
            origin_path.write_text(json.dumps(origin, ensure_ascii=False, indent=1), encoding="utf-8")
            target.parent.mkdir(parents=True, exist_ok=True)
            stage.rename(target)
            stage = None
        finally:
            if stage is not None:
                shutil.rmtree(stage, ignore_errors=True)
        self.index.reindex()
        return p.local_id

    def _place_scenario(self, state: HfRepoState, p: ImportPreview, token: str | None) -> str:
        if p.local_id.startswith("fr2/"):
            return self._place_fr2_cases(state, p, token)
        version, split = p.local_id.split("/", 1)
        base = self._root() / "benchmarks"
        target = base / sl.TASK / version / split
        if target.exists():
            raise StudioConflictError(f"Kịch bản {version} {split} đã có: xem trước lại.")
        stage = self._fetch(state, token, base / ".incoming")
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            stage.rename(target)
            stage = None
        finally:
            if stage is not None:
                shutil.rmtree(stage, ignore_errors=True)
        return p.local_id

    def _place_fr2_cases(self, state: HfRepoState, p: ImportPreview, token: str | None) -> str:
        target = self._root() / "eval"
        stage = self._fetch(state, token, self._root() / ".incoming")
        try:
            names = sorted(f.name for f in (stage / "cases").glob("*.json") if FR2_CASES_RE.match(f"cases/{f.name}"))
            taken = [n for n in names if (target / n).exists()]
            if not names or taken:
                raise StudioConflictError(f"Lab đã có eval/{taken[0]}: xem trước lại." if taken else
                                          "Kho tải về không có cases/*.json.")
            target.mkdir(parents=True, exist_ok=True)
            for n in names:
                shutil.move(str(stage / "cases" / n), str(target / n))
        finally:
            shutil.rmtree(stage, ignore_errors=True)
        return p.local_id

    def _place_groot(self, state: HfRepoState, p: ImportPreview, token: str | None) -> str:
        """Đặt như run GR00T của lab (`outputs/<run>/checkpoint-<step>`, indexer đọc thẳng), bundle ONNX vào bundles/,
        rồi ghi `results/train_<run>.json` như checkpoint LeRobot."""
        run, step = p.local_id.split("/", 1)
        run_dir = self.paths.outputs / run
        if run_dir.exists():
            raise StudioConflictError(f"Run '{run}' đã có: xem trước lại.")
        root = self._root()
        stage = self._fetch(state, token, root / ".incoming")
        placed: list[Path] = []
        try:
            files = [f for f in stage.rglob("*") if f.is_file() and GROOT_KEEP_RE.match(f.relative_to(stage).as_posix())]
            bundles = [f for f in (stage / "bundle").glob("*.zip") if BUNDLE_RE.match(f"bundle/{f.name}")]
            if not all((stage / f).is_file() for f in GROOT_FILES):
                raise StudioInvalidError("Kho tải về thiếu processor_config.json hoặc statistics.json.")
            if any((root / "bundles" / b.name).exists() for b in bundles):
                raise StudioConflictError("Lab đã có bundle cùng tên: xem trước lại.")
            ck = run_dir / f"checkpoint-{step}"
            try:
                for f in files:
                    dest = ck / f.relative_to(stage)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(f), str(dest))
                for b in bundles:
                    (root / "bundles").mkdir(parents=True, exist_ok=True)
                    shutil.move(str(b), str(root / "bundles" / b.name))
                    placed.append(root / "bundles" / b.name)
                (run_dir / HF_CKPT_MARKER).write_text(json.dumps(
                    {"repo": state.repo_id, "commit": state.sha, "task_id": p.task_id, "robot_id": p.robot_id,
                     "dataset_id": p.dataset_id, "bundles": [b.name for b in bundles], "at": _now()}, indent=2),
                    encoding="utf-8")
                self.paths.results.mkdir(parents=True, exist_ok=True)
                (self.paths.results / f"train_{run}.json").write_text(json.dumps(
                    {"run": run, "model": "groot", "dataset": p.dataset_id, "task": p.task_id, "robot": p.robot_id,
                     "steps": int(step), "finished": True, "source": f"hf:{state.repo_id}@{state.sha}"}, indent=2),
                    encoding="utf-8")
            except Exception:
                shutil.rmtree(run_dir, ignore_errors=True)
                for b in placed:
                    b.unlink(missing_ok=True)
                raise
        finally:
            shutil.rmtree(stage, ignore_errors=True)
        self.index.reindex()
        return p.local_id

    def _place_checkpoint(self, state: HfRepoState, p: ImportPreview, token: str | None) -> str:
        """Đặt như gói nộp (`outputs/<run>/checkpoints/<step>/pretrained_model`), rồi ghi `results/train_<run>.json`:
        robot của tác vụ (index gắn cho checkpoint khi không có dataset trên lab), tác vụ, và dataset nếu có."""
        if _is_groot(state.files):
            return self._place_groot(state, p, token)
        run, step = p.local_id.split("/", 1)
        run_dir = self.paths.outputs / run
        if run_dir.exists():
            raise StudioConflictError(f"Run '{run}' đã có: xem trước lại.")
        stage = self._fetch(state, token, self._root() / ".incoming")  # không đặt trong outputs/: index coi là run
        try:
            files = [f for f in stage.iterdir() if f.is_file() and CKPT_FILE_RE.match(f.name)]
            if not all((stage / f).is_file() for f in CKPT_REQUIRED):
                raise StudioInvalidError("Kho tải về thiếu config.json hoặc model.safetensors.")
            try:
                mtype = json.loads((stage / "config.json").read_text(encoding="utf-8")).get("type")
            except (OSError, ValueError, AttributeError) as exc:
                raise StudioInvalidError("config.json không đọc được.") from exc
            pm = run_dir / "checkpoints" / step / "pretrained_model"
            pm.mkdir(parents=True)
            try:
                for f in files:
                    shutil.move(str(f), str(pm / f.name))
                (run_dir / HF_CKPT_MARKER).write_text(json.dumps(
                    {"repo": state.repo_id, "commit": state.sha, "task_id": p.task_id, "robot_id": p.robot_id,
                     "dataset_id": p.dataset_id, "at": _now()}, indent=2),
                    encoding="utf-8")
                results = self.paths.results
                results.mkdir(parents=True, exist_ok=True)
                (results / f"train_{run}.json").write_text(json.dumps(
                    {"run": run, "model": mtype, "dataset": p.dataset_id, "task": p.task_id, "robot": p.robot_id,
                     "steps": int(step), "finished": True,
                     "source": f"hf:{state.repo_id}@{state.sha}"}, indent=2), encoding="utf-8")
            except Exception:
                shutil.rmtree(run_dir, ignore_errors=True)
                raise
        finally:
            shutil.rmtree(stage, ignore_errors=True)
        self.index.reindex()
        return p.local_id

    # ------------------------------------------------------------------------------------------ bản ghi
    def _save(self, r: ImportRecord) -> None:
        self._records_cache, self._task_cache = {}, None  # lượt ghi của chính máy này: đọc lại ngay, không chờ hết 30 s
        checks = json.dumps([c.model_dump() for c in r.checks], ensure_ascii=False)
        meta = json.dumps(r.meta, ensure_ascii=False) if r.meta else None
        with self._db.session() as con:
            con.execute(
                "INSERT INTO hf_import (kind, local_id, repo, commit_sha, task_id, embodiment, imported_by, imported_at,"
                " checks, meta) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT (kind, local_id) DO UPDATE SET"
                " repo=excluded.repo, commit_sha=excluded.commit_sha, task_id=excluded.task_id,"
                " embodiment=excluded.embodiment, imported_by=excluded.imported_by,"
                " imported_at=excluded.imported_at, checks=excluded.checks, meta=excluded.meta",
                (r.kind, r.local_id, r.repo, r.commit, r.task_id, r.embodiment, r.imported_by, r.imported_at, checks,
                 meta))

    def checkpoint_task(self, model_id: str) -> str | None:
        """Tác vụ người nhập đã chọn cho checkpoint nhập từ Hugging Face (None nếu không phải checkpoint nhập). Đọc lại
        bảng `hf_import` tối đa 30 s một lần: màn Workflow hỏi cho từng checkpoint mỗi lần tải."""
        now = time.monotonic()
        cache = getattr(self, "_task_cache", None)
        if cache is None or now - cache[0] > 30:
            try:
                tasks = {r.local_id: r.task_id for r in self.records("checkpoint") if r.task_id}
            except Exception:  # Neon tạm không đọc được: giữ bảng cũ (nếu có), không làm hỏng màn bằng chứng
                tasks = cache[1] if cache else {}
            cache = (now, tasks)
            self._task_cache = cache
        return cache[1].get(model_id)

    def records(self, kind: ImportKind | None = None) -> list[ImportRecord]:
        """Bản ghi nhập, đọc lại bảng tối đa 30 s một lần cho mỗi loại. Kiểm tra tĩnh hỏi cho từng checkpoint (robot và
        dataset đã nhập), màn Workflow và `/api/reviews` kiểm mọi checkpoint mỗi lần tải: không cache thì mỗi lần là một
        kết nối Neon mới (~250 ms), 13/12 làm `/api/reviews` mất 16 s với 16 checkpoint. Máy khác nhập thêm thì thấy
        sau tối đa 30 s; máy này nhập thì `_save` xóa cache."""
        now = time.monotonic()
        cache: dict = getattr(self, "_records_cache", None) or {}
        hit = cache.get(kind)
        if hit is not None and now - hit[0] <= 30:
            return list(hit[1])
        out = self._read_records(kind)
        cache[kind] = (now, out)
        self._records_cache = cache
        return list(out)

    def refresh(self) -> None:
        """Bỏ cache để lần đọc sau lấy thẳng từ bảng (sau lượt ghi không đi qua service, vd. backfill)."""
        self._records_cache, self._task_cache = {}, None

    def _read_records(self, kind: ImportKind | None) -> list[ImportRecord]:
        sql, args = "SELECT * FROM hf_import", ()
        if kind:
            sql, args = sql + " WHERE kind=?", (kind,)
        with self._db.session() as con:
            rows = [dict(r) for r in con.execute(sql + " ORDER BY imported_at DESC", args).fetchall()]
        return [ImportRecord(kind=r["kind"], local_id=r["local_id"], repo=r["repo"], commit=r["commit_sha"],
                             task_id=r["task_id"], embodiment=r["embodiment"], imported_by=r["imported_by"],
                             imported_at=r["imported_at"], checks=json.loads(r["checks"] or "[]"),
                             meta=json.loads(r.get("meta") or "{}")) for r in rows]


def _checkpoint_folder(files: Any, step: str) -> str | None:
    """Thư mục chứa config.json của checkpoint `step`: gốc kho (cách nhập hiện nay), hoặc `…/<step>/pretrained_model/`
    (kho đẩy cả cây outputs/ hay thư mục bước, như các lần nhập cũ). Trả tiền tố đường dẫn ("" là gốc), None nếu không có."""
    if "config.json" in files:
        return ""
    nested = sorted(f[: -len("config.json")] for f in files if f.endswith("/pretrained_model/config.json"))
    exact = [f for f in nested if f == f"{step}/pretrained_model/" or f.endswith(f"/{step}/pretrained_model/")]
    if exact:
        return exact[0]
    return nested[0] if len(nested) == 1 else None


def backfill_checkpoint_meta(db: SqlBackend, *, token: str | None, apply: bool,
                             resolve: Callable[..., HfRepoState] = resolve_repo,
                             read_file: Callable[..., bytes | None] = read_repo_file) -> list[tuple[str, dict | str]]:
    """Điền `meta` cho checkpoint nhập trước khi có cột đó: đọc config.json / train_config.json ở đúng commit đã ghim.

    Trả từng dòng (local_id, meta hoặc câu lỗi). `apply=False` chỉ đọc. Bản ghi đã có meta thì bỏ qua. Dataset ghi theo
    train_config.json; indexer chỉ gắn khi lab có dataset đó."""
    with db.session() as con:
        rows = [dict(r) for r in con.execute(
            "SELECT local_id, repo, commit_sha FROM hf_import WHERE kind='checkpoint' AND (meta IS NULL OR meta='')"
            " ORDER BY imported_at").fetchall()]
    out: list[tuple[str, dict | str]] = []
    for r in rows:
        try:
            state = resolve(r["repo"], r["commit_sha"], REPO_TYPES["checkpoint"], token=token)
            step = r["local_id"].rsplit("/", 1)[-1]
            folder = _checkpoint_folder(state.files, step)
            if folder is None:
                raise ValueError(f"kho không có config.json (gốc kho hoặc {step}/pretrained_model/)")
            raw = read_file(state, folder + "config.json", token=token)
            if raw is None:
                raise ValueError(f"không đọc được {folder}config.json")
            cfg = json.loads(raw)
            traw = read_file(state, folder + "train_config.json", token=token)
            tcfg = json.loads(traw) if traw else {}
            meta = checkpoint_meta(cfg if isinstance(cfg, dict) else {}, tcfg if isinstance(tcfg, dict) else {})
        except Exception as exc:  # một kho lỗi (mất quyền, bị xóa) không chặn các kho khác
            out.append((r["local_id"], f"{type(exc).__name__}: {exc}"))
            continue
        if apply:
            with db.session() as con:
                con.execute("UPDATE hf_import SET meta=? WHERE kind='checkpoint' AND local_id=?",
                            (json.dumps(meta, ensure_ascii=False), r["local_id"]))
        out.append((r["local_id"], meta))
    return out
