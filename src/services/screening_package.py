"""Gói sàng lọc (spec 005, US6): xuất ở máy kỹ sư, nhận ở lab server.

Xuất: checkpoint `pretrained_model/` của model + kết quả sàng lọc đã có trên máy này (cổng 1, test sim, FR3, cổng 2) +
manifest có sha256 từng file.

Nhận (chỉ instance `lab`):
1. Mở zip, chỉ chấp nhận `manifest.json` và `checkpoint/<tên>.json|.safetensors` (không thư mục con, không `..`); giới
   hạn số file và tổng dung lượng giải nén.
2. Kiểm sha256 từng file và sha256 cả checkpoint với manifest; sai, thừa hay thiếu file thì từ chối cả gói.
3. Đặt checkpoint vào `outputs/<run>/checkpoints/<step>/pretrained_model` để lab tự chạy cổng 1 / test sim / cổng 2:
   - lab đã có đúng bước đó: cùng sha256 thì dùng lại (`existing`), khác thì 409;
   - lab có run cùng tên mà không phải từ gói nộp (không có `SUBMITTED.json`): 409, kỹ sư đổi tên run;
4. Kết quả của máy kỹ sư lưu ở `submissions/<id>/` (không vào `results/`), nên không được tính là bằng chứng của lab.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import zipfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

from pydantic import ValidationError

from src.models.submission import (
    PACKAGE_SCHEMA,
    CheckpointFile,
    PackageManifest,
    PackageScreening,
    PackageSource,
    Submission,
    SubmissionDetail,
)
from src.models.training import StudioConflictError, StudioInvalidError
from src.services.flow_jobs import DeviceConfig
from src.services.studio_db import StudioPaths

RUN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,119}$")
STEP_RE = re.compile(r"^\d{1,12}$")
SUB_RE = re.compile(r"^sub-\d{8}-\d{6}-[0-9a-f]{8}$")
ALLOWED_SUFFIX = (".json", ".safetensors")
REQUIRED_FILES = ("config.json", "model.safetensors")
MAX_FILES = 64
MARKER = "SUBMITTED.json"
CHUNK = 1 << 20


class _Repo(Protocol):
    def get_model(self, model_id: str) -> Any: ...
    def list_evals(self, kind=None, model=None, task=None, level=None, split=None) -> list[Any]: ...


class _Index(Protocol):
    def reindex(self) -> Any: ...


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def checkpoint_sha256(files: list[CheckpointFile]) -> str:
    """Một mã cho cả checkpoint: không phụ thuộc thứ tự file trong zip."""
    lines = "".join(f"{f.name} {f.sha256}\n" for f in sorted(files, key=lambda f: f.name))
    return hashlib.sha256(lines.encode()).hexdigest()


def _checkpoint_files(pm: Path) -> list[CheckpointFile]:
    out = []
    for p in sorted(pm.iterdir()):
        if p.is_file() and p.suffix in ALLOWED_SUFFIX:
            out.append(CheckpointFile(name=p.name, size=p.stat().st_size, sha256=file_sha256(p)))
    return out


def _dump(x: Any) -> dict:
    return x.model_dump(mode="json") if hasattr(x, "model_dump") else dict(x)


def _code_version(repo_root: Path) -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=repo_root, capture_output=True, text=True,
                           timeout=5, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return (r.stdout.strip() or None) if r.returncode == 0 else None


class ScreeningPackageService:
    def __init__(self, paths: StudioPaths, repository: _Repo, index: _Index, *, gate1=None, reports=None, gate2=None,
                 device: DeviceConfig | None = None, max_bytes: int = 4 << 30, repo_root: Path | None = None):
        self.paths = paths
        self.repository = repository
        self.index = index
        self.gate1 = gate1
        self.reports = reports
        self.gate2 = gate2
        self.device = device or DeviceConfig()
        self.max_bytes = max_bytes
        self.repo_root = repo_root or Path(__file__).resolve().parents[2]

    # ------------------------------------------------------------------------------------------ thư mục
    def _base(self) -> Path:
        d = self.paths.require_root() / "submissions"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _tmp(self, kind: str) -> Path:
        d = self._base() / f".{kind}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def incoming_path(self) -> str:
        fd, name = tempfile.mkstemp(prefix="upload-", suffix=".zip", dir=self._tmp("incoming"))
        os.close(fd)
        return name

    # ------------------------------------------------------------------------------------------ xuất
    def _screening(self, model_id: str) -> PackageScreening:
        s = PackageScreening()
        if self.gate1 is not None:
            try:
                g = self.gate1.check(model_id)
                s.gate1 = _dump(g) if g is not None else None
            except Exception:  # noqa: BLE001 - cổng 1 lỗi không chặn xuất gói; gói ghi là chưa có
                s.gate1 = None
        s.sim = [_dump(e) for e in self.repository.list_evals(model=model_id)]
        if self.reports is not None:
            s.fr3 = [_dump(r) for r in self.reports.list_reports(model_id=model_id)]
        if self.gate2 is not None:
            s.gate2 = [_dump(r) for r in self.gate2.list_runs(model_id)]
        return s

    def export_package(self, model_id: str) -> tuple[str, str]:
        detail = self.repository.get_model(model_id)
        if detail is None:
            raise LookupError(f"model '{model_id}' không tồn tại")
        m = detail.model
        if not m.path:
            raise StudioInvalidError(f"model '{model_id}' không có checkpoint trên máy này")
        if not (m.run_id and RUN_RE.match(m.run_id) and STEP_RE.match(str(m.checkpoint or ""))):
            raise StudioInvalidError(f"model '{model_id}' không phải checkpoint của một run huấn luyện: chưa xuất gói được")
        pm = self.paths.require_root() / m.path
        if not (pm / "config.json").is_file() or not (pm / "model.safetensors").is_file():
            raise StudioInvalidError(f"checkpoint của '{model_id}' thiếu config.json hoặc model.safetensors")
        files = _checkpoint_files(pm)
        manifest = PackageManifest(
            schema=PACKAGE_SCHEMA, model_id=model_id, run_id=m.run_id, step=str(m.checkpoint),
            model_type=m.model_type, dataset_id=m.dataset_id, robot_id=m.robot_id, created_at=_now(),
            source=PackageSource(instance_role=self.device.instance_role, device_label=self.device.device_label,
                                 code_version=_code_version(self.repo_root)),
            checkpoint=files, checkpoint_sha256=checkpoint_sha256(files), screening=self._screening(model_id),
        )
        outgoing = self._tmp("outgoing")
        for old in outgoing.glob("package-*.zip"):  # gói tạm của lần tải bị ngắt
            if time.time() - old.stat().st_mtime > 3600:
                old.unlink(missing_ok=True)
        fd, out = tempfile.mkstemp(prefix="package-", suffix=".zip", dir=outgoing)
        os.close(fd)
        with zipfile.ZipFile(out, "w") as z:
            z.writestr("manifest.json", manifest.model_dump_json(by_alias=True, indent=2),
                       compress_type=zipfile.ZIP_DEFLATED)
            for f in files:
                z.write(pm / f.name, f"checkpoint/{f.name}",
                        compress_type=zipfile.ZIP_STORED if f.name.endswith(".safetensors") else zipfile.ZIP_DEFLATED)
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", f"{m.run_id}_{m.checkpoint}")
        return out, f"screening_{safe}.zip"

    # ------------------------------------------------------------------------------------------ nhận
    def _read_manifest(self, z: zipfile.ZipFile) -> tuple[PackageManifest, dict[str, zipfile.ZipInfo]]:
        infos = z.infolist()
        if len(infos) > MAX_FILES + 1:
            raise StudioInvalidError(f"gói có {len(infos)} file, tối đa {MAX_FILES + 1}")
        if sum(i.file_size for i in infos) > self.max_bytes:
            raise StudioInvalidError("gói giải nén vượt giới hạn dung lượng")
        ckpt: dict[str, zipfile.ZipInfo] = {}
        manifest_info = None
        for i in infos:
            p = PurePosixPath(i.filename)
            if i.is_dir():
                continue
            if i.filename == "manifest.json":
                manifest_info = i
            elif len(p.parts) == 2 and p.parts[0] == "checkpoint" and p.suffix in ALLOWED_SUFFIX \
                    and RUN_RE.match(p.name) and "\\" not in i.filename:
                ckpt[p.name] = i
            else:
                raise StudioInvalidError(f"gói có file không được phép: {i.filename}")
        if manifest_info is None:
            raise StudioInvalidError("gói thiếu manifest.json")
        try:
            raw = json.loads(z.read(manifest_info).decode("utf-8"))
            if not isinstance(raw, dict) or raw.get("schema") != PACKAGE_SCHEMA:
                raise StudioInvalidError(f"manifest không phải {PACKAGE_SCHEMA}")
            manifest = PackageManifest.model_validate(raw)
        except (ValueError, ValidationError) as exc:
            if isinstance(exc, StudioInvalidError):
                raise
            raise StudioInvalidError(f"manifest.json không đọc được: {exc}") from exc
        if not RUN_RE.match(manifest.run_id) or not STEP_RE.match(manifest.step):
            raise StudioInvalidError("tên run hoặc bước checkpoint trong manifest không hợp lệ")
        if manifest.model_id != f"{manifest.run_id}/{manifest.step}":
            raise StudioInvalidError("model_id trong manifest không khớp run / bước")
        listed = {f.name for f in manifest.checkpoint}
        if listed != set(ckpt):
            raise StudioInvalidError(
                f"file checkpoint không khớp manifest (thiếu: {sorted(listed - set(ckpt))}, thừa: {sorted(set(ckpt) - listed)})")
        missing = [n for n in REQUIRED_FILES if n not in listed]
        if missing:
            raise StudioInvalidError(f"checkpoint thiếu {missing}")
        if checkpoint_sha256(manifest.checkpoint) != manifest.checkpoint_sha256:
            raise StudioInvalidError("checkpoint_sha256 trong manifest không khớp danh sách file")
        return manifest, ckpt

    def import_package(self, zip_path: str, *, submitted_by: str | None, note: str | None,
                       before_place: Callable[[str], None] | None = None) -> Submission:
        """`before_place(run_id)`: kiểm quyền trên run trước khi chép (spec 006); ném lỗi thì lab không giữ gì."""
        if self.device.instance_role != "lab":
            raise StudioInvalidError("máy này là máy local: nộp gói lên lab server, không phải máy này")
        src = Path(zip_path)
        staging = None
        try:
            try:
                z = zipfile.ZipFile(src)
            except zipfile.BadZipFile as exc:
                raise StudioInvalidError("file nộp không phải zip") from exc
            with z:
                manifest, ckpt = self._read_manifest(z)
                staging = Path(tempfile.mkdtemp(prefix="stage-", dir=self._tmp("incoming")))
                for f in manifest.checkpoint:
                    dest = staging / f.name
                    h = hashlib.sha256()
                    with z.open(ckpt[f.name]) as r, dest.open("wb") as w:
                        while chunk := r.read(CHUNK):
                            h.update(chunk)
                            w.write(chunk)
                    if h.hexdigest() != f.sha256:
                        raise StudioInvalidError(f"sha256 của {f.name} không khớp manifest: gói hỏng hoặc đã bị sửa")
            if before_place is not None:
                before_place(manifest.run_id)
            placement = self._place(manifest, staging)
            sid = f"sub-{time.strftime('%Y%m%d-%H%M%S')}-{manifest.checkpoint_sha256[:8]}"
            d = self._base() / sid
            try:
                d.mkdir()
            except FileExistsError as exc:
                raise StudioConflictError("gói này vừa được nhận; xem danh sách gói đã nộp") from exc
            ds = manifest.dataset_id
            record = Submission(
                id=sid, received_at=_now(), submitted_by=submitted_by, note=(note or "").strip()[:2000] or None,
                model_id=manifest.model_id, checkpoint_sha256=manifest.checkpoint_sha256, placement=placement,
                dataset_id=ds, dataset_on_lab=bool(ds) and (self.paths.datasets / ds).is_dir(),
                source=manifest.source, n_sim=len(manifest.screening.sim), n_fr3=len(manifest.screening.fr3),
                n_gate2=len(manifest.screening.gate2),
            )
            (d / "manifest.json").write_text(manifest.model_dump_json(by_alias=True, indent=2), encoding="utf-8")
            (d / "submission.json").write_text(record.model_dump_json(indent=2), encoding="utf-8")
        finally:
            if staging is not None:
                shutil.rmtree(staging, ignore_errors=True)
            src.unlink(missing_ok=True)
        if placement == "new":
            self.index.reindex()
        return record

    def _place(self, manifest: PackageManifest, staging: Path) -> str:
        run_dir = self.paths.outputs / manifest.run_id
        pm = run_dir / "checkpoints" / manifest.step / "pretrained_model"
        if pm.exists():
            have = _checkpoint_files(pm)
            if checkpoint_sha256(have) == manifest.checkpoint_sha256:
                return "existing"
            raise StudioConflictError(
                f"lab đã có {manifest.model_id} với nội dung khác: đổi tên run trên máy kỹ sư rồi xuất lại gói")
        if run_dir.exists() and not (run_dir / MARKER).is_file():
            raise StudioConflictError(
                f"lab đã có run '{manifest.run_id}' (không phải từ gói nộp): đổi tên run trên máy kỹ sư rồi xuất lại gói")
        pm.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(staging), str(pm))
        marker = run_dir / MARKER
        prev = json.loads(marker.read_text(encoding="utf-8")) if marker.is_file() else {"steps": {}}
        prev["steps"][manifest.step] = {"checkpoint_sha256": manifest.checkpoint_sha256, "at": _now()}
        marker.write_text(json.dumps(prev, indent=2), encoding="utf-8")
        return "new"

    # ------------------------------------------------------------------------------------------ đọc
    def _load(self, d: Path) -> SubmissionDetail | None:
        try:
            rec = json.loads((d / "submission.json").read_text(encoding="utf-8"))
            man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
            return SubmissionDetail.model_validate({**rec, "screening": man.get("screening") or {}})
        except (OSError, ValueError, ValidationError):
            return None

    def list_submissions(self, model_id: str | None = None) -> list[Submission]:
        base = self._base()
        out = []
        for d in sorted(base.iterdir(), reverse=True):
            if d.is_dir() and SUB_RE.match(d.name) and (s := self._load(d)) is not None:
                if model_id is None or s.model_id == model_id:
                    out.append(Submission.model_validate(s.model_dump(exclude={"screening"})))
        return out

    def get_submission(self, submission_id: str) -> SubmissionDetail | None:
        if not SUB_RE.match(submission_id):
            return None
        d = self._base() / submission_id
        return self._load(d) if d.is_dir() else None
