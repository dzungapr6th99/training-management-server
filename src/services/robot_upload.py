"""Thêm robot từ gói mô tả tải lên: zip (URDF + mesh, USD / embodiment.yaml nếu có) hoặc một file `.urdf`.

1. Chỉ giữ file thuộc loại mô tả robot (URDF, xacro, mesh, texture, USD, yaml); file khác (CMakeLists, launch, script…)
   bị bỏ qua và báo lại. Không giải nén ra ngoài thư mục đích (`..`, đường dẫn tuyệt đối), giới hạn số file và dung lượng.
2. URDF phải đọc được (XML, gốc `<robot>`, có link); không nhận DOCTYPE / ENTITY (chống bom thực thể XML). Chỉ có
   `.xacro` thì báo cần chuyển sang URDF trước (app không chạy xacro).
3. Mesh URDF tham chiếu mà gói không có: báo, không chặn (trình xem 3D sẽ thiếu mesh đó). Giải `package://<gói>/...` như
   trình xem: thư mục `<gói>` trên đường dẫn của file URDF, không thấy thì `<gói>` ngay ở thư mục robot.
4. Giải nén vào thư mục tạm trong design/, kiểm xong mới đổi tên thành `design/<id>`, rồi tạo robot (người dùng tạo).
   USD không bắt buộc: thiếu USD thì robot hiện được, xem 3D được, nhưng chưa chạy sim (chuyển bằng URDF importer của
   Isaac Sim rồi thêm sau).
"""

from __future__ import annotations

import json
import os
import posixpath
import re
import shutil
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

from src.models.training import RobotUploadResult, StudioConflictError, StudioInvalidError
from src.services.studio_db import StudioPaths
from src.services.studio_manage import UPLOAD_MARKER

KEEP = {".urdf", ".xacro", ".stl", ".dae", ".obj", ".mtl", ".png", ".jpg", ".jpeg", ".usd", ".usda", ".usdc", ".usdz",
        ".yaml", ".yml"}
USD = (".usd", ".usda", ".usdc", ".usdz")
MOVING = {"revolute", "prismatic", "continuous"}
MAX_FILES = 4000
ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,40}$")


def parse_urdf(text: str) -> ET.Element:
    if re.search(r"<!\s*(DOCTYPE|ENTITY)", text, re.I):
        raise StudioInvalidError("URDF có DOCTYPE / ENTITY: không nhận (bỏ khai báo đó đi)")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise StudioInvalidError(f"URDF không phải XML hợp lệ: {exc}") from exc
    if root.tag != "robot":
        raise StudioInvalidError(f"URDF phải có gốc <robot>, gặp <{root.tag}>")
    if root.find("link") is None:
        raise StudioInvalidError("URDF không có <link> nào")
    return root


def moving_joints(root: ET.Element) -> int:
    return sum(1 for j in root.iter("joint") if j.get("type") in MOVING)


def mesh_refs(root: ET.Element) -> list[str]:
    return sorted({m.get("filename") for m in root.iter("mesh") if m.get("filename")})


def resolve_mesh(ref: str, urdf_rel: PurePosixPath) -> PurePosixPath | None:
    """Đường dẫn mesh (tương đối thư mục robot) theo cách trình xem 3D giải; None nếu là URL / tuyệt đối."""
    if ref.startswith("package://"):
        pkg, _, rest = ref.removeprefix("package://").partition("/")
        segs = list(urdf_rel.parent.parts)
        base = PurePosixPath(*segs[: len(segs) - segs[::-1].index(pkg)]) if pkg in segs else PurePosixPath(pkg)
        raw = str(base / rest)
    elif "://" in ref or ref.startswith("/"):
        return None
    else:
        raw = str(urdf_rel.parent / ref)
    norm = posixpath.normpath(raw)
    return None if norm.startswith("..") else PurePosixPath(norm)


class RobotUploadService:
    def __init__(
        self,
        paths: StudioPaths,
        manager: Any,
        *,
        max_bytes: int = 1 << 30,
        hf_robots_repo: str | None = None,
        hf_token: str | None = None,
    ):
        self.paths = paths
        self.manager = manager
        self.max_bytes = max_bytes
        self.hf_robots_repo = (hf_robots_repo or "").strip() or None
        self.hf_token = (hf_token or "").strip() or None

    def incoming_path(self) -> str:
        d = self.paths.design / ".incoming"
        d.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix="robot-", suffix=".upload", dir=d)
        os.close(fd)
        return name

    # ------------------------------------------------------------------------------------------ giải nén
    def _unpack(self, src: Path, filename: str | None, dest: Path) -> tuple[list[str], list[str]]:
        """(file đã giữ, file bỏ qua) — đường dẫn tương đối, dạng posix."""
        kept, skipped = [], []
        if zipfile.is_zipfile(src):
            with zipfile.ZipFile(src) as z:
                infos = [i for i in z.infolist() if not i.is_dir()]
                if len(infos) > MAX_FILES:
                    raise StudioInvalidError(f"gói có {len(infos)} file, tối đa {MAX_FILES}")
                if sum(i.file_size for i in infos) > self.max_bytes:
                    raise StudioInvalidError("gói giải nén vượt giới hạn dung lượng")
                # Giữ nguyên cấu trúc, kể cả thư mục gốc duy nhất: đó thường là tên gói ROS mà `package://<gói>/` cần.
                names = [PurePosixPath(i.filename.replace("\\", "/")) for i in infos]
                for info, name in zip(infos, names, strict=True):
                    parts = name.parts
                    if not parts or any(p in ("..", "") or ":" in p for p in parts) or name.is_absolute():
                        raise StudioInvalidError(f"gói có đường dẫn không hợp lệ: {info.filename}")
                    rel = PurePosixPath(*parts)
                    if "__MACOSX" in parts or rel.name.startswith("._") or rel.name == ".DS_Store":
                        continue
                    if rel.suffix.lower() not in KEEP:
                        skipped.append(str(rel))
                        continue
                    out = dest.joinpath(*rel.parts)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(info) as r, out.open("wb") as w:
                        shutil.copyfileobj(r, w, 1 << 20)
                    kept.append(str(rel))
            return kept, skipped
        name = PurePosixPath((filename or "robot.urdf").replace("\\", "/")).name
        if not name.lower().endswith(".urdf"):
            raise StudioInvalidError("tải lên file .zip (URDF + mesh) hoặc một file .urdf")
        shutil.copyfile(src, dest / name)
        return [name], []

    def _pick(self, kept: list[str], want: str | None, exts: tuple[str, ...], label: str) -> str | None:
        cands = [k for k in kept if k.lower().endswith(exts)]
        if want:
            w = want.strip().replace("\\", "/").strip("/")
            if w not in cands:
                raise StudioInvalidError(f"không thấy {label} '{w}' trong gói (có: {', '.join(cands[:8]) or 'không có'})")
            return w
        if len(cands) > 1:
            raise StudioInvalidError(f"gói có {len(cands)} file {label}: chọn một ({', '.join(cands[:8])})")
        return cands[0] if cands else None

    # ------------------------------------------------------------------------------------------ chính
    def upload(self, src_path: str, *, robot_id: str, name: str | None, kind: str | None, description: str | None,
               filename: str | None = None, urdf: str | None = None, usd: str | None = None,
               state_dim: int | None = None, action_dim: int | None = None,
               cameras: list[str] | None = None) -> RobotUploadResult:
        src = Path(src_path)
        stage = None
        try:
            if not ID_RE.match(robot_id or ""):
                raise StudioInvalidError("id gồm chữ thường, số, _ hoặc - (2–41 ký tự)")
            design = self.paths.design
            target = design / robot_id
            if target.exists():
                raise StudioConflictError(
                    f"design/{robot_id} đã có trên đĩa (thư mục của robot khác hoặc chép tay): chọn id khác")
            (design / ".incoming").mkdir(parents=True, exist_ok=True)
            stage = Path(tempfile.mkdtemp(prefix="stage-", dir=design / ".incoming"))
            kept, skipped = self._unpack(src, filename, stage)
            urdf_rel = self._pick(kept, urdf, (".urdf",), "URDF")
            if urdf_rel is None:
                if any(k.lower().endswith(".xacro") for k in kept):
                    raise StudioInvalidError(
                        "gói chỉ có .xacro: chuyển sang URDF trước (vd. `xacro robot.urdf.xacro > robot.urdf`) rồi tải lại")
                raise StudioInvalidError("gói không có file .urdf")
            usd_rel = self._pick(kept, usd, USD, "USD")
            root = parse_urdf((stage / urdf_rel).read_text(encoding="utf-8", errors="replace"))
            joints = moving_joints(root)
            kept_set = set(kept)
            missing = []
            for ref in mesh_refs(root):
                p = resolve_mesh(ref, PurePosixPath(urdf_rel))
                if p is None or str(p) not in kept_set:
                    missing.append(ref)
            warnings = []
            if usd_rel is None:
                warnings.append("Chưa có USD: robot chưa chạy được trong sim. Chuyển URDF sang USD bằng URDF importer "
                                "của Isaac Sim rồi thêm vào design/" + robot_id + ".")
            if missing:
                warnings.append(f"{len(missing)} mesh URDF tham chiếu không có trong gói: trình xem 3D sẽ thiếu chúng.")
            if state_dim is None and action_dim is None and joints:
                warnings.append(f"State / action lấy theo số khớp chuyển động trong URDF ({joints}); sửa nếu khác.")
            (stage / UPLOAD_MARKER).write_text(
                json.dumps({"robot_id": robot_id, "uploaded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                            "source": filename}), encoding="utf-8")
            stage.rename(target)
            stage = None
            data = {
                "id": robot_id, "name": (name or root.get("name") or robot_id).strip(), "kind": kind or "other",
                "status": "design", "description": description, "design_dir": robot_id, "urdf": urdf_rel,
                "state_dim": state_dim or (joints or None), "action_dim": action_dim or (joints or None),
                "cameras": cameras or [], "notes": "Tải lên từ web",
            }
            if usd_rel:
                data["usd"] = usd_rel
            try:
                self.manager.create_robot(data, require_usd=False)
            except Exception:
                shutil.rmtree(target, ignore_errors=True)
                raise
            if self.hf_robots_repo:
                try:
                    from src.services.hf_sync import upload_artifact  # noqa: PLC0415

                    upload_artifact(
                        target,
                        self.hf_robots_repo,
                        repo_type="dataset",
                        path_in_repo=robot_id,
                        commit_message=f"Upload robot description: {robot_id}",
                        private=True,
                        token=self.hf_token,
                    )
                except Exception as exc:
                    warnings.append(f"Đã lưu robot ở máy chủ nhưng chưa đồng bộ được lên Hugging Face: {exc}")
            return RobotUploadResult(id=robot_id, design_dir=robot_id, urdf=urdf_rel, usd=usd_rel, joints=joints,
                                     files=len(kept), skipped=skipped[:200], missing_meshes=missing[:200],
                                     warnings=warnings)
        finally:
            if stage is not None:
                shutil.rmtree(stage, ignore_errors=True)
            src.unlink(missing_ok=True)
