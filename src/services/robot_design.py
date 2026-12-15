"""Đọc thiết kế robot cho màn Robot: phục vụ file URDF / mesh cho trình xem 3D, và so khớp giữa URDF, USD, ghi đè.

Vì sao tồn tại: URDF mô tả robot thật; USD là bản sim nạp, đã thêm drive và có thể chỉnh lệch khỏi URDF; `embodiment.yaml`
`sim_overrides` còn đổi giới hạn lúc chạy sim. Lệch giữa ba nguồn này không thấy được bằng mắt, nên đưa ra bảng.

Cách đọc USD (đơn giản hóa, không phải hợp thành USD đầy đủ): bắt đầu từ file USD của robot, đi theo `references`,
`payload`, `subLayers` sang các file `.usda` (dạng chữ), giá trị ở lớp đọc trước (mạnh hơn) thắng. File `.usd` nhị phân bị
bỏ qua và ghi vào `notes`. Chỉ đọc giới hạn khớp và drive góc; USD lưu góc theo độ nên đổi sang radian.
Thư viện chuẩn, không cần `pxr` (cùng cách với cổng 1, ADR-014).
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from src.models.review import StudioMetadataReader
from src.models.robot_design import RobotDesign, RobotJointRow, UrdfJoint, UsdJoint

# Ảnh của robot: file `preview.*` đặt trong thư mục robot (ảnh riêng, ưu tiên). Không có thì dùng ảnh chụp mô hình 3D mà
# trình duyệt đầu tiên dựng rồi gửi lên (`save_snapshot`), lưu ở `<data_root>/cache/robot-snapshots/`, để GPU chỉ dựng một
# lần. Ảnh chụp gắn với kích thước + thời điểm sửa của file URDF: URDF đổi thì ảnh cũ bỏ, trình duyệt dựng lại.
OWN_IMAGES = ("preview.png", "preview.jpg", "preview.jpeg", "preview.webp")
PNG_MAGIC = bytes([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])  # PNG file signature
MAX_SNAPSHOT_BYTES = 3 << 20
_SAFE_ID = re.compile(r"[^A-Za-z0-9_.-]+")

# File được phục vụ cho trình xem 3D: mô tả robot, mesh, texture. Không phục vụ file nào khác trong thư mục robot.
ASSET_SUFFIXES = {".urdf", ".xacro", ".stl", ".dae", ".obj", ".mtl", ".png", ".jpg", ".jpeg"}
MAX_LAYERS = 16
LIMIT_TOL = 1e-3  # rad
REL_TOL = 0.01

_PRIM = re.compile(r'^\s*(?:def|over|class)\b[^"]*"([^"]+)"')
# Giá trị số, có thể theo sau là khối metadata `(` hoặc comment `#` (góp ý bot #46: trước đây dòng như vậy bị bỏ qua im lặng).
_ATTR = re.compile(
    r"^\s*(?:custom\s+|uniform\s+)?(?:float|double)\s+([\w:]+)\s*=\s*([-+0-9.eE]+|inf|-inf)\s*(?:\(.*|#.*)?$"
)
_KEY_ASSIGN = re.compile(r"([\w:]+)(?:\.\w+)?\s*=")  # kể cả `<khóa>.timeSamples =`
_REF = re.compile(r"@([^@]+)@")
_REF_LINE = re.compile(r"\b(references|payload|subLayers)\b")

_USD_KEYS = {
    "physics:lowerLimit": "lower",
    "physics:upperLimit": "upper",
    "drive:angular:physics:maxForce": "max_force",
    "physxJoint:maxJointVelocity": "max_velocity",
    "drive:angular:physics:stiffness": "stiffness",
    "drive:angular:physics:damping": "damping",
}
_DEG = math.pi / 180.0
_PER_DEG = 180.0 / math.pi  # N·m/độ → N·m/rad


def _num(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _inside(base: Path, rel: str) -> Path | None:
    p = (base / rel).resolve()
    return p if p.is_relative_to(base.resolve()) else None


def read_urdf(path: Path) -> list[tuple[str, str, UrdfJoint]]:
    root = ET.parse(path).getroot()
    out = []
    for j in root.findall("joint"):
        lim = j.find("limit")
        joint = UrdfJoint()
        if lim is not None:
            joint = UrdfJoint(
                lower=_num(lim.get("lower")),
                upper=_num(lim.get("upper")),
                effort=_num(lim.get("effort")),
                velocity=_num(lim.get("velocity")),
            )
        out.append((str(j.get("name")), str(j.get("type")), joint))
    return out


def _layer_refs(text: str) -> list[str]:
    """Đường dẫn tới lớp khác: các `@...@` trên dòng có references / payload / subLayers (kể cả danh sách nhiều dòng)."""
    refs, collecting = [], False
    for line in text.splitlines():
        if _REF_LINE.search(line):
            collecting = True
        if collecting:
            refs += _REF.findall(line)
            if "]" in line or ("[" not in line and "@" in line):
                collecting = False
    return [r for r in refs if not r.startswith(("http:", "https:", "omniverse:"))]


def read_usd_layers(top: Path) -> tuple[dict[str, dict[str, float]], list[Path], list[str]]:
    """Giá trị thô (đơn vị USD) theo tên prim, lớp mạnh trước thắng. Trả thêm các lớp đã đọc và ghi chú."""
    values: dict[str, dict[str, float]] = {}
    read: list[Path] = []
    notes: list[str] = []
    queue, seen = [top.resolve()], set()
    while queue and len(read) < MAX_LAYERS:
        layer = queue.pop(0)
        if layer in seen:
            continue
        seen.add(layer)
        if not layer.is_file():
            notes.append(f"Không thấy lớp {layer.name}")
            continue
        if layer.suffix != ".usda":
            notes.append(f"Bỏ qua lớp nhị phân {layer.name} (chỉ đọc .usda dạng chữ)")
            continue
        text = layer.read_text(encoding="utf-8", errors="replace")
        read.append(layer)
        stack: list[str] = []
        pending: str | None = None
        unread: set[str] = set()
        for line in text.splitlines():
            m = _PRIM.match(line)
            if m:
                pending = m.group(1)
            if "{" in line.split("#", 1)[0]:
                stack.append(pending or "")
                pending = None
            a = _ATTR.match(line)
            if a and stack and a.group(1) in _USD_KEYS:
                values.setdefault(stack[-1], {}).setdefault(a.group(1), float(a.group(2)))  # lớp mạnh đã có thì giữ
            elif not a:
                # Dòng gán một khóa ta cần nhưng không đọc được (kiểu khác, nhiều dòng, time sample…): ghi chú, không bỏ im lặng.
                k = _KEY_ASSIGN.search(line.split("#", 1)[0])
                if k and k.group(1) in _USD_KEYS:
                    unread.add(k.group(1))
            if "}" in line.split("#", 1)[0] and stack:
                stack.pop()
        if unread:
            notes.append(f"Lớp {layer.name}: không đọc được giá trị {', '.join(sorted(unread))} ở dạng đang có (cần kiểm tay)")
        queue += [(layer.parent / r).resolve() for r in _layer_refs(text)]
    return values, read, notes


def _usd_joint(raw: dict[str, float], jtype: str) -> UsdJoint:
    angular = jtype in ("revolute", "continuous")
    k = _DEG if angular else 1.0

    def get(key: str, scale: float = 1.0) -> float | None:
        v = raw.get(key)
        return None if v is None or math.isinf(v) else v * scale

    return UsdJoint(
        lower=get("physics:lowerLimit", k),
        upper=get("physics:upperLimit", k),
        max_force=get("drive:angular:physics:maxForce"),
        max_velocity=get("physxJoint:maxJointVelocity", k),
        stiffness=get("drive:angular:physics:stiffness", _PER_DEG if angular else 1.0),
        damping=get("drive:angular:physics:damping", _PER_DEG if angular else 1.0),
    )


def _rel_diff(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return False
    return abs(a - b) > REL_TOL * max(abs(a), abs(b), 1e-9)


def _f(v: float | None) -> str:
    return "—" if v is None else f"{v:.3g}"


def _differences(row: RobotJointRow) -> list[str]:
    u, s, out = row.urdf, row.usd, []
    if s is not None:
        if any(
            a is not None and b is not None and abs(a - b) > LIMIT_TOL
            for a, b in ((u.lower, s.lower), (u.upper, s.upper))
        ):
            out.append(f"Giới hạn USD [{_f(s.lower)}; {_f(s.upper)}] khác URDF [{_f(u.lower)}; {_f(u.upper)}] rad")
        if _rel_diff(u.velocity, s.max_velocity):
            out.append(f"Vận tốc tối đa USD {_f(s.max_velocity)} khác URDF {_f(u.velocity)} rad/s")
        if _rel_diff(u.effort, s.max_force):
            out.append(f"Lực tối đa USD {_f(s.max_force)} khác URDF {_f(u.effort)}")
    if row.override_lower is not None and (
        u.lower is None
        or u.upper is None
        or abs(row.override_lower - u.lower) > LIMIT_TOL
        or abs((row.override_upper or 0.0) - u.upper) > LIMIT_TOL
    ):
        out.append(
            f"Sim chạy với giới hạn ghi đè [{_f(row.override_lower)}; {_f(row.override_upper)}] rad, khác URDF: "
            "robot thật chỉ hợp lệ trong dải URDF"
        )
    return out


class RobotDesignService:
    def __init__(self, reader: StudioMetadataReader, design_root: Path | None, snapshot_dir: Path | None = None):
        self.reader = reader
        self.design_root = design_root
        self.snapshot_dir = snapshot_dir

    def _base(self, robot_id: str) -> Path | None:
        robot = self.reader.get_robot(robot_id)
        if robot is None or self.design_root is None or not robot.design_dir:
            return None
        return _inside(self.design_root, robot.design_dir)

    def asset(self, robot_id: str, path: str) -> Path | None:
        """File mô tả / mesh trong thư mục robot; ngoài thư mục, sai đuôi hoặc không có thì None."""
        base = self._base(robot_id)
        if base is None:
            return None
        p = _inside(base, path)
        if p is None or p.suffix.lower() not in ASSET_SUFFIXES or not p.is_file():
            return None
        return p

    def _urdf_stamp(self, robot_id: str) -> dict | None:
        """Kích thước + thời điểm sửa của URDF: ảnh chụp chỉ đúng khi hai số này còn khớp."""
        robot = self.reader.get_robot(robot_id)
        base = self._base(robot_id)
        if robot is None or base is None or not robot.urdf:
            return None
        p = _inside(base, robot.urdf)
        if p is None or not p.is_file():
            return None
        st = p.stat()
        return {"urdf": robot.urdf, "size": st.st_size, "mtime_ns": st.st_mtime_ns}

    def _snapshot_paths(self, robot_id: str) -> tuple[Path, Path] | None:
        if self.snapshot_dir is None:
            return None
        name = _SAFE_ID.sub("_", robot_id).strip("_") or "robot"
        return self.snapshot_dir / f"{name}.png", self.snapshot_dir / f"{name}.json"

    def image(self, robot_id: str) -> tuple[Path, str] | None:
        """Ảnh để hiện trên thẻ robot: (file, "own" | "snapshot"), hoặc None khi chưa có (trình duyệt sẽ dựng ảnh chụp)."""
        if self.reader.get_robot(robot_id) is None:
            return None
        base = self._base(robot_id)
        if base is not None:
            for name in OWN_IMAGES:
                p = base / name
                if p.is_file():
                    return p, "own"
        paths = self._snapshot_paths(robot_id)
        stamp = self._urdf_stamp(robot_id)
        if paths is None or stamp is None or not paths[0].is_file():
            return None
        try:
            saved = json.loads(paths[1].read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return (paths[0], "snapshot") if saved == stamp else None

    def save_snapshot(self, robot_id: str, data: bytes) -> None:
        """Lưu ảnh chụp mô hình 3D (PNG) do trình duyệt dựng. Lỗi: LookupError (không có robot / URDF), ValueError (ảnh
        sai), RuntimeError (máy chưa cấu hình chỗ lưu)."""
        if self.reader.get_robot(robot_id) is None:
            raise LookupError(f"không có robot '{robot_id}'")
        stamp = self._urdf_stamp(robot_id)
        if stamp is None:
            raise LookupError(f"robot '{robot_id}' không có file URDF để chụp")
        paths = self._snapshot_paths(robot_id)
        if paths is None:
            raise RuntimeError("chưa cấu hình STUDIO_DATA_ROOT nên không lưu được ảnh chụp")
        if not data.startswith(PNG_MAGIC):
            raise ValueError("ảnh chụp phải là PNG")
        if len(data) > MAX_SNAPSHOT_BYTES:
            raise ValueError(f"ảnh chụp lớn hơn {MAX_SNAPSHOT_BYTES >> 20} MB")
        png, meta = paths
        png.parent.mkdir(parents=True, exist_ok=True)
        tmp = png.with_suffix(".png.tmp")
        tmp.write_bytes(data)
        tmp.replace(png)
        meta.write_text(json.dumps(stamp), encoding="utf-8")

    def design(self, robot_id: str) -> RobotDesign | None:
        robot = self.reader.get_robot(robot_id)
        if robot is None:
            return None
        out = RobotDesign(robot_id=robot_id, urdf=robot.urdf, usd=robot.usd)
        base = self._base(robot_id)
        if base is None:
            out.notes.append("Chưa cấu hình thư mục design của robot (STUDIO_ASSETS_ROOT / design_dir)")
            return out
        urdf_path = _inside(base, robot.urdf) if robot.urdf else None
        if urdf_path is None or not urdf_path.is_file():
            out.notes.append("Không thấy file URDF của robot")
            return out
        try:
            joints = read_urdf(urdf_path)
        except (OSError, ET.ParseError) as exc:
            out.notes.append(f"URDF không đọc được: {exc}")
            return out

        usd_raw: dict[str, dict[str, float]] = {}
        usd_path = _inside(base, robot.usd) if robot.usd else None
        if usd_path is None:
            out.notes.append("Robot chưa có USD")
        else:
            usd_raw, layers, notes = read_usd_layers(usd_path)
            out.usd_layers = [p.relative_to(base).as_posix() if p.is_relative_to(base) else p.name for p in layers]
            out.notes += notes

        overrides: dict[str, list[float]] = {}
        emb = base / "embodiment.yaml"
        if emb.is_file():
            try:
                overrides = json.loads(emb.read_text(encoding="utf-8")).get("sim_overrides", {}).get("joint_limits_rad", {})
            except (OSError, ValueError, AttributeError) as exc:
                out.notes.append(f"embodiment.yaml không đọc được: {exc}")

        for name, jtype, urdf in joints:
            if jtype not in ("revolute", "prismatic", "continuous"):
                continue
            ov = overrides.get(name)
            row = RobotJointRow(
                name=name,
                type=jtype,
                urdf=urdf,
                usd=_usd_joint(usd_raw[name], jtype) if name in usd_raw else None,
                override_lower=float(ov[0]) if ov else None,
                override_upper=float(ov[1]) if ov else None,
            )
            row.differences = _differences(row)
            out.joints.append(row)
        out.movable = len(out.joints)
        return out
