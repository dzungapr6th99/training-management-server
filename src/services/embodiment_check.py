"""Kiểm tra `joint_convention` của cổng 1: dataset khớp `embodiment.yaml` của robot (PRD FR4, ADR-010, ADR-014).

Vì sao tồn tại: `embodiment.yaml` (thư mục robot trong `design/`) là nguồn duy nhất cho tên / thứ tự khớp, không gian action và
giới hạn của robot; sim, dataset, policy server, robot-agent đều phải theo nó. Lệch thứ tự cột, sai quy ước gripper, sai tần số
hay action vượt giới hạn là lỗi triển khai không cần sim vẫn thấy được. ADR-014: đọc file trực tiếp (stdlib), không gọi
`scripts/embodiment.py` (script đó cần môi trường train), nên logic đọc giới hạn ở đây phải giữ khớp với script đó.

Luật (trạng thái xấu nhất thắng):
1. tên + thứ tự cột state / action = một không gian khớp của embodiment (`synergy_spaces`, `action_spaces`) → sai: fail
2. cột gripper trong [0, 1] → ngoài: fail. Nghĩa theo tên cột, đúng quy ước của sim gốc (spec 004, X02):
   `*_grasp` = mức nắm, 0 mở / 1 nắm (bàn tay ORCA, `dual_orca_pick_sim.py`);
   `*_gripper` = độ mở, 0 đóng / 1 mở (gripper YellowArm, `humanoid_pallet_sim.py`, `npz_to_lerobot.py`).
   Nghĩa đóng / mở suy từ tên cột; chưa có metadata nào khai báo để xác minh độc lập.
3. fps dataset = `control_hz` → lệch: fail
4. min / max action trong giới hạn sim (URDF + `sim_overrides`) → ngoài: fail
5. min / max action trong giới hạn URDF gốc → ngoài: warn (chạy được trong sim, chưa chứng minh hợp với robot thật)
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.models.flow import split_item_code
from src.models.review import Gate1Check
from src.models.training import DatasetDetail
from src.services.data_check import finite_list

NAME = "joint_convention"
LABEL = "Quy ước khớp, dấu gripper, giới hạn"
TOL = 1e-3  # rad / đơn vị grasp: sai số làm tròn của thống kê
SHOW = 3  # số khớp liệt kê trong lý do, phần còn lại gộp "(+N)"


class EmbodimentError(ValueError):
    """`embodiment.yaml` hoặc URDF nó trỏ tới không đọc được / sai định dạng."""


@dataclass(frozen=True)
class Embodiment:
    id: str
    control_hz: float
    spaces: dict[str, list[str]]
    urdf_limits: dict[str, tuple[float, float]]
    sim_limits: dict[str, tuple[float, float]]
    offsets: dict[str, float]


def _number(value: Any, what: str, *, allow_inf: bool = False) -> float:
    """Chuyển số của embodiment / URDF; sai kiểu hoặc NaN → EmbodimentError có tên trường (spec 004, B03, B04)."""
    if isinstance(value, bool):
        raise EmbodimentError(f"{what} = {value!r} không phải số")
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise EmbodimentError(f"{what} = {value!r} không phải số") from None
    if math.isnan(x) or (math.isinf(x) and not allow_inf):
        raise EmbodimentError(f"{what} = {value!r} không hữu hạn")
    return x


def load_embodiment(path: Path) -> Embodiment:
    """Đọc `embodiment.yaml` (nội dung JSON, như `scripts/embodiment.py`) và URDF của nó. Mọi lỗi định dạng (kể cả số
    không đọc được trong yaml / URDF) → `EmbodimentError`, để cổng 1 trả `fail` có lý do thay vì HTTP 500."""
    try:
        spec = json.loads(path.read_text(encoding="utf-8"))
        groups: dict[str, list[str]] = spec["joint_groups"]
        spaces = {n: list(s["names"]) for n, s in spec.get("synergy_spaces", {}).items()}
        for n, s in spec.get("action_spaces", {}).items():
            spaces[n] = [j for g in s["groups"] for j in groups[g]]
        urdf = path.parent / spec["urdf"]
        root = ET.parse(urdf).getroot()
        urdf_limits: dict[str, tuple[float, float]] = {}
        for j in root.findall("joint"):
            lim = j.find("limit")
            if j.get("type") in ("revolute", "prismatic") and lim is not None:
                name = str(j.get("name"))
                urdf_limits[name] = (
                    _number(lim.get("lower", -math.inf), f"URDF {name} lower", allow_inf=True),
                    _number(lim.get("upper", math.inf), f"URDF {name} upper", allow_inf=True),
                )
        sim_limits = dict(urdf_limits)
        for n, (lo, hi) in spec.get("sim_overrides", {}).get("joint_limits_rad", {}).items():
            sim_limits[n] = (_number(lo, f"sim_overrides {n} lower"), _number(hi, f"sim_overrides {n} upper"))
        offsets = {}
        for n, v in spec.get("source_angle_offsets_rad", {}).items():
            x = _number(v, f"source_angle_offsets_rad {n}")
            if abs(x) > TOL:
                offsets[n] = x
        control_hz = _number(spec.get("control_hz", 25), "control_hz")
        if control_hz <= 0:
            raise EmbodimentError(f"control_hz = {control_hz:g} phải > 0")
    except EmbodimentError as exc:
        raise EmbodimentError(f"{path.name}: {exc}") from exc
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ET.ParseError) as exc:
        raise EmbodimentError(f"{path.name}: {exc}") from exc
    return Embodiment(
        id=str(spec.get("id", path.parent.name)),
        control_hz=control_hz,
        spaces=spaces,
        urdf_limits=urdf_limits,
        sim_limits=sim_limits,
        offsets=offsets,
    )


def _names(feature_names: Any, key: str) -> list[str] | None:
    names = feature_names.get(key) if isinstance(feature_names, dict) else None
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        return None
    return [n.removesuffix("_target") for n in names] if key == "action" else names


class StatsRangeError(ValueError):
    """min / max trong stats có mặt nhưng sai định dạng (spec 004: B01, B02, X10, X11)."""


def _range(stats: Any, key: str, n: int) -> tuple[list[float], list[float]] | None:
    """(min, max) của `key`. None = thiếu min / max (giữ `warn` như cũ). Có mặt nhưng sai kiểu, không hữu hạn, sai độ dài
    hay min > max → `StatsRangeError` (cổng 1 trả `fail`, không HTTP 500)."""
    s = stats.get(key) if isinstance(stats, dict) else None
    if not isinstance(s, dict) or s.get("min") is None or s.get("max") is None:
        return None
    lo, why_lo = finite_list(s["min"])
    hi, why_hi = finite_list(s["max"])
    if why_lo or why_hi:
        raise StatsRangeError("; ".join(f"{key}.{f} {w}" for f, w in (("min", why_lo), ("max", why_hi)) if w))
    if len(lo) != n or len(hi) != n:
        raise StatsRangeError(f"{key} min / max có {len(lo)} / {len(hi)} phần tử, cần {n}")
    bad = [i for i in range(n) if lo[i] > hi[i]]
    if bad:
        raise StatsRangeError(f"{key} min > max ở cột {bad[0]} ({lo[bad[0]]:g} > {hi[bad[0]]:g})"
                              + (f" (+{len(bad) - 1})" if len(bad) > 1 else ""))
    return lo, hi


GRIPPER_CONVENTIONS = {
    "_grasp": "mức nắm: 0 mở, 1 nắm",  # bàn tay ORCA — dual_orca_pick_sim.py (Dũng), cổng 1 (Long, ADR-014)
    "_gripper": "độ mở: 0 đóng, 1 mở",  # gripper YellowArm — humanoid_pallet_sim.py, npz_to_lerobot.py (Dũng)
}


def gripper_convention(column: str) -> str | None:
    """Quy ước của cột gripper theo hậu tố tên cột (nguồn: sim gốc); None nếu không phải cột gripper."""
    return next((v for suffix, v in GRIPPER_CONVENTIONS.items() if column.endswith(suffix)), None)


def _listed(items: list[str]) -> str:
    more = f" (+{len(items) - SHOW} khớp)" if len(items) > SHOW else ""
    return "; ".join(items[:SHOW]) + more


def _outside(names, lo_hi, limits, skip=frozenset()) -> dict[str, str]:
    """{khớp: mô tả} cho khớp có min / max ngoài giới hạn."""
    lo, hi = lo_hi
    out = {}
    for i, n in enumerate(names):
        if n in limits and n not in skip and (lo[i] < limits[n][0] - TOL or hi[i] > limits[n][1] + TOL):
            out[n] = f"{n} action {lo[i]:.3f}..{hi[i]:.3f} ngoài [{limits[n][0]:.3f}, {limits[n][1]:.3f}]"
    return out


def _match_space(emb: Embodiment, names: list[str]) -> tuple[str | None, str | None]:
    """(tên không gian khớp đúng, lý do fail)."""
    for space, expected in emb.spaces.items():
        if expected == names:
            return space, None
    for space, expected in emb.spaces.items():
        if sorted(expected) == sorted(names):
            i = next(k for k, (a, b) in enumerate(zip(expected, names, strict=True)) if a != b)
            return None, f"cột {i} là '{names[i]}', '{space}' cần '{expected[i]}' (đảo thứ tự cột)"
    sizes = ", ".join(f"{s} {len(e)}-D" for s, e in emb.spaces.items())
    return None, f"{len(names)} cột không khớp không gian khớp nào của {emb.id} ({sizes})"


def check_joint_convention(emb: Embodiment, dataset: DatasetDetail) -> Gate1Check:
    state = _names(dataset.feature_names, "state")
    action = _names(dataset.feature_names, "action")
    if state is None or action is None:
        return Gate1Check(
            name=NAME,
            label=LABEL,
            status="skip",
            reason=f"Dataset '{dataset.id}' thiếu tên cột state / action (meta/info.json)",
            next_step="Ghi `names` cho observation.state và action trong meta/info.json rồi lập lại chỉ mục",
        )

    state, item_code = split_item_code(state)  # mã món của ACT dùng chung (shop) không phải khớp
    fails: list[str] = []
    warns: list[str] = []
    space, why = _match_space(emb, state)
    if why:
        fails.append(f"state: {why}")
    if action != state:
        fails.append("tên cột action (bỏ hậu tố _target) khác state")

    try:
        act = _range(dataset.stats, "action", len(action))
    except StatsRangeError as exc:
        act = None
        fails.append(f"min / max action trong meta/stats.json sai định dạng ({exc}), không kiểm được gripper và giới hạn")
    grasp = [i for i, n in enumerate(action) if gripper_convention(n)]
    bad: list[str] = []
    sim: dict[str, str] = {}
    urdf: dict[str, str] = {}
    if act is None:
        if not fails:
            warns.append("thiếu min / max action trong meta/stats.json, không kiểm được grasp và giới hạn")
    else:
        bad = [f"{action[i]} {act[0][i]:.3f}..{act[1][i]:.3f} ({gripper_convention(action[i])})" for i in grasp
               if act[0][i] < -TOL or act[1][i] > 1 + TOL]
        if bad:
            fails.append(f"gripper ngoài [0, 1]: {_listed(bad)}")
        sim = _outside(action, act, emb.sim_limits)
        if sim:
            fails.append(f"vượt giới hạn sim: {_listed(list(sim.values()))}")
        urdf = _outside(action, act, emb.urdf_limits, skip=frozenset(sim))
        if urdf:
            warns.append(f"chỉ hợp lệ nhờ sim_overrides, ngoài giới hạn URDF gốc: {_listed(list(urdf.values()))}")

    if dataset.fps is not None and abs(float(dataset.fps) - emb.control_hz) > TOL:
        fails.append(f"dataset {float(dataset.fps):g} fps, robot điều khiển {emb.control_hz:g} Hz")

    note = ". State có thêm 4 số mã món (item_*), không so với robot" if item_code else ""
    offsets = ""
    if emb.offsets:
        joints = ", ".join(f"{n} {v:+.3f}" for n, v in list(emb.offsets.items())[:2])
        offsets = f"Robot thật cần cộng source_angle_offsets_rad ({len(emb.offsets)} khớp, vd {joints}), chưa kiểm được"
        note += f". {offsets}"

    # Bản từng dòng cho màn kiểm checkpoint (`reason` giữ nguyên cho các màn cũ): điểm cần xem, rồi điểm đã khớp
    details = [f"{f[0].upper()}{f[1:]}" for f in fails if not f.startswith(("gripper ngoài", "vượt giới hạn sim"))]
    details += [f"Gripper ngoài [0, 1]: {b}" for b in bad]
    details += [f"Vượt giới hạn sim: {d}" for d in sim.values()]
    details += [f"{d} (URDF gốc); chỉ hợp lệ nhờ sim_overrides" for d in urdf.values()]
    details += [w[0].upper() + w[1:] for w in warns if not w.startswith("chỉ hợp lệ nhờ sim_overrides")]
    if offsets:
        details.append(offsets)
    matched = []
    if space:
        matched.append(f"{len(state)} cột khớp '{space}' của {emb.id}")
    if grasp and not bad and act is not None:
        kinds = sorted({str(gripper_convention(action[i])) for i in grasp})
        matched.append(f"Gripper {len(grasp)} cột trong [0, 1] ({'; '.join(kinds)})")
    if dataset.fps is None or abs(float(dataset.fps) - emb.control_hz) <= TOL:
        matched.append(f"{emb.control_hz:g} Hz")
    if act is not None and not sim:
        matched.append("Action trong giới hạn sim")
    if item_code:
        matched.append("State có thêm 4 số mã món (item_*), không so với robot")

    if fails:
        return Gate1Check(
            name=NAME,
            label=LABEL,
            status="fail",
            reason=f"Lệch {emb.id}: " + " | ".join(fails + warns),
            next_step="Sửa dataset (thứ tự cột, quy ước grasp, fps) theo embodiment.yaml của robot, hoặc gắn model đúng robot",
            summary=f"{len(fails)} điểm lệch {emb.id}", details=details, matched=matched,
        )
    kinds = sorted({str(gripper_convention(action[i])) for i in grasp})
    grasp_txt = (f"gripper {len(grasp)} cột trong [0, 1] ({'; '.join(kinds)} — nghĩa theo tên cột như sim gốc, chưa có "
                 "metadata để xác minh); ") if grasp else ""
    ok = f"{len(state)} cột khớp '{space}' của {emb.id}; {grasp_txt}{emb.control_hz:g} Hz; action trong giới hạn sim"
    if warns:
        return Gate1Check(
            name=NAME,
            label=LABEL,
            status="warn",
            reason=f"{ok}. Cảnh báo: " + " | ".join(warns) + note,
            next_step="Xác nhận giới hạn khớp phần cứng (embodiment.yaml sim_overrides) trước khi đưa lên robot thật",
            summary=(f"{len(urdf)} khớp ngoài giới hạn URDF gốc, chỉ hợp lệ nhờ sim_overrides" if urdf
                     else f"{len(warns)} cảnh báo"),
            details=details, matched=matched,
        )
    return Gate1Check(name=NAME, label=LABEL, status="pass", reason=ok + note, details=details, matched=matched)
