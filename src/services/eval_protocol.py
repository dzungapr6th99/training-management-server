"""Protocol đánh giá theo nhiễu (spec 003): nạp, tính dải theo phân vị, kiểm, sinh suite, file nhiễu, ước lượng.

Quy tắc chia khoảng (chốt 18/11, `specs/003-eval-protocol/data-model.md` §1): trên thang của yếu tố (đồng nhất hoặc
log10), `u = (t(x) − t(min)) / (t(max) − t(min))` với [min, max] là khoảng khả thi.

    hai phía : train u ∈ [0.25, 0.75], đệm [0.20, 0.25) ∪ (0.75, 0.80], OOD [0, 0.20) ∪ (0.80, 1]
    một phía : train u ∈ [0, 0.75],    đệm (0.75, 0.80],                OOD (0.80, 1]   (chuẩn = min, phía khó = lớn)

Đệm không dùng cho train lẫn OOD, để OOD sát biên không thành nội suy. Hàm thuần, không đọc cấu hình app; chỉ dùng
thư viện chuẩn (không cần numpy). CLI: `python -m src.services.eval_protocol --perturb-file <task> <suite> <out.json>`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import zlib
from pathlib import Path

from src.models.eval_protocol import Band, Factor, Issue, Protocol, Suite

DEFAULT_DIR = Path(__file__).resolve().parents[2] / "eval_protocols"
TRAIN_U = {"two": (0.25, 0.75), "one": (0.0, 0.75)}
BUFFER_U = {"two": ((0.20, 0.25), (0.75, 0.80)), "one": ((0.75, 0.80),)}
OOD_U = {"two": ((0.0, 0.20), (0.80, 1.0)), "one": ((0.80, 1.0),)}


class ProtocolNotFoundError(LookupError):
    pass


# ---------------------------------------------------------------------------------------------------------- nạp
def load_protocol(task_id: str, directory: Path | None = None) -> Protocol:
    path = (directory or DEFAULT_DIR) / f"{task_id}.json"
    if not path.is_file():
        raise ProtocolNotFoundError(f"chưa có protocol cho task '{task_id}' ({path.name})")
    return Protocol.model_validate_json(path.read_text(encoding="utf-8"))


def list_protocols(directory: Path | None = None) -> list[Protocol]:
    d = directory or DEFAULT_DIR
    return [Protocol.model_validate_json(p.read_text(encoding="utf-8")) for p in sorted(d.glob("*.json"))]


# ---------------------------------------------------------------------------------------------------------- dải
def _t(f: Factor, x: float) -> float:
    return math.log10(x) if f.scale == "log" else x


def _inv(f: Factor, t: float) -> float:
    return 10**t if f.scale == "log" else t


def value_at(f: Factor, u: float) -> float:
    """Giá trị thật ở vị trí u ∈ [0, 1] của khoảng khả thi (trên thang của yếu tố)."""
    t0, t1 = _t(f, f.min), _t(f, f.max)
    return _inv(f, t0 + u * (t1 - t0))


def u_of(f: Factor, x: float) -> float:
    t0, t1 = _t(f, f.min), _t(f, f.max)
    return (_t(f, x) - t0) / (t1 - t0)


def _interval(f: Factor, lo_u: float, hi_u: float, open_lo: bool = False) -> list[float] | None:
    """Khoảng giá trị thật của [lo_u, hi_u]. Số nguyên: chỉ giữ số nguyên nằm trong khoảng; `open_lo` loại đầu dưới
    (dải đệm / OOD bắt đầu ngay sau dải trước), None khi không còn số nào."""
    lo, hi = value_at(f, lo_u), value_at(f, hi_u)
    if not f.integer:
        return [_r(lo), _r(hi)]
    lo_i = math.floor(lo + 1e-9) + 1 if open_lo and abs(lo - round(lo)) < 1e-9 else math.ceil(lo - 1e-9)
    hi_i = math.floor(hi + 1e-9)
    return [float(lo_i), float(hi_i)] if lo_i <= hi_i else None


def _r(x: float) -> float:
    return float(f"{x:.6g}")


def bands(f: Factor) -> Band:
    s = f.sides
    train = [_interval(f, *TRAIN_U[s])]
    buffer = [_interval(f, lo, hi, open_lo=lo > 0) for lo, hi in BUFFER_U[s]]
    ood = [_interval(f, lo, hi, open_lo=lo > 0) for lo, hi in OOD_U[s]]
    return Band(train=[b for b in train if b], buffer=[b for b in buffer if b], ood=[b for b in ood if b])


# ---------------------------------------------------------------------------------------------------------- kiểm
def _overlap(a: list[float], b: list[float]) -> list[float] | None:
    lo, hi = max(a[0], b[0]), min(a[1], b[1])
    return [_r(lo), _r(hi)] if lo < hi else None


def validate(p: Protocol) -> list[Issue]:
    issues: list[Issue] = []
    names = [f.name for f in p.factors]
    for dup in {n for n in names if names.count(n) > 1}:
        issues.append(Issue(code="duplicate_factor", level="error", factor=dup, reason="tên yếu tố bị trùng",
                            next_step="đổi tên cho duy nhất trong protocol"))
    proxy_untrained = []
    for f in p.factors:
        if f.min >= f.max or (f.scale == "log" and f.min <= 0):
            issues.append(Issue(code="bad_range", level="error", factor=f.name,
                                reason=f"khoảng khả thi [{f.min}, {f.max}] không hợp lệ cho thang {f.scale}",
                                next_step="sửa min < max (thang log cần min > 0)"))
            continue
        if f.sides == "one" and f.nominal != f.min:
            issues.append(Issue(code="one_sided_nominal", level="error", factor=f.name,
                                reason=f"yếu tố một phía cần giá trị chuẩn = min ({f.min}), đang là {f.nominal}",
                                next_step="đặt nominal = min hoặc đổi sang hai phía"))
        b = bands(f)
        if not b.train or not b.ood:
            issues.append(Issue(code="empty_band", level="error", factor=f.name,
                                reason="dải train hoặc OOD rỗng sau khi làm tròn số nguyên",
                                next_step="mở rộng khoảng khả thi"))
            continue
        lo, hi = b.train[0]
        tol = 1e-4 * max(abs(lo), abs(hi), 1e-9)  # dải đổi ra giá trị thật được làm tròn 6 chữ số
        if not lo - tol <= f.nominal <= hi + tol:
            issues.append(Issue(code="nominal_outside_train", level="error", factor=f.name,
                                reason=f"giá trị chuẩn {f.nominal} nằm ngoài dải train [{lo}, {hi}]",
                                next_step="dời khoảng khả thi sao cho giá trị chuẩn nằm trong phân vị 25–75"))
        if f.where == "sim" and f.name not in p.sim.supports:
            issues.append(Issue(code="sim_unsupported", level="warning", factor=f.name,
                                reason=f"sim {p.sim.script} chưa hỗ trợ yếu tố này; suite của nó bị bỏ qua",
                                next_step="thêm vào sim (đề xuất --perturb-json) rồi khai báo trong sim.supports"))
        if f.data_generation:
            hits = [o for o in (_overlap(f.data_generation, d) for d in b.ood) if o]
            if hits:
                issues.append(Issue(code="data_overlap_ood", level="warning", factor=f.name,
                                    reason=f"dữ liệu train đã sinh trong {f.data_generation} chồng dải OOD ở {hits}: "
                                           "phần OOD đó model đã thấy khi train",
                                    next_step="sinh lại dữ liệu trong dải train của protocol, hoặc đọc kết quả OOD "
                                              "của yếu tố này như trong phân phối"))
        elif f.where == "proxy":
            proxy_untrained.append(f.name)
    if proxy_untrained:
        issues.append(Issue(code="proxy_not_trained", level="warning", factor=None,
                            reason="dữ liệu train không có các nhiễu chèn giữa sim và model "
                                   f"({', '.join(proxy_untrained)}): suite in_range với các yếu tố này không phải "
                                   "trong phân phối của model",
                            next_step="train có augmentation tương ứng, hoặc đọc in_range như nhiễu nhẹ"))
    lang = p.language
    if lang is not None:
        if not lang.heldout or len(set(lang.heldout)) != len(lang.heldout):
            issues.append(Issue(code="heldout_overlap", level="error", factor="language",
                                reason="tập câu giữ lại rỗng hoặc trùng lặp", next_step="khai báo câu giữ lại khác nhau"))
        try:
            re.compile(lang.template)
        except re.error as e:
            issues.append(Issue(code="bad_template", level="error", factor="language",
                                reason=f"template không phải regex hợp lệ: {e}", next_step="sửa template"))
    return issues


def is_valid(p: Protocol) -> bool:
    return not any(i.level == "error" for i in validate(p))


# ---------------------------------------------------------------------------------------------------------- suite
def supported(p: Protocol, f: Factor) -> bool:
    return f.where == "proxy" or f.name in p.sim.supports


def suites(p: Protocol, uses_language: bool = True) -> list[Suite]:
    names = [f.name for f in p.factors]
    ok = [f.name for f in p.factors if supported(p, f)]

    def modes(ood=(), base="nominal"):
        return {n: ("ood" if n in ood else (base if n in ok else "nominal")) for n in names}

    out = [Suite(name="nominal", kind="nominal", modes=modes()),
           Suite(name="in_range", kind="in_range", modes=modes(base="train"))]
    for f in p.factors:
        skip = None if f.name in ok else f"sim {p.sim.script} chưa hỗ trợ yếu tố này"
        out.append(Suite(name=f"ood_{f.name}", kind="ood", modes=modes(ood=(f.name,) if not skip else ()),
                         skipped_reason=skip))
    for c in p.categorical_suites:
        out.append(Suite(name=c.name, kind="categorical", modes=modes(), sim_args=c.sim_args))
    if p.language is not None:
        for name, lang in (("lang_heldout", "heldout"), ("lang_empty", "empty"), ("lang_vi", "vi")):
            out.append(Suite(name=name, kind="language", modes=modes(), language=lang,
                             skipped_reason=None if uses_language else "model không nhận câu lệnh (vd ACT)"))
    if len(ok) >= 3:
        for i in range(len(ok)):
            combo = [ok[(i + k) % len(ok)] for k in range(3)]
            out.append(Suite(name="combo3_" + "+".join(combo), kind="combo", modes=modes(ood=combo)))
    if ok:
        out.append(Suite(name="ood_all", kind="all", modes=modes(ood=ok)))
    return out


def runnable(ss: list[Suite]) -> list[Suite]:
    return [s for s in ss if s.skipped_reason is None]


# ---------------------------------------------------------------------------------------------------------- lấy mẫu
def _rng(seed: int, name: str) -> random.Random:
    return random.Random((seed << 32) ^ zlib.crc32(name.encode()))


def sample(f: Factor, mode: str, seed: int) -> float:
    """Giá trị của yếu tố cho episode `seed` ở chế độ `mode`; cùng (seed, tên) → cùng giá trị ở mọi model."""
    if mode == "nominal":
        return f.nominal
    rng = _rng(seed, f.name)
    if mode == "train":
        intervals = [TRAIN_U[f.sides]]
    elif mode == "ood":
        intervals = list(OOD_U[f.sides])
    else:
        raise ValueError(f"chế độ không hợp lệ: {mode}")
    lo, hi = intervals[rng.randrange(len(intervals))]
    if f.integer:
        b = bands(f)
        pool = [v for lo_v, hi_v in (b.train if mode == "train" else b.ood) for v in range(int(lo_v), int(hi_v) + 1)]
        return float(pool[rng.randrange(len(pool))])
    return value_at(f, rng.uniform(lo, hi))


def perturb_file(p: Protocol, suite: Suite) -> dict:
    """File nhiễu của một suite (contracts/perturbation-interface.md §1)."""
    factors = {}
    for f in p.factors:
        mode = suite.modes.get(f.name, "nominal")
        entry = {"where": f.where, "mode": mode, "scale": f.scale, "sides": f.sides, "integer": f.integer,
                 "unit": f.unit}
        if mode == "nominal":
            entry["value"] = f.nominal
        else:
            b = bands(f)
            entry["bands"] = b.train if mode == "train" else b.ood
            entry["bands_u"] = [list(TRAIN_U[f.sides])] if mode == "train" else [list(x) for x in OOD_U[f.sides]]
            entry["min"], entry["max"] = f.min, f.max
        factors[f.name] = entry
    return {"protocol": p.ref, "suite": suite.name, "factors": factors, "language": {"mode": suite.language},
            "sim_args": suite.sim_args}


# ---------------------------------------------------------------------------------------------------------- ước lượng
def estimate(p: Protocol, ss: list[Suite], level: str, confirm_suites: list[str] | None = None) -> dict:
    """Giờ ước lượng (research R9). `screening`: mọi suite chạy được × screening_episodes; `confirm`: nominal + suite
    chọn × confirm_episodes."""
    run = runnable(ss)
    if level == "screening":
        chosen = run
        eps = p.levels.screening_episodes
    elif level == "confirm":
        wanted = {"nominal", *(confirm_suites or [])}
        chosen = [s for s in run if s.name in wanted]
        eps = p.levels.confirm_episodes
    else:
        raise ValueError(f"mức không hợp lệ: {level}")
    e = p.estimate
    seconds = len(chosen) * (eps * e.episode_wall_s + e.sim_start_s) + e.server_start_s
    return {"level": level, "suites": len(chosen), "episodes": len(chosen) * eps,
            "episodes_per_suite": eps, "hours": round(seconds / 3600, 2)}


# ---------------------------------------------------------------------------------------------------------- CLI
def _utf8_output() -> None:
    """Output đổi hướng vào file / pipe trên Windows là cp1252, `print` tiếng Việt lỗi: CLI ghi UTF-8."""
    for stream in (sys.stdout, sys.stderr):
        if (getattr(stream, "encoding", "") or "").lower().replace("-", "") != "utf8" and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    _utf8_output()
    ap = argparse.ArgumentParser(description="Sinh file nhiễu của một suite (để chạy sim demo bằng tay)")
    ap.add_argument("--perturb-file", nargs=3, metavar=("TASK", "SUITE", "OUT"), required=True)
    ap.add_argument("--dir", type=Path, default=None, help="thư mục protocol (mặc định eval_protocols/)")
    a = ap.parse_args(argv)
    task, suite_name, out = a.perturb_file
    p = load_protocol(task, a.dir)
    found = [s for s in suites(p) if s.name == suite_name]
    if not found:
        print(f"không có suite '{suite_name}'; có: {', '.join(s.name for s in suites(p))}", file=sys.stderr)
        return 2
    Path(out).write_text(json.dumps(perturb_file(p, found[0]), indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"đã ghi {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
