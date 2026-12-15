"""Kiểm tra dữ liệu của dataset (UI flow v5, wireframe T6, US-18) — Khoa, gộp từ nhánh dev 17/11.

Vì sao tồn tại: UI flow v5 đặt "Kiểm tra dữ liệu đạt?" trước "Huấn luyện". Bản đầu kiểm thống kê chuẩn hóa
(meta/stats.json) có trong chỉ mục. Kiểm tra cột action / state và camera (wireframe T6) cần đọc dữ liệu thật: thêm khi
Long nối `verify_dataset.py`.

Một luật cho ba chỗ (code hiện tại): trường `data_check` của danh sách / chi tiết dataset, kiểm tra `dataset_stats` của cổng
1, và chặn `POST /api/jobs/train` (`StudioJobs.check_dataset_data`, 400 khi `fail`).

Spec 004 (X03, X10, X11, B01, B02; người dùng chốt 20/11): luật kiểm cả cấu trúc thống kê chuẩn hóa, không chỉ có / không,
để màn Datasets và cổng 1 không nói ngược nhau về cùng một dataset. Hệ quả: stats có mặt nhưng sai cấu trúc (không có mục
`action` / `observation.state`, phần tử không phải số hữu hạn, độ dài lệch, min > max, std âm) cũng chặn job train. Stats
chỉ có một phần trường (vd mean / std) vẫn đạt. Báo cáo độ phủ của bộ pallet cũ (dự phòng của chỉ mục) vẫn đạt, lý do ghi
rõ là chưa có thống kê chuẩn hóa để kiểm.
"""

from __future__ import annotations

import math
from typing import Any

from src.models.training import DataCheck

NEXT_STEP_STATS = "Tính lại meta/stats.json cho dataset (LeRobot) rồi lập chỉ mục lại"
# Mục thống kê chuẩn hóa mà cổng 1 / joint_convention đọc (meta/stats.json của LeRobot); các mục khác (ảnh, index…) bỏ qua.
NORM_KEYS = ("action", "observation.state")
NORM_FIELDS = ("min", "max", "mean", "std")


def finite_list(value: Any) -> tuple[list[float] | None, str | None]:
    """(danh sách số thực hữu hạn, lỗi). Bool, chuỗi, scalar, NaN / Inf → lỗi có mô tả."""
    if not isinstance(value, list):
        return None, f"là {type(value).__name__}, cần danh sách số"
    out = []
    for i, x in enumerate(value):
        if isinstance(x, bool) or not isinstance(x, int | float):
            return None, f"phần tử {i} = {x!r} không phải số"
        if not math.isfinite(x):
            return None, f"phần tử {i} = {x} không hữu hạn"
        out.append(float(x))
    return out, None


def norm_entry_problems(key: str, entry: Any) -> list[str]:
    """Lỗi của một mục thống kê chuẩn hóa: trường có mặt phải là danh sách số hữu hạn cùng độ dài, min ≤ max, std ≥ 0.
    Trường vắng mặt không phải lỗi (dataset chỉ có mean / std vẫn hợp lệ)."""
    if not isinstance(entry, dict):
        return [f"{key}: là {type(entry).__name__}, cần object có min / max / mean / std"]
    problems, values = [], {}
    for field in NORM_FIELDS:
        if field in entry:
            vals, why = finite_list(entry[field])
            if why:
                problems.append(f"{key}.{field} {why}")
            else:
                values[field] = vals
    if not values and not problems:
        return [f"{key}: không có trường min / max / mean / std"]
    lengths = {f: len(v) for f, v in values.items()}
    if len(set(lengths.values())) > 1:
        problems.append(f"{key}: độ dài lệch nhau {lengths}")
    elif "min" in values and "max" in values:
        bad = [i for i, (lo, hi) in enumerate(zip(values["min"], values["max"], strict=True)) if lo > hi]
        if bad:
            problems.append(f"{key}: min > max ở cột {', '.join(map(str, bad[:3]))}"
                            f" (vd {values['min'][bad[0]]:g} > {values['max'][bad[0]]:g})")
    if "std" in values and any(s < 0 for s in values["std"]):
        problems.append(f"{key}.std có giá trị âm")
    return problems


def validate_norm_stats(stats: Any) -> tuple[str, str]:
    """Cấu trúc thống kê chuẩn hóa cho cổng 1: ("pass" | "warn" | "fail", lý do). Stats rỗng do `check_dataset` xử lý."""
    if not isinstance(stats, dict):
        return "fail", f"thống kê chuẩn hóa là {type(stats).__name__}, cần object JSON"
    present = [k for k in NORM_KEYS if k in stats]
    if not present:
        if "coverage" in stats:  # dự phòng của chỉ mục cho bộ pallet cũ: báo cáo độ phủ, không phải thống kê chuẩn hóa
            return "warn", "chỉ có báo cáo độ phủ của bộ pallet cũ (results/dataset_stats.json), không có thống kê chuẩn hóa"
        keys = ", ".join(map(str, list(stats)[:5]))
        return "fail", f"không có mục {' / '.join(NORM_KEYS)} (khóa hiện có: {keys})"
    problems = [p for k in present for p in norm_entry_problems(k, stats[k])]
    if problems:
        return "fail", "; ".join(problems)
    return "pass", f"{', '.join(present)} đủ định dạng (số hữu hạn, min ≤ max, std ≥ 0)"


def check_dataset(dataset_id: str, stats: Any) -> DataCheck:
    """Kiểm tra dữ liệu của một dataset từ chỉ mục."""
    if not stats:
        return DataCheck(
            status="fail",
            label="Thiếu thống kê chuẩn hóa",
            reason=f"Dataset '{dataset_id}' thiếu thống kê chuẩn hóa (meta/stats.json): suy luận sẽ chuẩn hóa sai",
            next_step=NEXT_STEP_STATS,
        )
    status, why = validate_norm_stats(stats)
    if status == "fail":
        return DataCheck(
            status="fail",
            label="Thống kê chuẩn hóa sai định dạng",
            reason=f"Dataset '{dataset_id}' có meta/stats.json sai định dạng: {why}",
            next_step=NEXT_STEP_STATS,
        )
    if status == "warn":  # bộ pallet cũ: không chặn (như trước), nói rõ chưa kiểm được
        return DataCheck(status="pass", label="Đạt", next_step=None,
                         reason=f"Dataset '{dataset_id}' {why}; chưa kiểm được thống kê chuẩn hóa")
    return DataCheck(status="pass", label="Đạt", reason=f"Dataset '{dataset_id}' có thống kê chuẩn hóa", next_step=None)
