"""Kiểm tra `stats_fingerprint` của kiểm tra tĩnh: checkpoint có được chuẩn hóa bằng thống kê của dataset được khai không
(ADR-015).

Vì sao tồn tại: `dataset_id` của model chỉ là khai báo (config của checkpoint, hoặc sửa tay ở màn Model). LeRobot lưu
thống kê chuẩn hóa của dataset đã train vào bộ chuẩn hóa của checkpoint (`*_normalizer_processor.safetensors`). So
mean / std (và min / max nếu có) của state và action trong file đó với `meta/stats.json` của dataset được khai: khớp là bằng
chứng mạnh model được train trên dataset đó (hoặc một bản giống hệt); lệch thì bắt được dataset khai sai, fine-tune giữ
stats của model cha (kế hoạch 4j.2), dataset bị sửa sau khi train.

Không phải chứng minh: người cố ý chép stats của dataset này rồi train trên dữ liệu khác thì vẫn khớp. Vì vậy lệch là `warn`
(Reviewer quyết, kèm lý do), không `fail`. Chiều đã che (std ≥ 10³, `normalizer_check.MASKED_STD`) bỏ qua vì std bị thay có
chủ đích. Đọc file bằng thư viện chuẩn như `normalizer_check`, không cần torch.

Run train trên một phần episode (holdout validation / lọc DR) chuẩn hóa bằng stats của các episode train, không phải
`meta/stats.json` của cả dataset: cổng 1 so với `outputs/<run>.train_stats.json` của run đó (`train_stats.read_record`).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from src.models.review import Gate1Check
from src.services.normalizer_check import MASKED_STD, NormalizerError, find_normalizer, read_f32

NAME = "stats_fingerprint"
LABEL = "Checkpoint chuẩn hóa bằng thống kê của dataset được khai"
FEATURES = ("observation.state", "action")
FIELDS = ("mean", "std", "min", "max")
REL_TOL = 1e-3  # float32 trong checkpoint so với float64 trong JSON, cộng sai số làm tròn khi ghi
ABS_TOL = 1e-6
SHOW = 3


def skip(reason: str, next_step: str | None = None) -> Gate1Check:
    return Gate1Check(name=NAME, label=LABEL, status="skip", reason=reason, next_step=next_step)


def _close(a: float, b: float) -> bool:
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= REL_TOL * max(abs(a), abs(b)) + ABS_TOL


def _floats(value: Any) -> list[float] | None:
    if not isinstance(value, list) or not value:
        return None
    flat = value[0] if len(value) == 1 and isinstance(value[0], list) else value  # stats.json đôi khi lồng [[...]]
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in flat):
        return None
    return [float(x) for x in flat]


def check_fingerprint(pretrained: Path, dataset_id: str, stats: Any, train_episodes: int | None = None) -> Gate1Check:
    """`pretrained`: thư mục `pretrained_model` của checkpoint. `stats`: thống kê để so (đã giải JSON): `meta/stats.json` của
    dataset được khai, hoặc stats của các episode train khi run chỉ train trên một phần dataset (`train_episodes` = số
    episode đó, lấy từ `outputs/<run>.train_stats.json`; lerobot chuẩn hóa bằng stats đó chứ không phải cả dataset)."""
    ref = f"{train_episodes} episode train của dataset '{dataset_id}'" if train_episodes else f"dataset '{dataset_id}'"
    if not isinstance(stats, dict):
        return skip(f"Dataset '{dataset_id}' không có thống kê chuẩn hóa để so",
                    "Tính lại meta/stats.json cho dataset rồi lập chỉ mục lại")
    norm = find_normalizer(pretrained)
    if norm is None:
        return skip("Checkpoint không có bộ chuẩn hóa LeRobot (policy_preprocessor_*_normalizer_processor.safetensors)",
                    "Chỉ so được checkpoint LeRobot 0.6 trở lên")
    compared, mismatches, masked = 0, [], 0
    for feat in FEATURES:
        ds = stats.get(feat)
        if not isinstance(ds, dict):
            continue
        try:
            ck = {f: read_f32(norm, f"{feat}.{f}") for f in FIELDS}
        except NormalizerError as exc:
            return skip(f"Bộ chuẩn hóa không đọc được: {exc}", "Xem kiểm tra phương sai state (cùng file)")
        std = ck.get("std")
        hidden = {i for i, s in enumerate(std or []) if s >= MASKED_STD} if feat == "observation.state" else set()
        masked += len(hidden)
        for f in FIELDS:
            mine, theirs = ck.get(f), _floats(ds.get(f))
            if mine is None or theirs is None:
                continue
            if len(mine) != len(theirs):
                mismatches.append(f"{feat}.{f}: checkpoint {len(mine)} chiều, dataset {len(theirs)} chiều")
                continue
            for i, (a, b) in enumerate(zip(mine, theirs, strict=True)):
                if i in hidden:
                    continue
                compared += 1
                if not _close(a, b):
                    mismatches.append(f"{feat}.{f}[{i}]: checkpoint {a:.6g}, dataset {b:.6g}")
    masked_txt = f"; bỏ qua {masked} chiều state đã che" if masked else ""
    if mismatches:
        shown = "; ".join(mismatches[:SHOW]) + (f" (+{len(mismatches) - SHOW})" if len(mismatches) > SHOW else "")
        return Gate1Check(
            name=NAME, label=LABEL, status="warn",
            reason=f"Thống kê chuẩn hóa của checkpoint không khớp {ref}: {len(mismatches)} giá trị lệch "
                   f"({shown}){masked_txt}",
            next_step=("Kiểm lại model được train trên dataset nào: gắn đúng dataset ở màn Model; fine-tune thì kiểm bộ chuẩn "
                       "hóa lấy từ dataset mới chứ không giữ của model cha"),
        )
    if compared == 0:
        return skip(f"Không có mean / std / min / max chung giữa checkpoint và {ref} để so")
    return Gate1Check(name=NAME, label=LABEL, status="pass",
                      reason=f"{compared} giá trị chuẩn hóa (state, action) khớp {ref}{masked_txt}")
