"""Kiểm tra `image_resolution` của cổng 1 (spec 004, case X01): độ phân giải ảnh của checkpoint so với dataset gắn với nó.

Vì sao tồn tại: `cameras_match` chỉ so tên camera. Model học ở một độ phân giải mà nhận ảnh khác kích thước, không có bước
resize trong policy, vẫn chạy (backbone CNN nhận mọi kích thước) nhưng phân phối ảnh khác lúc train: lỗi im lặng.

Đọc bằng stdlib (như `normalizer_check`, ADR-014):
- checkpoint LeRobot: `config.json` → `input_features["observation.images.<cam>"].shape` = [C, H, W];
  bước resize hợp lệ của policy: `resize_imgs_with_padding` = [H, W] (SmolVLA, π0, X-VLA). ACT không có.
- dataset: `meta/info.json` → `features["observation.images.<cam>"].shape` = [H, W, C] (theo `names` nếu có).

Luật: H×W khớp mọi camera chung → pass; lệch mà có resize → pass kèm ghi chú; lệch không resize → fail; thiếu / không đọc
được thông tin hoặc không có camera chung → skip "chưa xác minh được". Không chặn mọi khác biệt độ phân giải.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.models.review import Gate1Check

NAME = "image_resolution"
LABEL = "Độ phân giải ảnh khớp dataset (hoặc có resize)"
PREFIX = "observation.images."
CHANNELS = (1, 3, 4)
SHOW = 3


def skip(reason: str, next_step: str | None = None) -> Gate1Check:
    return Gate1Check(name=NAME, label=LABEL, status="skip", reason=reason, next_step=next_step)


def _read(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _hw(shape: Any, names: Any = None, channels_first: bool | None = None) -> tuple[int, int] | None:
    """(H, W) từ shape 3 chiều; `names` (vd ["height","width","channels"]) thắng; không rõ thì đoán theo số kênh."""
    if (not isinstance(shape, list) or len(shape) != 3
            or not all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in shape)):
        return None
    if isinstance(names, list) and len(names) == 3 and all(isinstance(n, str) for n in names):
        lower = [n.lower() for n in names]
        if "height" in lower and "width" in lower:
            return shape[lower.index("height")], shape[lower.index("width")]
    if channels_first is None:
        channels_first = shape[0] in CHANNELS and shape[2] not in CHANNELS
    return (shape[1], shape[2]) if channels_first else (shape[0], shape[1])


def _features(data: dict, key: str) -> dict[str, Any]:
    feats = data.get(key)
    return {k.removeprefix(PREFIX): v for k, v in feats.items() if k.startswith(PREFIX)} if isinstance(feats, dict) else {}


def _resize(config: dict) -> tuple[int, int] | None:
    r = config.get("resize_imgs_with_padding")
    if isinstance(r, list) and len(r) == 2 and all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in r):
        return r[0], r[1]
    return None


def check_image_resolution(config_path: Path, info_path: Path) -> Gate1Check:
    config, info = _read(config_path), _read(info_path)
    if config is None or info is None:
        missing = config_path.name if config is None else f"meta/{info_path.name}"
        return skip(f"Chưa xác minh được: không đọc được {missing}",
                    "Kiểm ở máy có checkpoint và dataset, hoặc lập chỉ mục lại")
    model_cams, data_cams = _features(config, "input_features"), _features(info, "features")
    common = sorted(set(model_cams) & set(data_cams))
    if not common:
        return skip("Chưa xác minh được: checkpoint và dataset không có camera chung có shape (xem cameras_match)")
    unknown, diffs = [], []
    for cam in common:
        m = _hw((model_cams[cam] or {}).get("shape") if isinstance(model_cams[cam], dict) else None,
                channels_first=True)
        d_feat = data_cams[cam] if isinstance(data_cams[cam], dict) else {}
        d = _hw(d_feat.get("shape"), d_feat.get("names"))
        if m is None or d is None:
            unknown.append(cam)
        elif m != d:
            diffs.append(f"{cam}: model {m[0]}×{m[1]}, dataset {d[0]}×{d[1]}")
    if unknown and not diffs:
        return skip(f"Chưa xác minh được: thiếu / sai shape ảnh ở {', '.join(unknown)}")
    if not diffs:
        return Gate1Check(name=NAME, label=LABEL, status="pass", reason=f"{len(common)} camera cùng độ phân giải")
    listed = "; ".join(diffs[:SHOW]) + (f" (+{len(diffs) - SHOW})" if len(diffs) > SHOW else "")
    resize = _resize(config)
    if resize:
        return Gate1Check(name=NAME, label=LABEL, status="pass",
                          reason=f"Lệch độ phân giải ({listed}) nhưng policy resize ảnh về {resize[0]}×{resize[1]} "
                                 "(resize_imgs_with_padding)")
    return Gate1Check(
        name=NAME, label=LABEL, status="fail",
        reason=f"Lệch độ phân giải, policy không có bước resize: {listed}",
        next_step="Huấn luyện lại ở độ phân giải của dataset / camera robot, hoặc gắn model với đúng dataset",
    )
