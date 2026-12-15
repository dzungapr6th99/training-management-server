"""Phần dùng chung của sim giả và policy server giả (spec 003). Không phải mô phỏng thật: chỉ để kết quả đánh giá thay
đổi theo nhiễu, dùng cho test và báo cáo minh họa (ghi rõ là minh họa)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.services.eval_wire import recv_msg, send_msg  # noqa: E402,F401

N_ACTION_STEPS = 10


def ref_image(cam: int) -> np.ndarray:
    """Ảnh cố định của một camera: nền chuyển màu + một khối màu ở giữa."""
    y, x = np.mgrid[0:256, 0:256]
    img = np.stack([60 + x * 0.4, 70 + y * 0.35, 90 + 0 * x + 20 * cam], axis=-1)
    img[96:160, 96:160] = [200, 40 + 30 * cam, 40]
    return img.clip(0, 255).astype(np.uint8)


def task_text(kind: str, seed: int) -> str:
    rng = np.random.default_rng(seed)
    color = ["red", "green", "blue", "yellow", "orange"][int(rng.integers(5))]
    if kind == "dual":
        return f"pick up the {color} cube"
    noun = ["cube", "flat block", "cylinder", "roller"][int(rng.integers(4))]
    return f"put the {color} {noun} on the pallet"
