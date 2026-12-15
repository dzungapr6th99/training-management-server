"""Bản demo (`DEMO_MODE=true`): tool chạy job của copilot theo đúng luật của route API tương ứng.

Vì sao tồn tại: route API chặn bằng `forbid_in_demo` / `forbid_heavy_train_in_demo`, còn tool của agent gọi thẳng service
sau khi người dùng bấm duyệt, nên trước đây ai mở được chat trên demo cũng chạy được job GPU (review PR #86). Kiểm ở bước
act, TRƯỚC thẻ phê duyệt: không xin duyệt một job sẽ không chạy, lý do thành dữ kiện cho vòng reason sau.
"""

from __future__ import annotations

from typing import Any

from src.config import get_settings
from src.models.auth import demo_disabled_reason, demo_heavy_train_reason

# Tool -> route bị chặn hẳn trên demo: /jobs/generate-shelf, /jobs/generate, /shelf-local/screening + /extend,
# /shelf-local/jobs/train.
DEMO_DISABLED_TOOLS: frozenset[str] = frozenset({
    "generate_shelf_dataset",
    "generate_orca_dataset",
    "rerun_shelf_local_eval",
    "train_shelf_local",
})


def demo_precheck(tool_name: str, args: dict[str, Any]) -> str | None:
    """Lý do bản demo không chạy tool này, hoặc None. `train_policy` theo luật của POST /jobs/train (tới mức Thử nhanh);
    `start_checkpoint_check` theo POST /pipeline/ci (không chặn)."""
    demo = get_settings().demo_mode
    if tool_name in DEMO_DISABLED_TOOLS:
        return demo_disabled_reason(demo)
    if tool_name == "train_policy":
        try:
            steps, batch = int(args.get("steps") or 10000), int(args.get("batch_size") or 8)
        except (TypeError, ValueError):
            return None  # tham số sai: để tool báo lỗi như cũ
        return demo_heavy_train_reason(demo, steps, batch)
    return None
