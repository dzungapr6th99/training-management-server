"""Phân loại cách sửa một mục kiểm tra tĩnh không đạt (luật cố định, để trợ lý AI không tự đoán loại lỗi).

Kiểm tra tĩnh hỏng hầu hết vì **gắn sai** (robot / dataset / tác vụ) hoặc **dữ liệu sai**: huấn luyện lại đúng cấu hình cũ ra
đúng lỗi cũ, nên "huấn luyện lại" chỉ là cách sửa của loại `fix_data`, sau khi đã sửa dataset.

- `relink`: checkpoint đúng nhưng gắn nhầm robot / tác vụ (số chiều, camera, cột khớp của robot khác). Sửa: gắn lại (với
  checkpoint từ Hugging Face: nhập lại với tác vụ đúng). Không huấn luyện lại.
- `fix_data`: dữ liệu hay checkpoint hỏng (phương sai 0, độ phân giải, thiếu thống kê, quy ước grasp / fps, dataset cũ).
  Sửa dataset rồi mới huấn luyện lại.
- `fix_robot`: mô tả robot (embodiment.yaml / URDF) lỗi hoặc thiếu. Sửa robot; checkpoint không có lỗi.
- `fix_export`: bản nén (ONNX) lệch bản gốc. Sửa bước xuất rồi kiểm lại.
- `fix_training`: dữ liệu và gắn đều đúng, nhưng **cách huấn luyện** làm model không đọc được câu lệnh (mục "Đọc câu
  lệnh"). Huấn luyện lại **với cách train khác** (bước cụ thể ở `next_step` của mục); train lại đúng cấu hình cũ ra đúng lỗi
  cũ.
"""

from __future__ import annotations

from typing import Literal

FixKind = Literal["relink", "fix_data", "fix_robot", "fix_training", "fix_export"]

ACTION: dict[str, str] = {
    "relink": "Gắn lại checkpoint cho đúng robot / tác vụ (checkpoint từ Hugging Face: nhập lại với tác vụ đúng); "
              "không huấn luyện lại",
    "fix_data": "Sửa dataset (hoặc chọn dataset đúng) rồi mới huấn luyện lại",
    "fix_robot": "Sửa mô tả robot (embodiment.yaml / URDF); checkpoint không cần đổi",
    "fix_export": "Sửa bước xuất bản nén (export_bundle.py) rồi kiểm lại; không cần huấn luyện lại",
    "fix_training": "Huấn luyện lại với cách train khác (không phải cấu hình cũ): làm theo các bước ghi ở mục Đọc câu lệnh, "
                    "rồi kiểm lại mục đó trước khi chạy đánh giá",
}
# Thứ tự xử lý khi có nhiều lỗi: sửa robot trước (mọi kiểm tra khác so với nó), rồi gắn lại, rồi dữ liệu, rồi cách train
# (train lại một lần với dữ liệu đã đúng), rồi bản nén
ORDER: tuple[str, ...] = ("fix_robot", "relink", "fix_data", "fix_training", "fix_export")

_OTHER_ROBOT = ("không khớp không gian khớp", "robot khác", "khác robot")


def fix_kind(name: str, status: str, reason: str = "") -> FixKind | None:
    """Loại cách sửa của một mục; mục đạt / bỏ qua thì None."""
    if status not in ("fail", "warn"):
        return None
    low = (reason or "").lower()
    if name in ("dims_match", "cameras_match"):
        # robot chưa khai số chiều / camera là lỗi của robot, còn lại là gắn nhầm
        return "fix_robot" if "chưa khai" in low or "robot chưa có" in low else "relink"
    if name == "joint_convention":
        if "không đọc được" in low:  # embodiment.yaml / URDF của robot hỏng
            return "fix_robot"
        return "relink" if any(k in low for k in _OTHER_ROBOT) else "fix_data"
    if name in ("state_variance", "image_resolution", "dataset_stats", "dataset_current", "stats_fingerprint"):
        return "fix_data"
    if name == "robot_assets":
        return "fix_robot"
    if name == "deploy_build":
        return "fix_export"
    if name == "instruction_grounding":
        return "fix_training"
    return None


def fix_plan(checks: list[dict]) -> list[dict]:
    """Các bước sửa cho những mục **không đạt** (cảnh báo không chặn nên không vào kế hoạch), gộp theo loại, đúng thứ tự."""
    groups: dict[str, list[str]] = {}
    for c in checks:
        if c.get("status") != "fail":
            continue
        kind = fix_kind(c.get("name", ""), "fail", c.get("reason", ""))
        if kind:
            groups.setdefault(kind, []).append(c.get("label") or c.get("name", ""))
    return [{"fix_kind": k, "action": ACTION[k], "checks": groups[k]} for k in ORDER if k in groups]
