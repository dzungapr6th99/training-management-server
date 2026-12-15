"""Phạm vi huấn luyện của shelf picking (đề xuất của Đạt, 30/11): bốn nhóm thay đổi cảnh, trục 0–100 (map-v1).

Hai đầu trục là vùng Final Test do hệ thống khóa; khoảng train phải tránh vùng đó, rộng ít nhất 10, và chừa ít nhất 10 đơn
vị OOD Validation. Frontend kiểm cùng luật để báo sớm (`lib/shelfScope.ts`); kết quả ở đây là chuẩn.
"""

from __future__ import annotations

GROUPS = ("visual", "spatial", "geometry", "physical")
GROUP_NAMES = {
    "visual": "Ánh sáng và màu",
    "spatial": "Vị trí, hướng, độ chật, che khuất",
    "geometry": "Kích thước kệ và vật",
    "physical": "Khối lượng và ma sát",
}
TEST_LO, TEST_HI = 10.0, 90.0
MIN_TRAIN_WIDTH = 10.0
MIN_OOD = 10.0
MAP_VERSION = "map-v1"
# Nhóm sim đã đổi được (shelf_pick_sim.py, apply_scope / layout); nhóm còn lại vẫn ghi khoảng nhưng cảnh giữ cố định.
APPLIED = ("visual", "spatial", "physical")


def check_ranges(ranges: dict[str, tuple[float, float]]) -> list[str]:
    """Lỗi theo luật của Đạt (rỗng = hợp lệ). Đủ cả bốn nhóm."""
    errors = []
    missing = [g for g in GROUPS if g not in ranges]
    if missing:
        return [f"thiếu nhóm: {', '.join(missing)}"]
    extra = [g for g in ranges if g not in GROUPS]
    if extra:
        return [f"nhóm không có: {', '.join(extra)}"]
    for g in GROUPS:
        lo, hi = (float(v) for v in ranges[g])
        name = GROUP_NAMES[g]
        if not 0 <= lo <= hi <= 100:
            errors.append(f"{name}: giá trị không hợp lệ")
            continue
        if lo < TEST_LO:
            errors.append(f"{name}: biên dưới {lo:g} chạm vùng Final Test [0, {TEST_LO:g}) đã khóa")
        if hi > TEST_HI:
            errors.append(f"{name}: biên trên {hi:g} chạm vùng Final Test ({TEST_HI:g}, 100] đã khóa")
        if hi - lo < MIN_TRAIN_WIDTH:
            errors.append(f"{name}: khoảng train cần rộng ít nhất {MIN_TRAIN_WIDTH:g}")
        ood = max(0.0, lo - TEST_LO) + max(0.0, TEST_HI - hi)
        if ood < MIN_OOD:
            errors.append(f"{name}: còn {ood:g} đơn vị OOD Validation, cần ít nhất {MIN_OOD:g}")
    return errors
