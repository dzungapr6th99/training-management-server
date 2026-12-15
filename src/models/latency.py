"""Ngưỡng độ trễ trên Jetson theo kiến trúc (ADR-026, NFR7).

Policy lập kế hoạch H bước (`chunk_size`), robot chạy k bước (`exec_steps`) rồi lập lại; trong lúc chờ kế hoạch mới robot
còn H − k bước của kế hoạch cũ. Độ trễ p95 phải nằm trong khoảng đó (chừa biên `MARGIN`). H = k thì không còn bước dự
phòng: robot đứng yên đúng bằng độ trễ, áp luật không dừng quá `GAP_LIMIT_MS`. Bản ghi thiếu H / k / Hz (lượt cũ) giữ
ngưỡng chung cũ `LEGACY_MS`.

Không import gì trong `src` (ADR-009): `services.gate2_service`, `services.verdict`, `services.jetson_bench_service` dùng chung.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

MARGIN = 0.8  # chỉ dùng 80% thời gian dự phòng: chừa biên cho dao động độ trễ
GAP_LIMIT_MS = 100.0  # NFR7: không dừng giữa hai chunk quá 100 ms
LEGACY_MS = 200.0  # NFR7 trước ADR-026: một ngưỡng chung cho mọi model


class LatencyBudget(BaseModel):
    """Ngưỡng p95 của một bundle và lý do (một câu, dùng trong lý do không đạt và trên giao diện)."""

    max_p95_ms: float = Field(description="p95 tối đa còn đạt (ms)")
    basis: str = Field(description="'spare' = từ bước dự phòng, 'no_spare' = H = k, 'legacy' = thiếu thông số bundle")
    note: str


def latency_budget(control_hz: float | None, chunk_size: int | None, exec_steps: int | None) -> LatencyBudget:
    """Ngưỡng p95 (ms) cho bundle chạy ở `control_hz`, kế hoạch `chunk_size` bước, chạy `exec_steps` bước mỗi lần."""
    if not control_hz or not chunk_size or not exec_steps or control_hz <= 0 or exec_steps <= 0:
        return LatencyBudget(max_p95_ms=LEGACY_MS, basis="legacy",
                             note=f"bundle không ghi số bước kế hoạch / chạy: dùng ngưỡng chung cũ {LEGACY_MS:.0f} ms")
    spare = chunk_size - exec_steps
    if spare <= 0:
        return LatencyBudget(max_p95_ms=GAP_LIMIT_MS, basis="no_spare",
                             note=f"kế hoạch {chunk_size} bước, chạy hết {exec_steps} bước: robot đứng chờ lúc suy luận, "
                                  f"tối đa {GAP_LIMIT_MS:.0f} ms")
    window = spare / control_hz * 1000.0
    limit = round(MARGIN * window, 1)
    return LatencyBudget(max_p95_ms=limit, basis="spare",
                         note=f"còn {spare} bước dự phòng ở {control_hz:g} Hz = {window:.0f} ms, dùng "
                              f"{MARGIN:.0%}: tối đa {limit:.0f} ms")
