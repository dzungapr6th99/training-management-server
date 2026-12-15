"""Kết quả cổng 2: sim trên server, Jetson chạy đúng bundle sẽ triển khai (ADR-010, PRD FR11).

Một lượt chạy = một file episode (mỗi dòng một episode: seed, success, khoảng cách tay–khối…) do script sim ghi, kèm một file
mô tả (checkpoint, Jetson, bản ROS, độ trễ nếu đo được). Mọi số ở đây do backend tính từ hai file đó; frontend chỉ hiện.
"""

from __future__ import annotations

from typing import Literal, Protocol

from pydantic import BaseModel, Field

Gate2Verdict = Literal["pass", "warn", "fail"]


class Gate2Run(BaseModel):
    run_id: str
    model_id: str
    bundle_version: str | None = None
    device: str = Field(description="Jetson chạy model, vd 'Jetson AGX Orin 32 GB (30 W)'")
    ros_distro: str | None = None
    sim_host: str | None = Field(default=None, description="Máy chạy sim (server)")
    operator: str | None = None
    ran_at: str | None = None
    n: int = Field(description="Số episode")
    k: int = Field(description="Số episode thành công")
    rate: float
    lo: float = Field(description="Cận dưới Wilson 95%")
    hi: float = Field(description="Cận trên Wilson 95%")
    seed_first: int | None = None
    seed_last: int | None = None
    failed_seeds: list[int] = Field(default_factory=list)
    hand_dist_median_m: float | None = Field(default=None, description="Khoảng cách tay–khối cuối episode, trung vị (m)")
    infer_ms_median: float | None = None
    infer_ms_p95: float | None = Field(default=None, description="None = lượt này không ghi độ trễ suy luận")
    react_ms_p95: float | None = Field(
        default=None,
        description="p95 từ lúc nhận quan sát tới khi chunk lệnh sẵn sàng (ngưỡng NFR7 dùng số này khi có); None = bản ghi cũ",
    )
    latency_budget_ms: float = Field(default=200.0, description="Ngưỡng p95 của bundle này (ADR-026)")
    latency_kind: str = Field(default="legacy", description="'spare' | 'no_spare' | 'legacy' (thiếu thông số bundle)")
    latency_basis: str | None = Field(default=None, description="Ngưỡng tính thế nào, một câu")
    verdict: Gate2Verdict
    reasons: list[str] = Field(default_factory=list, description="Vì sao không đạt / chưa chắc; rỗng khi đạt")
    notes: str | None = None


class Gate2Reader(Protocol):
    """Cổng đọc kết quả cổng 2 — `services.gate2_service` hiện thực."""

    def list_runs(self, model_id: str | None = None) -> list[Gate2Run]: ...
