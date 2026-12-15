"""Đo bundle trên Jetson (ADR-025): yêu cầu tạo job `jetson_bench` và kết quả đã lưu.

Runner trong lab (khả năng `jetson_ssh`) chép bundle sang Jetson qua SSH, dựng engine TensorRT FP16 với một
optimization profile cho độ dài câu lệnh, đo phân vị độ trễ bằng `trtexec` và, khi có quan sát thật, so action FP16 với
FP32. Kết quả lưu Neon (bảng `jetson_bench`), không ghi file trên máy chủ.
"""

from __future__ import annotations

from typing import Any, Protocol

from pydantic import BaseModel, Field, model_validator

from src.models.auth import Identity

NFR7_P95_MS = 200.0  # ngưỡng chung cũ của NFR7; nay theo bundle (src/models/latency.py, ADR-026)


class JetsonBenchRequest(BaseModel):
    """Bundle lấy từ thư mục trên máy runner hoặc từ kho Hugging Face (ghim commit)."""

    bundle_dir: str | None = Field(default=None, description="Thư mục bundle trên máy runner (có manifest.json)")
    bundle_hf_repo: str | None = Field(default=None, description="Kho HF chứa bundle")
    bundle_hf_revision: str | None = Field(default=None, description="Commit SHA của kho")
    bundle_subdir: str | None = Field(default=None, description="Thư mục bundle trong kho")
    obs_dir: str | None = Field(default=None, description="Quan sát thật trên máy runner để so FP16 với FP32")
    lengths: list[int] = Field(default_factory=lambda: [2, 8, 16, 32], description="Độ dài câu lệnh (token) để đo")
    iterations: int = Field(default=200, ge=10, le=5000)
    runner_id: str | None = Field(default=None, description="Chỉ định runner; bỏ trống thì runner nào có Jetson nhận")

    @model_validator(mode="after")
    def _source(self) -> JetsonBenchRequest:
        if not self.bundle_dir and not (self.bundle_hf_repo and self.bundle_hf_revision):
            raise ValueError("Cần bundle_dir hoặc bundle_hf_repo + bundle_hf_revision")
        if any(n < 1 or n > 512 for n in self.lengths):
            raise ValueError("Độ dài câu lệnh phải trong 1–512 token")
        return self


class JetsonBenchQueued(BaseModel):
    job_id: int


class JetsonBenchRecord(BaseModel):
    job_id: int
    bundle_id: str | None = None
    bundle_version: str | None = None
    onnx_sha256: str | None = None
    device: str | None = Field(default=None, description="Model board, vd. NVIDIA Jetson AGX Orin Developer Kit")
    tensorrt: str | None = None
    p95_ms: float = Field(description="p95 lớn nhất qua các độ dài câu lệnh đã đo (FP16), riêng engine (trtexec)")
    latency_budget_ms: float = Field(default=NFR7_P95_MS, description="Ngưỡng p95 của bundle (ADR-026)")
    latency_basis: str | None = Field(default=None, description="Ngưỡng tính thế nào, một câu")
    passes_latency: bool = Field(description="p95 ≤ ngưỡng của bundle; số riêng engine nên chưa thay được số đo cả vòng")
    parity_max_abs: float | None = Field(default=None, description="Lệch action lớn nhất FP16 so với FP32, đơn vị khớp")
    parity_observations: int | None = None
    all_finite: bool | None = None
    runner_name: str | None = None
    owner_email: str | None = None
    created_at: str
    result: dict[str, Any] = Field(default_factory=dict, description="Toàn bộ JSON jetson-bench-v1")


class JetsonBenchManager(Protocol):
    def submit(self, identity: Identity, req: JetsonBenchRequest) -> int: ...

    def records(self, bundle_id: str | None = None) -> list[JetsonBenchRecord]: ...

    def record_result(self, job: dict[str, Any], runner_name: str | None, result: dict[str, Any]) -> None: ...
