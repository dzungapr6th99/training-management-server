"""Schema cho GPU Runner phân tán, xác thực theo chủ sở hữu và đồng bộ HF Hub (ADR-020)."""

from __future__ import annotations

from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from src.models.auth import Identity

RunnerVisibility = Literal["private", "lab"]
RunnerStatus = Literal["online", "busy", "offline"]
RunnerJobOutcome = Literal["succeeded", "failed", "cancelled"]


class RunnerError(Exception):
    """Lỗi nghiệp vụ / xác thực của GPU Runner."""

    def __init__(self, detail: str, status_code: int = 400):
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code


class RunnerCapabilities(BaseModel):
    gpu_name: str | None = None
    gpu_count: int = 0
    gpu_vram_gb: float | None = None
    gpu_vram_free_gb: float | None = None
    gpu_driver: str | None = None
    cpu_model: str | None = None
    cpu_cores: int | None = None
    arch: str | None = None
    ram_total_gb: float | None = None
    ram_free_gb: float | None = None
    disk_free_gb: float | None = None
    has_isaac_sim: bool = False
    runners: list[str] = Field(default_factory=list)
    jetson_ssh: list[str] = Field(
        default_factory=list, description="Jetson runner này điều khiển được qua SSH (ADR-025), nhận job jetson_bench"
    )
    live_session: bool = Field(
        default=False, description="có phiên sim kệ hàng + Robot Agent trên Jetson ([live] trong config.toml), nhận job "
                                   "live_session (ADR-028)"
    )
    os: str | None = None
    hostname: str | None = None


class RunnerCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    visibility: RunnerVisibility = "private"
    capabilities: RunnerCapabilities = Field(default_factory=RunnerCapabilities)


class RunnerCreatedResponse(BaseModel):
    id: str
    name: str
    owner_email: str
    visibility: RunnerVisibility
    token: str
    created_at: str


class RunnerSummary(BaseModel):
    id: str
    name: str
    owner_email: str
    visibility: RunnerVisibility
    capabilities: RunnerCapabilities
    status: RunnerStatus
    current_job_id: int | None = None
    last_seen_at: str | None = None
    created_at: str
    cancel_requested: bool = Field(
        default=False, description="Chỉ ở trả lời heartbeat: server yêu cầu dừng job đang chạy (bấm Hủy trên web)"
    )


class RunnerHeartbeatRequest(BaseModel):
    capabilities: RunnerCapabilities | None = None
    current_job_id: int | None = None


class RunnerClaimRequest(BaseModel):
    capabilities: RunnerCapabilities | None = None


class RunnerClaimedJob(BaseModel):
    id: int
    type: str
    name: str | None = None
    command: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    hf_token: str | None = Field(
        default=None,
        description="Token Hugging Face riêng của chủ job; chỉ gửi khi runner là của chính người đó (không lưu vào job)",
    )


class RunnerClaimResponse(BaseModel):
    job: RunnerClaimedJob | None = None


class RunnerLogRequest(BaseModel):
    text: str = Field(min_length=1, max_length=200_000)


class RunnerFinishRequest(BaseModel):
    status: RunnerJobOutcome
    exit_code: int = 0
    wall_seconds: float | None = None
    result: dict[str, Any] | None = None


class RunnerManager(Protocol):
    """Protocol cho `RunnerService` (ADR-009: `api/` không import `services/`)."""

    def create_runner(self, identity: Identity, req: RunnerCreateRequest) -> RunnerCreatedResponse: ...
    def list_runners(self, identity: Identity) -> list[RunnerSummary]: ...
    def revoke_runner(self, runner_id: str, identity: Identity) -> None: ...
    def authenticate(self, raw_token: str) -> dict[str, Any]: ...
    def heartbeat(self, runner: dict[str, Any], req: RunnerHeartbeatRequest) -> RunnerSummary: ...
    def claim_job(self, runner: dict[str, Any], req: RunnerClaimRequest) -> RunnerClaimResponse: ...
    def append_log(self, runner: dict[str, Any], job_id: int, text: str) -> None: ...
    def finish_job(self, runner: dict[str, Any], job_id: int, req: RunnerFinishRequest) -> None: ...
