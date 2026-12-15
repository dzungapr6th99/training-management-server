"""Configuration for the local fallback only."""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class LocalAgentSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LOCAL_AGENT_", env_file=".env", env_file_encoding="utf-8", extra="ignore")

    fallback_enabled: bool = False
    eval_summary_enabled: bool = False
    eval_compare_enabled: bool = False
    trial_detail_enabled: bool = False
    checkpoint_repair_enabled: bool = False
    train_advice_enabled: bool = False
    train_design_enabled: bool = False
    train_job_enabled: bool = False
    eval_job_enabled: bool = False
    screening_form_enabled: bool = False
    app_status_enabled: bool = False
    task_guide_enabled: bool = False
    memory_items: int = Field(default=3, ge=1, le=10)
    ollama_url: str = "http://127.0.0.1:11435"
    model: str = "qwen3:4b"
    context_tokens: int = Field(default=4096, ge=1024, le=16384)
    timeout_seconds: float = Field(default=25, gt=0, le=120)
    primary_timeout_seconds: float = Field(default=35, gt=0, le=90)
