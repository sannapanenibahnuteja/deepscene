"""Validated environment configuration; secrets never have runnable defaults."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", case_sensitive=False
    )

    app_name: str = "DeepScene"
    environment: Literal["development", "test", "production"] = "development"
    debug: bool = False
    log_level: str = "INFO"
    database_url: str = "postgresql+psycopg://deepscene:deepscene@localhost:5432/deepscene"
    redis_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/1"
    secret_key: str = Field(min_length=32)
    access_token_expire_minutes: int = Field(default=60, ge=1, le=10080)
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:3000"])
    storage_root: Path = Path("data/storage")
    max_upload_mb: int = Field(default=20, ge=1, le=100)
    max_image_pixels: int = Field(default=16_000_000, ge=1024, le=100_000_000)
    max_image_side: int = Field(default=4096, ge=64, le=16384)
    generation_max_side: int = Field(default=1024, ge=256, le=2048, multiple_of=8)
    rate_limit_per_minute: int = Field(default=60, ge=1)
    auth_rate_limit_per_minute: int = Field(default=10, ge=1)
    task_time_limit: int = Field(default=3600, ge=60)
    task_soft_time_limit: int = Field(default=3540, ge=30)
    job_max_attempts: int = Field(default=3, ge=1, le=10)
    processing_lease_seconds: int = Field(default=120, ge=30)
    queue_visibility_timeout: int = Field(default=7200, ge=120)
    queued_retry_seconds: int = Field(default=90, ge=30)
    sam2_model_id: str = "facebook/sam2.1-hiera-small"
    depth_model_id: str = "depth-anything/Depth-Anything-V2-Small-hf"
    inpaint_model_id: str = "OzzyGT/RealVisXL_V4.0_inpainting"
    inpaint_variant: str | None = "fp16"
    scene_model_id: str = "SG161222/RealVisXL_V5.0"
    scene_variant: str | None = "fp16"
    controlnet_model_id: str = "diffusers/controlnet-depth-sdxl-1.0"
    controlnet_variant: str | None = "fp16"
    device: Literal["auto", "cpu", "cuda"] = "auto"
    enable_cpu_offload: bool = True
    model_cache_dir: Path = Path("data/models")
    hf_token: str | None = None
    model_local_files_only: bool = True
    torch_num_threads: int = Field(default=4, ge=1, le=128)

    @field_validator("secret_key")
    @classmethod
    def reject_example_secrets(cls, value: str) -> str:
        if len(set(value)) < 10 or any(
            marker in value.lower() for marker in ("change-me", "changeme", "replace-me", "your-secret")
        ):
            raise ValueError("SECRET_KEY must be a freshly generated random secret")
        return value

    @field_validator("log_level")
    @classmethod
    def valid_log_level(cls, value: str) -> str:
        value = value.upper()
        if value not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError("Invalid logging level")
        return value

    @model_validator(mode="after")
    def validate_runtime(self) -> "Settings":
        if self.task_soft_time_limit >= self.task_time_limit:
            raise ValueError("TASK_SOFT_TIME_LIMIT must be less than TASK_TIME_LIMIT")
        if self.queue_visibility_timeout <= self.task_time_limit:
            raise ValueError("QUEUE_VISIBILITY_TIMEOUT must exceed TASK_TIME_LIMIT")
        if self.environment == "production":
            if not self.database_url.startswith("postgresql+psycopg://"):
                raise ValueError("Production requires PostgreSQL with psycopg")
            if self.debug or "*" in self.cors_origins:
                raise ValueError("Production requires DEBUG=false and explicit CORS origins")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
