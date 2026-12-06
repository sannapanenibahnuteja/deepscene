"""Validated public HTTP contracts for DeepScene."""

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ErrorResponse(BaseModel):
    detail: str | list[dict[str, Any]]


class RegisterRequest(StrictModel):
    email: EmailStr = Field(max_length=320)
    password: str = Field(min_length=12, max_length=128)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        return value.casefold()


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    email: EmailStr
    created_at: datetime


class TokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int


class UploadResponse(BaseModel):
    image_id: UUID
    job_id: UUID
    width: int
    height: int
    status: Literal["awaiting_input"] = "awaiting_input"


class Placement(StrictModel):
    """An insertion rectangle in normalized image coordinates."""

    x: float = Field(default=0.3, ge=0, lt=1)
    y: float = Field(default=0.4, ge=0, lt=1)
    width: float = Field(default=0.4, gt=0, le=1)
    height: float = Field(default=0.5, gt=0, le=1)

    @model_validator(mode="after")
    def validate_rectangle(self) -> "Placement":
        if self.x + self.width > 1.00000001 or self.y + self.height > 1.00000001:
            raise ValueError("placement must fit inside the image")
        if self.width * self.height > 0.85:
            raise ValueError("placement may cover at most 85% of the image")
        return self


class GenerateRequest(StrictModel):
    job_id: UUID
    mode: Literal["insert", "full_scene"] = "insert"
    prompt: str = Field(min_length=1, max_length=2000)
    negative_prompt: str = Field(default="", max_length=2000)
    guidance_scale: float = Field(default=5.0, ge=0, le=20)
    steps: int = Field(default=30, ge=1, le=100)
    quality: Literal["draft", "balanced", "detail"] = "balanced"
    sampler: Literal["checkpoint", "dpmpp_2m"] = "checkpoint"
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)
    placement: Placement = Field(default_factory=Placement)
    strength: float = Field(default=1.0, ge=0.1, le=1)
    controlnet_conditioning_scale: float = Field(default=0.0, ge=0, le=2)
    shadow_opacity: float = Field(default=0.3, ge=0, le=0.8)
    shadow_blur: float = Field(default=12.0, ge=0, le=50)
    color_method: Literal["lab", "histogram", "none"] = "none"

    @field_validator("prompt")
    @classmethod
    def nonblank_prompt(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("prompt must contain non-whitespace characters")
        return value

    @model_validator(mode="after")
    def validate_full_scene(self) -> "GenerateRequest":
        if self.mode == "full_scene" and (self.strength != 1 or self.controlnet_conditioning_scale != 0):
            raise ValueError("full_scene requires strength=1 and controlnet_conditioning_scale=0; source pixels are not used")
        return self


JobStatus = Literal["awaiting_input", "queued", "running", "completed", "failed", "cancelled"]


class JobStatusResponse(BaseModel):
    job_id: UUID
    status: JobStatus
    progress: int
    stage: str
    error: str | None = None
    updated_at: datetime


class JobResponse(JobStatusResponse):
    image_id: UUID
    params: dict[str, Any]
    attempts: int
    created_at: datetime
    queued_at: datetime | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    result_url: str | None = None
    result_metadata: dict[str, Any] | None = None


class HealthResponse(BaseModel):
    status: Literal["healthy", "unhealthy"]
    database: Literal["ok", "unavailable"]
    redis: Literal["ok", "unavailable"]
