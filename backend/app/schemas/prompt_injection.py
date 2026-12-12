from typing import Literal

from pydantic import BaseModel, Field

PromptInjectionStatus = Literal[
    "SAFE",
    "INJECTION",
    "UNKNOWN",
]

DetectionReason = Literal[
    "injection_detected",
    "no_injection_detected",
    "invalid_input",
    "input_too_long",
    "model_unavailable",
    "inference_failed",
]


class PromptInjectionResult(BaseModel):
    status: PromptInjectionStatus

    injection_score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )

    threshold: float = Field(
        ge=0.0,
        le=1.0,
    )

    reason: DetectionReason

    model_version: str | None = None

    token_count: int | None = Field(
        default=None,
        ge=0,
    )

    latency_ms: float = Field(
        ge=0.0,
    )