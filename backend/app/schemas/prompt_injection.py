
from typing import Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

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


FAILURE_REASONS = frozenset({
    "invalid_input",
    "input_too_long",
    "model_unavailable",
    "inference_failed",
})


class PromptInjectionResult(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        allow_inf_nan=False,
    )

    status: PromptInjectionStatus

    injection_score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )

    threshold: float = Field(
        gt=0.0,
        lt=1.0,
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

    @model_validator(mode="after")
    def validate_detection_result(self) -> Self:
        """Validate consistency of the detection result."""

        # UNKNOWN represents an unsuccessful or unsupported
        # classification attempt.
        if self.status == "UNKNOWN":

            if self.injection_score is not None:
                raise ValueError(
                    "UNKNOWN status must not contain "
                    "an injection score."
                )

            if self.reason not in FAILURE_REASONS:
                raise ValueError(
                    "UNKNOWN status requires a failure reason."
                )

            return self

        # SAFE and INJECTION require successful inference.
        if self.injection_score is None:
            raise ValueError(
                "Successful classification requires "
                "an injection score."
            )

        if (
            self.model_version is None
            or not self.model_version.strip()
        ):
            raise ValueError(
                "Successful classification requires "
                "a valid model version."
            )

        if (
            self.token_count is None
            or self.token_count <= 0
        ):
            raise ValueError(
                "Successful classification requires "
                "a positive token count."
            )

        # Validate SAFE classification.
        if self.status == "SAFE":

            if self.injection_score >= self.threshold:
                raise ValueError(
                    "SAFE injection score must be "
                    "below the classification threshold."
                )

            if self.reason != "no_injection_detected":
                raise ValueError(
                    "Invalid reason for SAFE status."
                )

        # Validate INJECTION classification.
        elif self.status == "INJECTION":

            if self.injection_score < self.threshold:
                raise ValueError(
                    "INJECTION score must be at or above "
                    "the classification threshold."
                )

            if self.reason != "injection_detected":
                raise ValueError(
                    "Invalid reason for INJECTION status."
                )

        return self
