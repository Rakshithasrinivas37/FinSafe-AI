from typing import Annotated

from pydantic import BaseModel, Field, StrictBool, field_validator

from backend.app.schemas.deterministic_atomic_guidance import (
    DeterministicAtomicGuidance,
)
from backend.app.schemas.financial_classification import (
    FinancialClassification,
)
from backend.app.schemas.grounded_guidance import GroundedGuidance
from backend.app.schemas.indicators import DetectedIndicator
from backend.app.schemas.risk import RiskAssessment
from backend.app.schemas.url_detection import URLDetectionResult


class MessageAnalysisRequest(BaseModel):
    message: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Message that needs to be analyzed"
    )

    jurisdiction: str | None = Field(
        default=None,
        description="Optional jursidiction or Country code"
    )

    external_processing_consent: StrictBool = Field(
        default=False,
        description=(
            "Consent to send privacy-screened message "
            "content to an external AI provider."
        ),
    )

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Message cannot be empty")

        return value


class MessageAnalysisResponse(BaseModel):
    status: str
    message: str
    analysis: str

    indicators: list[DetectedIndicator] = Field(
        default_factory=list
    )

    risk_assessment: RiskAssessment

    url_results: list[URLDetectionResult] = Field(
        default_factory=list,
        exclude=True,
    )

    classification_status: str

    financial_classification: FinancialClassification

    grounded_guidance: Annotated[
        GroundedGuidance | DeterministicAtomicGuidance,
        Field(discriminator="generation_method"),
    ] | None = None
