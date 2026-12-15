from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
)

from backend.app.schemas.financial_classification import (
    Classification,
    ExplanationText,
    IndicatorCategory,
    RiskLevel,
    ScamType,
    ShortText,
)

EvidenceID = Annotated[
    str,
    StringConstraints(pattern=r"^E[0-9]{3,}$"),
]


class ReferenceIndicator(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
    )

    category: IndicatorCategory

    evidence_ids: tuple[EvidenceID, ...] = Field(
        min_length=1,
        max_length=4,
    )

    explanation: ExplanationText


class ReferenceClassification(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
    )

    classification: Classification
    risk_level: RiskLevel

    scam_types: tuple[ScamType, ...] = Field(
        max_length=12,
    )

    indicators: tuple[ReferenceIndicator, ...] = Field(
        max_length=20,
    )

    summary: ExplanationText

    recommended_actions: tuple[ShortText, ...] = Field(
        min_length=1,
        max_length=6,
    )

    limitations: tuple[ShortText, ...] = Field(
        min_length=1,
        max_length=6,
    )