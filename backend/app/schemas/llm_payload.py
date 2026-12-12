from typing import Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

MAX_EVIDENCE_ITEMS = 100
MAX_URL_INDEX = 100
MAX_EVIDENCE_LENGTH = 512
MAX_LIMITATION_LENGTH = 256
MAX_LIMITATIONS = 6


class OutboundEvidence(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
    )

    evidence_id: str = Field(
        pattern=r"^E[0-9]{3}$",
        min_length=4,
        max_length=4,
    )

    source: Literal["text", "url"]

    category: str = Field(
        min_length=1,
        max_length=100,
    )

    evidence: str = Field(
        min_length=1,
        max_length=MAX_EVIDENCE_LENGTH,
    )

    url_index: int | None = Field(
        default=None,
        ge=1,
        le=MAX_URL_INDEX,
    )

    @model_validator(mode="after")
    def validate_source(self) -> Self:

        if self.source == "url" and self.url_index is None:
            raise ValueError(
                "URL evidence requires a URL index."
            )

        if self.source == "text" and self.url_index is not None:
            raise ValueError(
                "Text evidence must not have a URL index."
            )

        return self


class LLMPayload(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
    )

    risk_level: Literal["low", "medium", "high"]

    indicators: list[OutboundEvidence] = Field(
        max_length=MAX_EVIDENCE_ITEMS,
    )

    analysis_limitations: list[str] = Field(
        min_length=2,
        max_length=MAX_LIMITATIONS,
    )

    @model_validator(mode="after")
    def validate_payload(self) -> Self:

        evidence_ids = [
            item.evidence_id
            for item in self.indicators
        ]

        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError(
                "Duplicate evidence IDs are not allowed."
            )

        if any(
            not limitation.strip()
            or len(limitation) > MAX_LIMITATION_LENGTH
            for limitation in self.analysis_limitations
        ):
            raise ValueError(
                "Invalid analysis limitation."
            )

        return self