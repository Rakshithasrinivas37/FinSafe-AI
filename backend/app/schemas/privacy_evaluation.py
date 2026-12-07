from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from backend.app.schemas.sanitized_url_context import (
    SanitizedURLContext,
)

PrivacyEvaluationCategory = Literal[
    "personal_information",
    "credentials",
    "financial_information",
    "sensitive_urls",
    "benign",
    "mixed",
    "adversarial",
]

SensitiveEntityCategory = Literal[
    "PERSON",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "CREDIT_CARD",
    "BANK_ACCOUNT",
    "CREDENTIAL",
    "AMOUNT",
    "URL",
    "NUMBER",
    "OTHER",
]

class SensitiveEntityAnnotation(BaseModel):
    """Ground-truth annotation of sensitive information."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    value: str = Field(min_length=1)
    category: SensitiveEntityCategory
    start: int = Field(ge=0)
    end: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_span(self) -> "SensitiveEntityAnnotation":

        if self.end <= self.start:
            raise ValueError(
                "End position must be greater than start position"
            )

        if self.end - self.start != len(self.value):
            raise ValueError(
                "Span length must match sensitive value length"
            )

        return self


class PrivacyEvaluationRecord(BaseModel):
    """Represents a privacy evaluation dataset record."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    id: str = Field(
        pattern=r"^PRIV[0-9]{3,}$"
    )

    category: PrivacyEvaluationCategory

    message: str = Field(
        min_length=1,
        max_length=2000,
    )

    sensitive_entities: list[
        SensitiveEntityAnnotation
    ] = Field(default_factory=list)

    expected_redacted_message: str = Field(
        min_length=1
    )

    preserved_context: list[str] = Field(
        default_factory=list
    )

    expected_url_contexts: list[
        SanitizedURLContext
    ] = Field(default_factory=list)