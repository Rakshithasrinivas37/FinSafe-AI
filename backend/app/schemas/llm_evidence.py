
from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator


class LLMEvidence(BaseModel):
    evidence_id: str = Field(
        pattern=r"^E[0-9]{3,}$"
    )

    source: Literal["text", "url"]

    category: str = Field(min_length=1)

    evidence: str = Field(min_length=1)

    url_index: int | None = Field(
        default=None,
        ge=1,
    )

    @model_validator(mode="after")
    def validate_source(self) -> Self:
        """Validate the relationship between source and URL index."""

        if self.source == "url" and self.url_index is None:
            raise ValueError(
                "URL evidence requires a URL index."
            )

        if self.source == "text" and self.url_index is not None:
            raise ValueError(
                "Text evidence must not have a URL index."
            )

        return self
