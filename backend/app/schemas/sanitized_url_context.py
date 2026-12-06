from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from backend.app.schemas.url_indicators import URLIndicatorCategory
from backend.app.services.url_analysis.url_keywords import (
    ALLOWED_URL_KEYWORDS,
)


class SanitizedURLContext(BaseModel):
    """Privacy-preserving representation of URL analysis."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )

    url_index: int = Field(ge=1)

    status: Literal[
        "completed",
        "parsing_failed",
        "invalid_hostname",
    ]

    scheme: Literal["http", "https"] | None = None

    has_explicit_scheme: bool | None = None

    has_query_parameters: bool | None = None

    has_fragment: bool | None = None

    has_embedded_credentials: bool | None = None

    is_ip_address: bool | None = None

    is_internationalized: bool | None = None

    subdomain_count: int | None = Field(
        default=None,
        ge=0,
    )

    hostname_keywords: list[str] = Field(
        default_factory=list,
    )

    path_keywords: list[str] = Field(
        default_factory=list,
    )

    risk_indicators: list[URLIndicatorCategory] = Field(
        default_factory=list,
    )

    @field_validator(
        "hostname_keywords",
        "path_keywords",
    )
    @classmethod
    def validate_keywords(
        cls,
        keywords: list[str],
    ) -> list[str]:
        """Ensure only approved URL keywords are accepted."""

        if any(
            keyword not in ALLOWED_URL_KEYWORDS
            for keyword in keywords
        ):
            raise ValueError(
                "Unapproved URL keyword detected."
            )

        return sorted(set(keywords))