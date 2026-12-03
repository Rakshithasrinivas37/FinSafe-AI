
from pydantic import BaseModel, Field

from backend.app.schemas.url_analysis import URLAnalysis
from backend.app.schemas.url_indicators import (
    DetectedURLIndicator,
)


class URLDetectionResult(BaseModel):
    analysis: URLAnalysis

    indicators: list[DetectedURLIndicator] = Field(
        default_factory=list
    )

    @property
    def has_indicators(self) -> bool:
        """Return whether any URL indicators were detected."""

        return bool(self.indicators)
