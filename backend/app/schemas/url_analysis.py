
from typing import Literal

from pydantic import BaseModel

from backend.app.schemas.domain import DomainInfo
from backend.app.schemas.unicode_analysis import UnicodeAnalysis
from backend.app.schemas.url import ParsedURL


class URLAnalysis(BaseModel):
    original_url: str

    status: Literal[
        "completed",
        "parsing_failed",
        "invalid_hostname",
    ]

    parsed_url: ParsedURL | None = None
    domain_info: DomainInfo | None = None
    unicode_analysis: UnicodeAnalysis | None = None

    error: str | None = None
