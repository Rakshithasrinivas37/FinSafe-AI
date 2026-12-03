
import re

from backend.app.schemas.keyword_analysis import (
    ComponentKeywordAnalysis,
    URLKeywordAnalysis,
)
from backend.app.schemas.url_analysis import URLAnalysis
from backend.app.services.url_analysis.url_keywords import (
    URL_KEYWORD_CATEGORIES,
)

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def tokenize_url_component(component: str) -> list[str]:
    """Extract lowercase ASCII alphanumeric tokens."""

    return TOKEN_PATTERN.findall(component.lower())


def extract_keywords(
    component: str,
) -> dict[str, list[str]]:
    """Identify exact keyword matches by category."""

    tokens = set(tokenize_url_component(component))

    matched_keywords: dict[str, list[str]] = {}

    for category, keywords in URL_KEYWORD_CATEGORIES.items():
        matches = tokens.intersection(keywords)

        if matches:
            matched_keywords[category] = sorted(matches)

    return matched_keywords



def analyze_component_keywords(
    component: str,
) -> ComponentKeywordAnalysis:
    """Analyze keywords within a single URL component."""

    return ComponentKeywordAnalysis(
        matched_keywords=extract_keywords(component)
    )


def analyze_url_keywords(
    analysis: URLAnalysis,
) -> URLKeywordAnalysis:
    """Analyze keywords according to their URL location."""

    result = URLKeywordAnalysis()

    if analysis.status != "completed":
        return result

    domain_info = analysis.domain_info
    parsed_url = analysis.parsed_url

    if (
        domain_info is not None
        and domain_info.host_type == "domain"
    ):
        result.subdomain = analyze_component_keywords(
            domain_info.subdomain
        )

        result.domain = analyze_component_keywords(
            domain_info.domain
        )

    if parsed_url is not None:
        result.path = analyze_component_keywords(
            parsed_url.path
        )

    return result
