from backend.app.schemas.sanitized_url_context import (
    SanitizedURLContext,
)
from backend.app.schemas.url_detection import URLDetectionResult
from backend.app.services.url_analysis.keyword_analyzer import (
    analyze_url_keywords,
)


def prepare_url_context(
    result: URLDetectionResult,
    url_index: int,
) -> SanitizedURLContext:
    """Prepare sanitized context from a URL detection result."""

    analysis = result.analysis
    parsed_url = analysis.parsed_url
    domain_info = analysis.domain_info

    context = SanitizedURLContext(
        url_index=url_index,
        status=analysis.status,
        risk_indicators=sorted({
            indicator.category
            for indicator in result.indicators
        }),
    )

    if parsed_url is None:
        return context

    context.scheme = parsed_url.scheme
    context.has_explicit_scheme = parsed_url.has_explicit_scheme
    context.has_query_parameters = bool(parsed_url.query)
    context.has_fragment = bool(parsed_url.fragment)
    context.has_embedded_credentials = parsed_url.has_userinfo

    if domain_info is None:
        return context

    if analysis.status != "completed":
        return context

    context.is_ip_address = (
        domain_info.host_type == "ip_address"
    )

    context.is_internationalized = (
        domain_info.is_internationalized
    )

    if domain_info.host_type == "domain":
        context.subdomain_count = (
            len(domain_info.subdomain.split("."))
            if domain_info.subdomain
            else 0
        )

    keyword_analysis = analyze_url_keywords(analysis)

    context.hostname_keywords = [
        keyword
        for component in (
            keyword_analysis.subdomain,
            keyword_analysis.domain,
        )
        for keywords in component.matched_keywords.values()
        for keyword in keywords
    ]

    context.path_keywords = [
        keyword
        for keywords in (
            keyword_analysis.path.matched_keywords.values()
        )
        for keyword in keywords
    ]
    return context




def prepare_url_contexts(
    results: list[URLDetectionResult],
) -> list[SanitizedURLContext]:
    """Prepare sanitized contexts for all detected URLs."""

    return [
        prepare_url_context(
            result=result,
            url_index=index,
        )
        for index, result in enumerate(
            results,
            start=1,
        )
    ]