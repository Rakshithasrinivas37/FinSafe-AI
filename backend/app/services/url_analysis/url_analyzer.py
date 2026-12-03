
from backend.app.schemas.url_analysis import URLAnalysis
from backend.app.services.url_analysis.domain_extractor import (
    extract_domain_info,
)
from backend.app.services.url_analysis.unicode_analyzer import (
    analyze_unicode_hostname,
)
from backend.app.services.url_analysis.url_extractor import (
    extract_urls,
)
from backend.app.services.url_analysis.url_parser import (
    parse_url,
)


def analyze_url(url: str) -> URLAnalysis:
    """Perform structural URL analysis without network requests."""

    # Step 1: Parse the URL.
    parsed_url = parse_url(url)

    if parsed_url is None:
        return URLAnalysis(
            original_url=url,
            status="parsing_failed",
            error="Unable to parse URL",
        )

    # Step 2: Extract normalized domain information.
    domain_info = extract_domain_info(
        parsed_url.hostname
    )

    if domain_info.host_type == "invalid_hostname":
        return URLAnalysis(
            original_url=url,
            status="invalid_hostname",
            parsed_url=parsed_url,
            domain_info=domain_info,
            error=domain_info.validation_error,
        )

    # Step 3: Analyze internationalized hostnames.
    unicode_analysis = None

    if (
        domain_info.is_internationalized
        and domain_info.unicode_hostname is not None
    ):
        unicode_analysis = analyze_unicode_hostname(
            domain_info.unicode_hostname
        )

    # Step 4: Return the combined analysis.
    return URLAnalysis(
        original_url=url,
        status="completed",
        parsed_url=parsed_url,
        domain_info=domain_info,
        unicode_analysis=unicode_analysis,
    )


def analyze_message_urls(
    message: str,
) -> list[URLAnalysis]:
    """Extract and analyze URLs contained in a message."""

    urls = extract_urls(message)

    return [
        analyze_url(url)
        for url in urls
    ]
