from backend.app.schemas.url_analysis import URLAnalysis
from backend.app.schemas.url_indicators import (
    DetectedURLIndicator,
)
from backend.app.services.url_analysis.keyword_analyzer import (
    analyze_url_keywords,
)
from backend.app.services.url_analysis.known_shorteners import (
    KNOWN_URL_SHORTENERS,
)

DEFAULT_PORTS = {
    "http": 80,
    "https": 443,
}

SUBDOMAIN_DEPTH_THRESHOLD = 4
HOSTNAME_KEYWORD_THRESHOLD = 3
HOSTNAME_CATEGORY_THRESHOLD = 3

def detect_url_indicators(
    analysis: URLAnalysis,
) -> list[DetectedURLIndicator]:
    """Detect structural URL warning signs."""

    indicators: list[DetectedURLIndicator] = []

    # 1. URL parsing failure.
    if analysis.status == "parsing_failed":
        return [
            DetectedURLIndicator(
                category="url_parsing_failure",
                evidence="URL parsing failed",
                description=(
                    "The URL could not be parsed "
                    "into supported components."
                ),
            )
        ]

    parsed = analysis.parsed_url
    domain = analysis.domain_info
    unicode_info = analysis.unicode_analysis

    # 2. Invalid hostname.
    if analysis.status == "invalid_hostname":
        indicators.append(
            DetectedURLIndicator(
                category="invalid_hostname",
                evidence="Hostname validation failed",
                description=(
                    "The hostname does not satisfy "
                    "the supported validation rules."
                ),
            )
        )

    if parsed is None:
        return indicators

    # 3. Insecure HTTP scheme.
    if (
        parsed.has_explicit_scheme
        and parsed.scheme == "http"
    ):
        indicators.append(
            DetectedURLIndicator(
                category="insecure_scheme",
                evidence="http",
                description=(
                    "HTTP does not provide HTTPS "
                    "transport encryption."
                ),
            )
        )

    # 4. Embedded user information.
    if parsed.has_userinfo:
        indicators.append(
            DetectedURLIndicator(
                category="embedded_userinfo",
                evidence="User information in URL authority",
                description=(
                    "Embedded user information may "
                    "obscure the actual destination hostname."
                ),
            )
        )

    # 5. Non-standard port.
    if (
        parsed.port is not None
        and parsed.port != DEFAULT_PORTS.get(parsed.scheme)
    ):
        indicators.append(
            DetectedURLIndicator(
                category="non_standard_port",
                evidence=str(parsed.port),
                description=(
                    "The URL specifies a port other than "
                    "the default port for its scheme."
                ),
            )
        )

    if domain is not None:

        # 6. IP-based hostname.
        if domain.host_type == "ip_address":
            indicators.append(
                DetectedURLIndicator(
                    category="ip_based_hostname",
                    evidence=domain.hostname,
                    description=(
                        "The URL uses an IP address "
                        "instead of a domain name."
                    ),
                )
            )

        # 7. Unrecognized public suffix.
        if (
            domain.host_type == "unresolved_domain"
            and not domain.public_suffix
        ):
            indicators.append(
                DetectedURLIndicator(
                    category="unrecognized_public_suffix",
                    evidence=domain.hostname,
                    description=(
                        "The hostname has no recognized "
                        "suffix in the available "
                        "Public Suffix List."
                    ),
                )
            )

    # 8. Suspicious script combinations.
    if unicode_info is not None:
        for label in unicode_info.labels:
            if label.has_suspicious_script_combination:
                indicators.append(
                    DetectedURLIndicator(
                        category="suspicious_script_combination",
                        evidence=label.label,
                        description=(
                            "The domain label combines "
                            "scripts containing potentially "
                            "visually similar characters."
                        ),
                    )
                )
  
    # URL shortener detection.
    if domain.registered_domain in KNOWN_URL_SHORTENERS:
        indicators.append(
            DetectedURLIndicator(
                category="url_shortener",
                evidence=domain.registered_domain,
                description=(
                    "The URL uses a known shortening "
                    "service that may conceal its "
                    "final destination."
                ),
            )
        )


    # Excessive subdomain detection.
    if domain.host_type == "domain" and domain.subdomain:
        subdomain_labels = domain.subdomain.split(".")
        subdomain_depth = len(subdomain_labels)

        if subdomain_depth >= SUBDOMAIN_DEPTH_THRESHOLD:
            indicators.append(
                DetectedURLIndicator(
                    category="excessive_subdomains",
                    evidence=(
                        f"{subdomain_depth} subdomain labels"
                    ),
                    description=(
                        "The hostname contains multiple "
                        "nested subdomains that may make "
                        "the registrable domain harder "
                        "to identify."
                    ),
                )
            )


    # Contextual hostname keyword detection.
    keyword_analysis = analyze_url_keywords(analysis)
    hostname_keywords = keyword_analysis.hostname

    if (
        hostname_keywords.keyword_count
        >= HOSTNAME_KEYWORD_THRESHOLD
        and hostname_keywords.category_count
        >= HOSTNAME_CATEGORY_THRESHOLD
    ):
        matched_keywords = sorted({
            keyword
            for keywords in (
                hostname_keywords.matched_keywords.values()
            )
            for keyword in keywords
        })

        indicators.append(
            DetectedURLIndicator(
                category="contextual_keyword_combination",
                evidence=", ".join(matched_keywords),
                description=(
                    "The hostname combines multiple "
                    "keywords from different contextual "
                    "categories, which may be used to "
                    "create a misleading impression "
                    "of legitimacy."
                ),
            )
        )

    return indicators
