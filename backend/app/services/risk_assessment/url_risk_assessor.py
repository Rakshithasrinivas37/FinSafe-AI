from backend.app.schemas.risk import RiskAssessment
from backend.app.schemas.url_indicators import DetectedURLIndicator

WEAK_WARNING_CATEGORIES = frozenset({
    "insecure_scheme",
    "non_standard_port",
    "excessive_subdomains",
})

UNCERTAINTY_CATEGORIES = frozenset({
    "url_shortener",
    "unrecognized_public_suffix",
})

CONTEXTUAL_WARNING_CATEGORIES = frozenset({
    "contextual_keyword_combination",
    "ip_based_hostname",
})

DECEPTION_CATEGORIES = frozenset({
    "embedded_userinfo",
    "suspicious_script_combination",
})

ANALYSIS_LIMITATION_CATEGORIES = frozenset({
    "invalid_hostname",
    "url_parsing_failure",
})


def assess_url_risk(
    indicators: list[DetectedURLIndicator],
) -> RiskAssessment:
    """Assess risk indicators associated with a single URL."""

    categories = {
        indicator.category
        for indicator in indicators
    }

    weak_warnings = (
        categories & WEAK_WARNING_CATEGORIES
    )

    uncertainty = (
        categories & UNCERTAINTY_CATEGORIES
    )

    contextual_warnings = (
        categories & CONTEXTUAL_WARNING_CATEGORIES
    )

    deception = (
        categories & DECEPTION_CATEGORIES
    )

    analysis_limitations = (
        categories & ANALYSIS_LIMITATION_CATEGORIES
    )

    reasons = list(dict.fromkeys(
        indicator.description
        for indicator in indicators
    ))

    # High-risk conditions.
    if (
        (deception and contextual_warnings)
        or len(deception) >= 2
    ):
        risk_level = "high"

        explanation = (
            "The URL contains a concerning combination "
            "of potential deception and other warning "
            "signs. Verify the destination independently "
            "before interacting with the link."
        )

    # Medium-risk conditions.
    elif (
        deception
        or contextual_warnings
        or len(weak_warnings) >= 2
        or (weak_warnings and uncertainty)
    ):
        risk_level = "medium"

        explanation = (
            "The URL contains potentially concerning "
            "properties. Verify its destination "
            "independently before interacting with it."
        )

    # Low-risk conditions.
    else:
        risk_level = "low"

        explanation = (
            "The detected URL indicators do not satisfy "
            "the medium or high risk conditions. "
            "This does not guarantee that the URL is safe."
        )

    if uncertainty:
        explanation += (
            " The URL destination or domain information "
            "could not be fully established."
        )

    if analysis_limitations:
        explanation += (
            " URL analysis was limited by parsing "
            "or hostname validation issues."
        )

    if not indicators:
        reasons.append(
            "No known URL risk indicators were detected."
        )

    return RiskAssessment(
        risk_level=risk_level,
        reasons=reasons,
        explanation=explanation,
    )
