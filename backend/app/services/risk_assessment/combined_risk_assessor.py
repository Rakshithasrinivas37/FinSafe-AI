from backend.app.schemas.indicators import DetectedIndicator
from backend.app.schemas.risk import RiskAssessment
from backend.app.schemas.url_detection import URLDetectionResult
from backend.app.services.risk_assessment.risk_assessor import (
    assess_risk,
)
from backend.app.services.risk_assessment.url_risk_assessor import (
    assess_url_risk,
)

RISK_ORDER = {
    "low": 0,
    "medium": 1,
    "high": 2,
}


def assess_combined_risk(
    indicators: list[DetectedIndicator],
    url_results: list[URLDetectionResult],
) -> RiskAssessment:
    """Combine text and individual URL risk assessments."""

    # Step 1: Assess text risk.
    text_risk = assess_risk(indicators)

    if not url_results:
        return text_risk

    # Step 2: Assess each URL independently.
    url_risks = [
        assess_url_risk(result.indicators)
        for result in url_results
    ]

    # Step 3: Determine the highest URL risk.
    highest_url_risk = max(
        url_risks,
        key=lambda risk: RISK_ORDER[risk.risk_level],
    )

    # Step 4: Determine baseline combined risk.
    risk_level = max(
        text_risk.risk_level,
        highest_url_risk.risk_level,
        key=lambda level: RISK_ORDER[level],
    )

    # Step 5: Extract text categories.
    text_categories = {
        indicator.category
        for indicator in indicators
    }

    # Extract URL categories for cross-indicator rules.
    url_categories = {
        indicator.category
        for result in url_results
        for indicator in result.indicators
    }

    # Step 6: Consolidate reasons.
    reasons = list(text_risk.reasons) if indicators else []

    for result, url_risk in zip(url_results, url_risks):
        if result.indicators:
            reasons.extend(url_risk.reasons)

    # Step 7: Evaluate cross-indicator combinations.
    if (
        highest_url_risk.risk_level in {"medium", "high"}
        and text_categories.intersection({
            "transaction_request",
            "threats",
            "secrecy_request",
        })
    ):
        risk_level = "high"

        reasons.append(
            "The message combines financial requests, "
            "threats or secrecy instructions with "
            "concerning URL properties."
        )

    elif (
        "url_shortener" in url_categories
        and text_categories.intersection({
            "urgency",
            "transaction_request",
        })
    ):
        risk_level = max(
            risk_level,
            "medium",
            key=lambda level: RISK_ORDER[level],
        )

        reasons.append(
            "The message combines urgency or a financial "
            "request with a shortened URL whose final "
            "destination has not been verified."
        )

    # Step 8: Remove duplicate reasons.
    reasons = list(dict.fromkeys(reasons))

    if not reasons:
        reasons.append(
            "No known text or URL risk indicators "
            "were detected."
        )

    # Step 9: Generate deterministic explanation.
    if risk_level == "high":
        explanation = (
            "Concerning warning signs were detected in "
            "the message or its URLs. Verify the request "
            "through an official channel before sharing "
            "information, following links or making payments."
        )

    elif risk_level == "medium":
        explanation = (
            "Potentially concerning message or URL "
            "properties were detected. Verify the request "
            "and destination independently before acting."
        )

    else:
        explanation = text_risk.explanation

        explanation += (
            " No URL indicators satisfied the medium "
            "or high risk conditions. This does not "
            "guarantee that the URLs are safe."
        )

    # Step 10: Preserve uncertainty and analysis limitations.
    if url_categories.intersection({
        "url_shortener",
        "unrecognized_public_suffix",
    }):
        explanation += (
            " Some URL destination or domain information "
            "could not be fully established."
        )

    if url_categories.intersection({
        "invalid_hostname",
        "url_parsing_failure",
    }):
        explanation += (
            " Analysis of one or more URLs was limited "
            "by parsing or hostname validation issues."
        )

    return RiskAssessment(
        risk_level=risk_level,
        reasons=reasons,
        explanation=explanation,
    )
