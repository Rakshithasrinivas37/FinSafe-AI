import pytest

from backend.app.services.indicator_service import (
    extract_financial_transaction_requests,
    extract_secrecy_indicators,
    extract_sensitive_information_requests,
    extract_threat_indicators,
    extract_urgency_indicators,
)
from backend.app.services.risk_assessment.combined_risk_assessor import (
    assess_combined_risk,
)
from backend.app.services.risk_assessment.risk_assessor import (
    assess_risk,
)
from backend.app.services.url_analysis.url_detection_service import (
    detect_message_urls,
)


def extract_text_indicators(message):
    return (
        extract_urgency_indicators(message)
        + extract_threat_indicators(message)
        + extract_sensitive_information_requests(message)
        + extract_financial_transaction_requests(message)
        + extract_secrecy_indicators(message)
    )


def analyze_combined(message):
    indicators = extract_text_indicators(message)
    url_results = detect_message_urls(message)

    return assess_combined_risk(
        indicators,
        url_results,
    )


@pytest.mark.parametrize(
    "message, expected_risk",
    [
        (
            "Please contact your bank.",
            "low",
        ),
        (
            "Visit https://example.com",
            "low",
        ),
        (
            "Visit http://example.com",
            "low",
        ),
        (
            "Visit https://bit.ly/sample",
            "low",
        ),
        (
            "Visit http://bit.ly/sample",
            "medium",
        ),
        (
            "Visit https://secure-login-verify.example.com",
            "medium",
        ),
        (
            "Visit https://192.0.2.1",
            "medium",
        ),
        (
            "Visit https://example.com@192.0.2.1",
            "high",
        ),
        (
            "Send your OTP immediately.",
            "high",
        ),
        (
            "Send your OTP. Visit https://example.com",
            "high",
        ),
        (
            "Transfer $500 using http://bit.ly/sample",
            "high",
        ),
        (
            "Transfer $500 using https://bit.ly/sample",
            "medium",
        ),
        (
            "Act now. Visit https://bit.ly/sample",
            "medium",
        ),
        (
            (
                "Your account will be blocked. "
                "Visit http://bit.ly/sample"
            ),
            "high",
        ),
        (
            "Visit https://example.com:99999",
            "low",
        ),
        (
            (
                "Visit http://example.com or "
                "https://example.org:8080"
            ),
            "low",
        ),
        (
            (
                "Visit http://example.com and "
                "http://example.com"
            ),
            "low",
        ),
    ],
)
def test_combined_risk_levels(message, expected_risk):
    result = analyze_combined(message)

    assert result.risk_level == expected_risk


@pytest.mark.parametrize(
    "message",
    [
        "Please contact your bank.",
        "Send your OTP immediately.",
        "Transfer $500.",
        "Your account will be blocked.",
        "Act now.",
    ],
)
def test_text_only_risk_remains_unchanged(message):
    indicators = extract_text_indicators(message)

    original = assess_risk(indicators)

    combined = assess_combined_risk(
        indicators,
        [],
    )

    assert combined == original


def test_duplicate_urls_do_not_increase_risk():
    single = analyze_combined(
        "Visit http://bit.ly/sample"
    )

    repeated = analyze_combined(
        "Visit http://bit.ly/sample and "
        "http://bit.ly/sample"
    )

    assert single.risk_level == repeated.risk_level
    assert single.reasons == repeated.reasons


def test_no_misleading_text_only_reason():
    result = analyze_combined(
        "Visit http://bit.ly/sample"
    )

    assert (
        "No known risk indicators were detected."
        not in result.reasons
    )


def test_analysis_limitations_are_preserved():
    result = analyze_combined(
        "Visit https://example.com:99999"
    )

    assert "was limited" in result.explanation


def test_destination_uncertainty_is_preserved():
    result = analyze_combined(
        "Visit https://bit.ly/sample"
    )

    assert (
        "could not be fully established"
        in result.explanation
    )


def test_risk_escalation_reason():
    result = analyze_combined(
        "Transfer $500 using http://bit.ly/sample"
    )

    assert result.risk_level == "high"

    assert any(
        "concerning URL properties" in reason
        for reason in result.reasons
    )


def test_high_risk_is_not_downgraded():
    result = analyze_combined(
        "Send your OTP immediately. "
        "Visit https://example.com"
    )

    assert result.risk_level == "high"
