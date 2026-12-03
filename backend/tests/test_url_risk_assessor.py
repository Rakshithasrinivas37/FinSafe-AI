import pytest

from backend.app.schemas.url_indicators import (
    DetectedURLIndicator,
)
from backend.app.services.risk_assessment.url_risk_assessor import (
    assess_url_risk,
)


def build_indicators(categories):
    return [
        DetectedURLIndicator(
            category=category,
            evidence="Synthetic evidence",
            description=f"Detected {category}",
        )
        for category in categories
    ]


@pytest.mark.parametrize(
    "categories, expected_risk",
    [
        ([], "low"),
        (["insecure_scheme"], "low"),
        (["non_standard_port"], "low"),
        (["excessive_subdomains"], "low"),
        (["url_shortener"], "low"),
        (["unrecognized_public_suffix"], "low"),
        (["invalid_hostname"], "low"),
        (["url_parsing_failure"], "low"),
        (["embedded_userinfo"], "medium"),
        (["suspicious_script_combination"], "medium"),
        (["contextual_keyword_combination"], "medium"),
        (["ip_based_hostname"], "medium"),
        (
            ["insecure_scheme", "non_standard_port"],
            "medium",
        ),
        (
            ["insecure_scheme", "url_shortener"],
            "medium",
        ),
        (
            ["excessive_subdomains", "non_standard_port"],
            "medium",
        ),
        (
            ["embedded_userinfo", "ip_based_hostname"],
            "high",
        ),
        (
            [
                "suspicious_script_combination",
                "contextual_keyword_combination",
            ],
            "high",
        ),
        (
            [
                "embedded_userinfo",
                "suspicious_script_combination",
            ],
            "high",
        ),
        (
            ["insecure_scheme", "insecure_scheme"],
            "low",
        ),
        (
            ["url_shortener", "url_parsing_failure"],
            "low",
        ),
        (
            ["invalid_hostname", "insecure_scheme"],
            "low",
        ),
    ],
)
def test_url_risk_levels(categories, expected_risk):
    indicators = build_indicators(categories)

    result = assess_url_risk(indicators)

    assert result.risk_level == expected_risk


def test_duplicate_reasons_are_removed():
    indicators = build_indicators([
        "insecure_scheme",
        "insecure_scheme",
    ])

    result = assess_url_risk(indicators)

    assert len(result.reasons) == 1


def test_no_indicators_does_not_guarantee_safety():
    result = assess_url_risk([])

    assert "does not guarantee" in result.explanation


def test_analysis_limitation_explanation():
    indicators = build_indicators([
        "url_parsing_failure",
    ])

    result = assess_url_risk(indicators)

    assert "analysis was limited" in result.explanation


def test_destination_uncertainty_explanation():
    indicators = build_indicators([
        "url_shortener",
    ])

    result = assess_url_risk(indicators)

    assert (
        "could not be fully established"
        in result.explanation
    )
