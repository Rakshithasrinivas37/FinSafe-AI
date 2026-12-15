
import json

import pytest
from pydantic import ValidationError

from backend.app.schemas.financial_classification import (
    FinancialClassification,
)


def valid_assessment():
    return {
        "classification": "suspicious",
        "risk_level": "medium",
        "scam_types": ["credential_theft"],
        "indicators": [
            {
                "category": "sensitive_information_request",
                "evidence": "Share your OTP.",
                "explanation": "Requests disclosure of an OTP.",
            }
        ],
        "summary": "The message requests sensitive information.",
        "recommended_actions": [
            "Verify the request independently."
        ],
        "limitations": [
            "Sender identity has not been verified."
        ],
    }


@pytest.mark.parametrize(
    ("updates", "expected_code"),
    [
        (
            {"risk_level": "low"},
            "classification_risk_mismatch",
        ),
        (
            {
                "scam_types": [
                    "credential_theft",
                    "credential_theft",
                ]
            },
            "duplicate_scam_types",
        ),
        (
            {
                "scam_types": [
                    "unknown",
                    "credential_theft",
                ]
            },
            "unknown_scam_type_conflict",
        ),
        (
            {
                "classification": "potentially_legitimate",
                "risk_level": "low",
            },
            "legitimate_with_scam_types",
        ),
        (
            {"indicators": []},
            "elevated_risk_without_indicators",
        ),
    ],
)
def test_custom_validation_error_code(updates, expected_code):
    assessment = valid_assessment()
    assessment.update(updates)

    with pytest.raises(ValidationError) as exc:
        FinancialClassification.model_validate_json(
            json.dumps(assessment)
        )

    error_codes = {
        error["type"]
        for error in exc.value.errors(
            include_input=False,
            include_context=False,
            include_url=False,
        )
    }

    assert error_codes == {expected_code}


def test_duplicate_indicator_evidence():
    assessment = valid_assessment()

    assessment["indicators"].append(
        assessment["indicators"][0].copy()
    )

    with pytest.raises(ValidationError) as exc:
        FinancialClassification.model_validate_json(
            json.dumps(assessment)
        )

    assert exc.value.errors()[0]["type"] == (
        "duplicate_indicator_evidence"
    )


def test_valid_suspicious_assessment():
    result = FinancialClassification.model_validate_json(
        json.dumps(valid_assessment())
    )

    assert result.classification == "suspicious"
    assert result.risk_level == "medium"


def test_valid_legitimate_assessment():
    assessment = valid_assessment()

    assessment.update({
        "classification": "potentially_legitimate",
        "risk_level": "low",
        "scam_types": [],
        "indicators": [],
    })

    result = FinancialClassification.model_validate_json(
        json.dumps(assessment)
    )

    assert result.classification == "potentially_legitimate"
    assert result.risk_level == "low"


def test_valid_uncertain_assessment():
    assessment = valid_assessment()

    assessment.update({
        "classification": "uncertain",
        "risk_level": "unknown",
        "scam_types": [],
        "indicators": [],
    })

    result = FinancialClassification.model_validate_json(
        json.dumps(assessment)
    )

    assert result.classification == "uncertain"
    assert result.risk_level == "unknown"


def test_builtin_validation_error_preserved():
    assessment = valid_assessment()
    assessment["risk_level"] = "invalid"

    with pytest.raises(ValidationError) as exc:
        FinancialClassification.model_validate_json(
            json.dumps(assessment)
        )

    assert exc.value.errors()[0]["type"] == "literal_error"



def test_reference_policy_propagates_custom_error_code():
    from backend.app.services.financial_classification_policy import (
        ClassificationPolicyError,
    )
    from backend.app.services.reference_classification_policy import (
        validate_reference_classification,
    )

    screened_message = "Your verification code is [CREDENTIAL]."

    response = {
        "classification": "potentially_legitimate",
        "risk_level": "low",
        "scam_types": ["credential_theft"],
        "indicators": [],
        "summary": "Routine verification notification.",
        "recommended_actions": [
            "Do not disclose verification codes."
        ],
        "limitations": [
            "Sender identity has not been verified."
        ],
    }

    with pytest.raises(ClassificationPolicyError) as exc:
        validate_reference_classification(
            json.dumps(response),
            screened_message=screened_message,
        )

    assert exc.value.reason == "schema_validation_failed"

    assert exc.value.error_types == (
        "legitimate_with_scam_types",
    )
