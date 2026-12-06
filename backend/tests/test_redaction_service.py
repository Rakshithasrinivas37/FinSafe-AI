import pytest

from backend.app.services.privacy.redaction_service import (
    redact_message,
)


@pytest.mark.parametrize(
    "message,expected",
    [
        (
            "Dear John, please verify your account.",
            "Dear [PERSON], please verify your account.",
        ),
        (
            "Contact john@example.com for assistance.",
            "Contact [EMAIL_ADDRESS] for assistance.",
        ),
        (
            "Contact john123@example.com.",
            "Contact [EMAIL_ADDRESS].",
        ),
        (
            "Call +65 9123 4567 immediately.",
            "Call [REDACTED_NUMBER] immediately.",
        ),
        (
            "Your credit card number is 4111111111111111.",
            "Your credit card number is [CREDIT_CARD].",
        ),
        (
            "Your account number is 9876543210.",
            "Your account number is [REDACTED_NUMBER].",
        ),
        (
            "Dear John, send your OTP within 5 minutes.",
            (
                "Dear [PERSON], send your OTP "
                "within [IMMEDIATE_DURATION]."
            ),
        ),
        (
            "Your OTP is 123456.",
            "Your OTP is [CREDENTIAL].",
        ),
        (
            "Never share your OTP with anyone.",
            "Never share your OTP with anyone.",
        ),
        (
            "Never share your Otp with anyone.",
            "Never share your Otp with anyone.",
        ),
        (
            "Never share your otp with anyone.",
            "Never share your otp with anyone.",
        ),
        (
            "Contact OTP@example.com.",
            "Contact [EMAIL_ADDRESS].",
        ),
        (
            "Your password is Hello@123.",
            "Your password is [CREDENTIAL].",
        ),
        (
            "Transfer SGD 500 immediately.",
            "Transfer [AMOUNT] immediately.",
        ),
        (
            (
                "Dear John, transfer $500 within 5 minutes. "
                "Contact john123@example.com."
            ),
            (
                "Dear [PERSON], transfer [AMOUNT] within "
                "[IMMEDIATE_DURATION]. Contact [EMAIL_ADDRESS]."
            ),
        ),
        (
            "",
            "",
        ),
    ],
)
def test_redact_message(message, expected):
    assert redact_message(message) == expected