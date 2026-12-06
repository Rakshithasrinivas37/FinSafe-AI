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


@pytest.mark.parametrize(
    "message,expected",
    [
        (
            "Visit https://example.com",
            "Visit [URL]",
        ),
        (
            "Visit http://example.com",
            "Visit [URL]",
        ),
        (
            "Visit www.example.com",
            "Visit [URL]",
        ),
        (
            "Reset at https://example.com/?token=abcXYZ123",
            "Reset at [URL]",
        ),
        (
            "Visit https://user:password@example.com",
            "Visit [URL]",
        ),
        (
            "Visit https://example.com/#sessionToken",
            "Visit [URL]",
        ),
        (
            "Visit https://example.com.",
            "Visit [URL]",
        ),
        (
            "Reset at https://example.com/?token=abcXYZ!",
            "Reset at [URL]",
        ),
        (
            "Visit https://example.com and https://example.org",
            "Visit [URL] and [URL]",
        ),
        (
            "Transfer $500 using https://example.com/pay",
            "Transfer [AMOUNT] using [URL]",
        ),
        (
            "Visit https://[2001:db8::1]/reset?token=abc123",
            "Visit [URL]",
        ),
        (
            "Visit https://example.com/?email=john@example.com",
            "Visit [URL]",
        ),
    ],
)
def test_redact_message_with_urls(message, expected):
    assert redact_message(message) == expected


@pytest.mark.parametrize(
    "message,expected",
    [
        (
            "Your access token is abcXYZ123.",
            "Your access token is [CREDENTIAL].",
        ),
        (
            "API key: sk_test_abcXYZ",
            "API key: [CREDENTIAL]",
        ),
        (
            "Session ID: xyzABC123",
            "Session ID: [CREDENTIAL]",
        ),
        (
            "Your recovery code is ABCD-EFGH.",
            "Your recovery code is [CREDENTIAL].",
        ),
        (
            "Refresh token=abcXYZ123",
            "Refresh token=[CREDENTIAL]",
        ),
        (
            "Client secret: secret_abcXYZ",
            "Client secret: [CREDENTIAL]",
        ),
        (
            "Authentication token: abcXYZ",
            "Authentication token: [CREDENTIAL]",
        ),
        (
            "Your backup code is ABCD-EFGH.",
            "Your backup code is [CREDENTIAL].",
        ),
        (
            "Never share your access token.",
            "Never share your access token.",
        ),
        (
            "Do not disclose your API key.",
            "Do not disclose your API key.",
        ),
        (
            "Please provide your session ID.",
            "Please provide your session ID.",
        ),
    ],
)
def test_redact_message_with_authentication_tokens(
    message, expected
):
    assert redact_message(message) == expected