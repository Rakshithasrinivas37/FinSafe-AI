import pytest

from backend.app.schemas.redaction import DetectedSpan
from backend.app.services.privacy import redaction_service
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
    "message, expected",
    [
        (
            "Visit https://example.com",
            "Visit [URL_1]",
        ),
        (
            "Visit http://example.com",
            "Visit [URL_1]",
        ),
        (
            "Visit www.example.com",
            "Visit [URL_1]",
        ),
        (
            "Reset at https://example.com/?token=abcXYZ123",
            "Reset at [URL_1]",
        ),
        (
            "Visit https://user:password@example.com",
            "Visit [URL_1]",
        ),
        (
            "Visit https://example.com/#sessionToken",
            "Visit [URL_1]",
        ),
        (
            "Visit https://example.com.",
            "Visit [URL_1]",
        ),
        (
            "Reset at https://example.com/?token=abcXYZ!",
            "Reset at [URL_1]",
        ),
        (
            "Visit https://example.com and https://example.org",
            "Visit [URL_1] and [URL_2]",
        ),
        (
            "Transfer $500 using https://example.com/pay",
            "Transfer [AMOUNT] using [URL_1]",
        ),
        (
            "Visit https://[2001:db8::1]/reset?token=abc123",
            "Visit [URL_1]",
        ),
        (
            "Visit https://example.com/?email=john@example.com",
            "Visit [URL_1]",
        ),
        # Repeated URLs
        (
            "Visit https://example.com and https://example.com",
            "Visit [URL_1] and [URL_2]",
        ),
        # URL parsing failure
        (
            "Visit https://example.com:99999",
            "Visit [URL_1]",
        ),
        # Multiple URL occurrences
        (
            (
                "Visit https://example.com or http://example.org "
                "or www.example.net"
            ),
            "Visit [URL_1] or [URL_2] or [URL_3]",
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


@pytest.mark.parametrize(
    "message, expected",
    [
        (
            "Visit [URL_1]",
            "Visit [REDACTED_REFERENCE]",
        ),
        (
            "Visit [URL_1] or https://example.com",
            "Visit [REDACTED_REFERENCE] or [URL_1]",
        ),
        (
            "Visit https://example.com or [URL_2]",
            "Visit [URL_1] or [REDACTED_REFERENCE]",
        ),
        (
            "Visit [URL] or [url_25]",
            (
                "Visit [REDACTED_REFERENCE] "
                "or [REDACTED_REFERENCE]"
            ),
        ),
    ],
)
def test_redact_url_placeholder_collisions(
    message,
    expected,
):
    assert redact_message(message) == expected


def test_redact_url_with_overlapping_sensitive_information():
    message = (
        "Visit https://example.com/"
        "?email=john@example.org&otp=123456"
    )

    assert redact_message(message) == "Visit [URL_1]"


def test_redact_multiple_overlapping_urls(monkeypatch):
    message = (
        "Visit https://example.com "
        "and https://example.org"
    )

    start = message.index("example.com")
    end = message.index("example.org") + len("example")

    def mock_detect_presidio_spans(message):
        return [
            DetectedSpan(
                start=start,
                end=end,
                category="PERSON",
            )
        ]

    monkeypatch.setattr(
        redaction_service,
        "detect_presidio_spans",
        mock_detect_presidio_spans,
    )

    assert redact_message(message) == (
        "Visit [URL_1] [URL_2]"
    )


