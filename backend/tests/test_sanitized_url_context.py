import json

from backend.app.services.privacy.redaction_service import (
    redact_message,
)
from backend.app.services.url_analysis.url_context_service import (
    prepare_url_contexts,
)
from backend.app.services.url_analysis.url_detection_service import (
    detect_message_urls,
)


def test_sanitized_url_context_preserves_safe_information():
    message = (
        "Verify your account at "
        "http://secure-login-verify.example.com:8080/"
        "account/reset?token=abcXYZ123"
    )

    redacted_message = redact_message(message)

    contexts = prepare_url_contexts(
        detect_message_urls(message)
    )

    assert redacted_message == (
        "Verify your account at [URL_1]"
    )

    assert len(contexts) == 1

    context = contexts[0]

    assert context.url_index == 1
    assert context.status == "completed"
    assert context.scheme == "http"
    assert context.has_query_parameters is True

    assert context.hostname_keywords == [
        "login",
        "secure",
        "verify",
    ]

    assert context.path_keywords == [
        "account",
        "reset",
    ]

    payload = json.dumps({
        "message": redacted_message,
        "url_contexts": [
            item.model_dump(exclude_none=True)
            for item in contexts
        ],
    })

    assert "abcXYZ123" not in payload
    assert "example.com" not in payload
    assert "8080" not in payload
    assert "/account/reset" not in payload


def test_multiple_url_context_correspondence():
    message = (
        "Visit https://example.com for information. "
        "Verify your account at http://bit.ly/verify"
    )

    redacted_message = redact_message(message)

    contexts = prepare_url_contexts(
        detect_message_urls(message)
    )

    assert redacted_message == (
        "Visit [URL_1] for information. "
        "Verify your account at [URL_2]"
    )

    assert len(contexts) == 2

    assert contexts[0].url_index == 1
    assert contexts[0].scheme == "https"
    assert contexts[0].risk_indicators == []

    assert contexts[1].url_index == 2
    assert contexts[1].scheme == "http"

    assert "url_shortener" in contexts[1].risk_indicators
    assert "insecure_scheme" in contexts[1].risk_indicators


def test_repeated_url_context_correspondence():
    message = (
        "Visit https://example.com for information. "
        "Enter your OTP at https://example.com"
    )

    redacted_message = redact_message(message)

    contexts = prepare_url_contexts(
        detect_message_urls(message)
    )

    assert redacted_message == (
        "Visit [URL_1] for information. "
        "Enter your OTP at [URL_2]"
    )

    assert len(contexts) == 2

    assert [context.url_index for context in contexts] == [
        1,
        2,
    ]


def test_failed_url_context_correspondence():
    message = (
        "Visit https://example.com:99999 "
        "or https://example.org"
    )

    redacted_message = redact_message(message)

    contexts = prepare_url_contexts(
        detect_message_urls(message)
    )

    assert redacted_message == (
        "Visit [URL_1] or [URL_2]"
    )

    assert len(contexts) == 2

    assert contexts[0].url_index == 1
    assert contexts[0].status == "parsing_failed"
    assert contexts[0].scheme is None

    assert (
        "url_parsing_failure"
        in contexts[0].risk_indicators
    )

    assert contexts[1].url_index == 2
    assert contexts[1].status == "completed"


