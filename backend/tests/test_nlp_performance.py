
from unittest.mock import patch

import pytest

from backend.app.services.indicator_service import (
    extract_sensitive_information_requests,
)
from backend.app.services.negation_service import parse_text


@pytest.mark.parametrize(
    "message, expected_calls",
    [
        (
            "Hello. Your account is secure.",
            0,
        ),
        (
            "Send your OTP.",
            1,
        ),
        (
            "Send your OTP or share your PIN or reveal your password.",
            1,
        ),
        (
            "Send your OTP. Share your PIN.",
            2,
        ),
        (
            "Do not send your OTP or share your PIN.",
            1,
        ),
        (
            "Welcome to our bank. Send your OTP. Thank you.",
            1,
        ),
    ],
)
def test_nlp_parsing_count(message, expected_calls):

    with patch(
        "backend.app.services.indicator_service.parse_text",
        wraps=parse_text,
    ) as mock_parse:

        extract_sensitive_information_requests(message)

        assert mock_parse.call_count == expected_calls
