
import pytest

from backend.app.services.url_analysis.url_extractor import (
    extract_urls,
)


@pytest.mark.parametrize(
    "message, expected",
    [
        (
            "Visit https://example.com/login",
            ["https://example.com/login"],
        ),
        (
            "Visit http://example.com",
            ["http://example.com"],
        ),
        (
            "Visit www.example.com",
            ["www.example.com"],
        ),
        (
            "Visit https://example.com.",
            ["https://example.com"],
        ),
        (
            "Visit (https://example.com).",
            ["https://example.com"],
        ),
        (
            "Visit https://example.com or http://example.org",
            [
                "https://example.com",
                "http://example.org",
            ],
        ),
        (
            "Never share your OTP.",
            [],
        ),
        (
            "Visit HTTPS://EXAMPLE.COM",
            ["HTTPS://EXAMPLE.COM"],
        ),
        (
            "Visit https://example.com/verify?id=123&ref=abc",
            ["https://example.com/verify?id=123&ref=abc"],
        ),
        (
            "",
            [],
        ),
    ],
)
def test_extract_urls(message, expected):
    assert extract_urls(message) == expected



@pytest.mark.parametrize(
    "message, expected",
    [
        (
            "Visit https://[2001:db8::1]",
            ["https://[2001:db8::1]"],
        ),
        (
            "Visit https://[2001:db8::1].",
            ["https://[2001:db8::1]"],
        ),
        (
            "Visit (https://[2001:db8::1]).",
            ["https://[2001:db8::1]"],
        ),
        (
            "Visit https://[2001:db8::1]:8080/login.",
            ["https://[2001:db8::1]:8080/login"],
        ),
        (
            "Visit https://example.com/wiki/Test_(example)",
            ["https://example.com/wiki/Test_(example)"],
        ),
        (
            "Visit (https://example.com/wiki/Test_(example)).",
            ["https://example.com/wiki/Test_(example)"],
        ),
    ],
)
def test_preserve_balanced_url_delimiters(
    message,
    expected,
):
    assert extract_urls(message) == expected
