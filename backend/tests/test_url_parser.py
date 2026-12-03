
import pytest

from backend.app.services.url_analysis.url_parser import (
    parse_url,
)


def test_parse_standard_url():
    result = parse_url(
        "https://example.com/login?id=123#step1"
    )

    assert result is not None
    assert result.scheme == "https"
    assert result.hostname == "example.com"
    assert result.path == "/login"
    assert result.query == "id=123"
    assert result.fragment == "step1"
    assert result.port is None
    assert result.has_userinfo is False
    assert result.has_explicit_scheme is True


def test_parse_www_url():
    result = parse_url("www.example.com")

    assert result is not None
    assert result.hostname == "www.example.com"
    assert result.original_url == "www.example.com"
    assert result.has_explicit_scheme is False


def test_parse_url_with_userinfo():
    result = parse_url(
        "https://bank.example@verify.example.com/login"
    )

    assert result is not None
    assert result.hostname == "verify.example.com"
    assert result.has_userinfo is True


def test_parse_url_with_port():
    result = parse_url("https://example.com:8443/login")

    assert result is not None
    assert result.port == 8443


def test_parse_http_url():
    result = parse_url("http://example.com")

    assert result is not None
    assert result.scheme == "http"


def test_parse_ip_address():
    result = parse_url("http://192.0.2.1/login")

    assert result is not None
    assert result.hostname == "192.0.2.1"


def test_parse_uppercase_url():
    result = parse_url("HTTPS://EXAMPLE.COM")

    assert result is not None
    assert result.scheme == "https"
    assert result.hostname == "example.com"


@pytest.mark.parametrize(
    "url",
    [
        "",
        "not-a-url",
        "https://",
        "ftp://example.com",
        "https://example.com:99999",
        "https://example.com:abc",
        "https://[invalid",
    ],
)
def test_parse_invalid_url(url):
    assert parse_url(url) is None
