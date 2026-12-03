
import pytest

from backend.app.services.url_analysis.hostname_normalizer import (
    normalize_hostname,
)


@pytest.mark.parametrize(
    "hostname, expected_ascii, expected_unicode",
    [
        (
            "example.com",
            "example.com",
            "example.com",
        ),
        (
            "EXAMPLE.COM",
            "example.com",
            "example.com",
        ),
        (
            "bücher.de",
            "xn--bcher-kva.de",
            "bücher.de",
        ),
        (
            "xn--bcher-kva.de",
            "xn--bcher-kva.de",
            "bücher.de",
        ),
        (
            "café.com",
            "xn--caf-dma.com",
            "café.com",
        ),
        (
            "例子.中国",
            "xn--fsqu00a.xn--fiqs8s",
            "例子.中国",
        ),
        (
            "example.com.",
            "example.com",
            "example.com",
        ),
        (
            " EXAMPLE.COM ",
            "example.com",
            "example.com",
        ),
    ],
)
def test_normalize_hostname(
    hostname,
    expected_ascii,
    expected_unicode,
):
    result = normalize_hostname(hostname)

    assert result.is_valid is True
    assert result.original_hostname == hostname
    assert result.ascii_hostname == expected_ascii
    assert result.unicode_hostname == expected_unicode
    assert result.validation_error is None


@pytest.mark.parametrize(
    "hostname",
    [
        "",
        "   ",
        "example..com",
        "example.com..",
        "-example.com",
        "example-.com",
        "exam_ple.com",
        "example .com",
        "https://example.com",
        "xn--.com",
    ],
)
def test_invalid_hostname(hostname):
    result = normalize_hostname(hostname)

    assert result.is_valid is False
    assert result.ascii_hostname is None
    assert result.unicode_hostname is None
    assert result.validation_error is not None


@pytest.mark.parametrize(
    "hostname, expected",
    [
        ("192.0.2.1", "192.0.2.1"),
        ("127.0.0.1", "127.0.0.1"),
        ("::1", "::1"),
        (
            "2001:0db8:0000:0000:0000:0000:0000:0001",
            "2001:db8::1",
        ),
    ],
)
def test_normalize_ip_address(hostname, expected):
    result = normalize_hostname(hostname)

    assert result.is_valid is True
    assert result.is_ip_address is True
    assert result.ascii_hostname == expected
    assert result.unicode_hostname == expected
    assert result.is_internationalized is False


@pytest.mark.parametrize(
    "hostname, expected",
    [
        ("example.com", False),
        ("bücher.de", True),
        ("xn--bcher-kva.de", True),
        ("shop.bücher.de", True),
        ("例子.中国", True),
    ],
)
def test_internationalized_hostname(hostname, expected):
    result = normalize_hostname(hostname)

    assert result.is_valid is True
    assert result.is_internationalized is expected
