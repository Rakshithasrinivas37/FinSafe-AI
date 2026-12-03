
import pytest

from backend.app.services.url_analysis.url_analyzer import (
    analyze_message_urls,
    analyze_url,
)


def test_analyze_standard_url():
    result = analyze_url(
        "https://login.example.com/verify"
    )

    assert result.status == "completed"
    assert result.parsed_url is not None
    assert result.domain_info is not None

    assert result.parsed_url.scheme == "https"
    assert result.domain_info.hostname == "login.example.com"
    assert result.domain_info.registered_domain == "example.com"

    assert result.unicode_analysis is None
    assert result.error is None


@pytest.mark.parametrize(
    "url",
    [
        "https://bücher.de",
        "https://xn--bcher-kva.de",
    ],
)
def test_analyze_internationalized_url(url):
    result = analyze_url(url)

    assert result.status == "completed"
    assert result.domain_info is not None
    assert result.unicode_analysis is not None

    assert result.domain_info.is_internationalized is True
    assert (
        result.domain_info.registered_domain
        == "xn--bcher-kva.de"
    )
    assert (
        result.unicode_analysis.has_suspicious_script_combination
        is False
    )


def test_analyze_mixed_script_url():
    result = analyze_url(
        "https://\u0430pple.com"
    )

    assert result.status == "completed"
    assert result.unicode_analysis is not None
    assert (
        result.unicode_analysis.has_suspicious_script_combination
        is True
    )


@pytest.mark.parametrize(
    "url",
    [
        "https://",
        "not-a-url",
        "https://example.com:99999",
    ],
)
def test_url_parsing_failure(url):
    result = analyze_url(url)

    assert result.status == "parsing_failed"
    assert result.original_url == url
    assert result.parsed_url is None
    assert result.error is not None


@pytest.mark.parametrize(
    "url",
    [
        "https://example..com",
        "https://-example.com",
        "https://exam_ple.com",
    ],
)
def test_invalid_hostname(url):
    result = analyze_url(url)

    assert result.status == "invalid_hostname"
    assert result.parsed_url is not None
    assert result.domain_info is not None
    assert result.unicode_analysis is None
    assert result.error is not None


def test_analyze_ip_address_url():
    result = analyze_url("http://192.0.2.1/login")

    assert result.status == "completed"
    assert result.domain_info is not None
    assert result.domain_info.host_type == "ip_address"
    assert result.unicode_analysis is None


def test_analyze_multiple_urls():
    results = analyze_message_urls(
        "Visit https://example.com "
        "or https://bücher.de"
    )

    assert len(results) == 2
    assert all(
        result.status == "completed"
        for result in results
    )


def test_failed_url_does_not_interrupt_analysis():
    results = analyze_message_urls(
        "Visit https://example.com:99999 "
        "or https://example.org"
    )

    assert len(results) == 2
    assert results[0].status == "parsing_failed"
    assert results[1].status == "completed"


def test_message_without_urls():
    results = analyze_message_urls(
        "Never share your OTP."
    )

    assert results == []
