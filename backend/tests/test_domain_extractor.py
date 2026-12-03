
import pytest

from backend.app.services.url_analysis.domain_extractor import (
    extract_domain_info,
)


@pytest.mark.parametrize(
    "hostname, expected_domain, expected_suffix",
    [
        ("login.example.com", "example.com", "com"),
        ("secure.example.com.sg", "example.com.sg", "com.sg"),
        ("payment.example.co.in", "example.co.in", "co.in"),
        (
            "bank.example.com.verify.example.org",
            "example.org",
            "org",
        ),
        ("alice.github.io", "alice.github.io", "github.io"),
        ("bob.github.io", "bob.github.io", "github.io"),
    ],
)
def test_extract_registered_domain(
    hostname,
    expected_domain,
    expected_suffix,
):
    result = extract_domain_info(hostname)

    assert result.host_type == "domain"
    assert result.registered_domain == expected_domain
    assert result.public_suffix == expected_suffix


@pytest.mark.parametrize(
    "hostname, expected_version",
    [
        ("192.0.2.1", 4),
        ("127.0.0.1", 4),
        ("2001:db8::1", 6),
        ("::1", 6),
    ],
)
def test_extract_ip_address(hostname, expected_version):
    result = extract_domain_info(hostname)

    assert result.host_type == "ip_address"
    assert result.ip_version == expected_version
    assert result.registered_domain is None


@pytest.mark.parametrize(
    "hostname",
    [
        "localhost",
        "api.localhost",
    ],
)
def test_extract_localhost(hostname):
    result = extract_domain_info(hostname)

    assert result.host_type == "localhost"
    assert result.registered_domain is None



@pytest.mark.parametrize(
    "hostname",
    [
        "example.invalid",
        "example",
        "com",
    ],
)
def test_unresolved_domain(hostname):
    result = extract_domain_info(hostname)

    assert result.host_type == "unresolved_domain"
    assert result.registered_domain is None
    assert result.validation_error is None



@pytest.mark.parametrize(
    "hostname",
    [
        "",
        "example..com",
        "example.com..",
        "-example.com",
        "example-.com",
        "exam_ple.com",
        "xn--.com",
    ],
)
def test_invalid_hostname(hostname):
    result = extract_domain_info(hostname)

    assert result.host_type == "invalid_hostname"
    assert result.registered_domain is None
    assert result.validation_error is not None


@pytest.mark.parametrize(
    "hostname",
    [
        "bücher.de",
        "BÜCHER.DE",
        "xn--bcher-kva.de",
    ],
)
def test_internationalized_domain(hostname):
    result = extract_domain_info(hostname)

    assert result.host_type == "domain"
    assert result.hostname == "xn--bcher-kva.de"
    assert result.registered_domain == "xn--bcher-kva.de"
    assert result.unicode_hostname == "bücher.de"
    assert result.is_internationalized is True
    assert result.original_hostname == hostname


def test_equivalent_domain_representations():
    unicode_result = extract_domain_info("bücher.de")
    ascii_result = extract_domain_info("xn--bcher-kva.de")

    assert (
        unicode_result.registered_domain
        == ascii_result.registered_domain
    )


def test_normalized_internationalized_subdomain():
    result = extract_domain_info("shop.bücher.de")

    assert result.subdomain == "shop"
    assert result.registered_domain == "xn--bcher-kva.de"
    assert result.unicode_hostname == "shop.bücher.de"


def test_private_suffix():
    result = extract_domain_info("alice.github.io")

    assert result.is_private_suffix is True


def test_standard_suffix():
    result = extract_domain_info("example.com")

    assert result.is_private_suffix is False


def test_hostname_normalization():
    result = extract_domain_info(" LOGIN.EXAMPLE.COM. ")

    assert result.hostname == "login.example.com"
    assert result.registered_domain == "example.com"
    assert result.subdomain == "login"
