
import pytest

from backend.app.services.url_analysis.keyword_analyzer import (
    analyze_component_keywords,
    analyze_url_keywords,
    extract_keywords,
    tokenize_url_component,
)
from backend.app.services.url_analysis.url_analyzer import (
    analyze_url,
)


@pytest.mark.parametrize(
    "component, expected",
    [
        ("secure-login", ["secure", "login"]),
        ("SECURE-LOGIN", ["secure", "login"]),
        ("account_verify", ["account", "verify"]),
        ("login/verify", ["login", "verify"]),
        ("secure.login", ["secure", "login"]),
        ("login123", ["login123"]),
        ("", []),
    ],
)
def test_tokenize_url_component(component, expected):
    assert tokenize_url_component(component) == expected


@pytest.mark.parametrize(
    "component, expected",
    [
        (
            "secure-login",
            {
                "security": ["secure"],
                "authentication": ["login"],
            },
        ),
        (
            "secure-login-verify-account",
            {
                "security": ["secure"],
                "authentication": ["login"],
                "verification": ["verify"],
                "account_management": ["account"],
            },
        ),
        (
            "login-login-login",
            {"authentication": ["login"]},
        ),
        (
            "password-login-otp",
            {
                "authentication": [
                    "login",
                    "otp",
                    "password",
                ],
            },
        ),
        (
            "urgent-bank-payment",
            {
                "urgency": ["urgent"],
                "financial": ["bank", "payment"],
            },
        ),
        (
            "reward-bonus",
            {"incentives": ["bonus", "reward"]},
        ),
    ],
)
def test_extract_keywords(component, expected):
    assert extract_keywords(component) == expected


@pytest.mark.parametrize(
    "component",
    [
        "shopping",
        "bankruptcy",
        "pineapple",
        "securitycamera",
        "login123",
        "example",
        "",
    ],
)
def test_keyword_false_positives(component):
    assert extract_keywords(component) == {}



def test_component_keyword_counts():
    result = analyze_component_keywords(
        "secure-login-password-login"
    )

    assert result.keyword_count == 3
    assert result.category_count == 2


def test_empty_component_keyword_analysis():
    result = analyze_component_keywords("")

    assert result.matched_keywords == {}
    assert result.keyword_count == 0
    assert result.category_count == 0


def test_location_aware_keyword_analysis():
    analysis = analyze_url(
        "https://secure-login.bank-verify.com/account/reset"
    )

    result = analyze_url_keywords(analysis)

    assert result.subdomain.matched_keywords == {
        "security": ["secure"],
        "authentication": ["login"],
    }

    assert result.domain.matched_keywords == {
        "financial": ["bank"],
        "verification": ["verify"],
    }

    assert result.path.matched_keywords == {
        "account_management": ["account", "reset"],
    }

    assert result.subdomain.keyword_count == 2
    assert result.domain.category_count == 2
    assert result.path.category_count == 1


def test_legitimate_login_path():
    analysis = analyze_url(
        "https://example.com/login"
    )

    result = analyze_url_keywords(analysis)

    assert result.subdomain.keyword_count == 0
    assert result.domain.keyword_count == 0
    assert result.path.keyword_count == 1


def test_country_specific_domain_keywords():
    analysis = analyze_url(
        "https://secure.bank-verify.com.sg/login"
    )

    result = analyze_url_keywords(analysis)

    assert result.domain.matched_keywords == {
        "financial": ["bank"],
        "verification": ["verify"],
    }

    assert result.subdomain.keyword_count == 1
    assert result.path.keyword_count == 1


def test_private_suffix_domain_keywords():
    analysis = analyze_url(
        "https://secure.bank-verify.github.io/login"
    )

    result = analyze_url_keywords(analysis)

    assert result.domain.keyword_count == 2
    assert result.subdomain.keyword_count == 1
    assert result.path.keyword_count == 1


@pytest.mark.parametrize(
    "url",
    [
        "https://192.0.2.1/login",
        "https://[2001:db8::1]/login",
        "https://localhost/login",
        "https://example.invalid/login",
    ],
)
def test_non_domain_keyword_analysis(url):
    analysis = analyze_url(url)

    result = analyze_url_keywords(analysis)

    assert result.subdomain.keyword_count == 0
    assert result.domain.keyword_count == 0
    assert result.path.keyword_count == 1


@pytest.mark.parametrize(
    "url",
    [
        "not-a-url",
        "https://example..com/login",
        "https://example.com:99999/login",
    ],
)
def test_failed_url_keyword_analysis(url):
    analysis = analyze_url(url)

    result = analyze_url_keywords(analysis)

    assert result.subdomain.keyword_count == 0
    assert result.domain.keyword_count == 0
    assert result.path.keyword_count == 0


def test_query_and_fragment_are_ignored():
    analysis = analyze_url(
        "https://example.com?password=otp#verify"
    )

    result = analyze_url_keywords(analysis)

    assert result.subdomain.keyword_count == 0
    assert result.domain.keyword_count == 0
    assert result.path.keyword_count == 0


def test_userinfo_keywords_are_ignored():
    analysis = analyze_url(
        "https://login:password@example.com"
    )

    result = analyze_url_keywords(analysis)

    assert result.subdomain.keyword_count == 0
    assert result.domain.keyword_count == 0
    assert result.path.keyword_count == 0



def test_combined_hostname_keywords():
    analysis = analyze_url(
        "https://secure-login.bank-verify.com/account"
    )

    result = analyze_url_keywords(analysis)
    hostname = result.hostname

    assert hostname.keyword_count == 4
    assert hostname.category_count == 4

    assert hostname.matched_keywords == {
        "authentication": ["login"],
        "security": ["secure"],
        "financial": ["bank"],
        "verification": ["verify"],
    }


def test_hostname_keyword_deduplication():
    analysis = analyze_url(
        "https://secure-login.login-password.com"
    )

    result = analyze_url_keywords(analysis)
    hostname = result.hostname

    assert hostname.keyword_count == 3
    assert hostname.category_count == 2

    assert hostname.matched_keywords == {
        "authentication": ["login", "password"],
        "security": ["secure"],
    }


def test_hostname_keywords_exclude_path():
    analysis = analyze_url(
        "https://example.com/secure/login/verify"
    )

    result = analyze_url_keywords(analysis)

    assert result.hostname.keyword_count == 0
    assert result.hostname.category_count == 0
    assert result.path.keyword_count == 3


def test_empty_hostname_keyword_analysis():
    analysis = analyze_url("https://example.com")

    result = analyze_url_keywords(analysis)

    assert result.hostname.matched_keywords == {}
    assert result.hostname.keyword_count == 0
    assert result.hostname.category_count == 0
