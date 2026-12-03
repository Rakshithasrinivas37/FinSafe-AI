
import pytest

from backend.app.services.url_analysis.url_analyzer import (
    analyze_message_urls,
    analyze_url,
)
from backend.app.services.url_analysis.url_indicator_service import (
    detect_url_indicators,
)


@pytest.mark.parametrize(
    "url, expected_categories",
    [
        (
            "https://example.com",
            set(),
        ),
        (
            "http://example.com",
            {"insecure_scheme"},
        ),
        (
            "https://192.0.2.1",
            {"ip_based_hostname"},
        ),
        (
            "https://[2001:db8::1]/login",
            {"ip_based_hostname"},
        ),
        (
            "https://bank.example@example.org",
            {"embedded_userinfo"},
        ),
        (
            "https://example.com:8443",
            {"non_standard_port"},
        ),
        (
            "https://example.com:443",
            set(),
        ),
        (
            "http://example.com:80",
            {"insecure_scheme"},
        ),
        (
            "https://example.com:80",
            {"non_standard_port"},
        ),
        (
            "https://example..com",
            {"invalid_hostname"},
        ),
        (
            "https://example.com:99999",
            {"url_parsing_failure"},
        ),
        (
            "https://example.invalid",
            {"unrecognized_public_suffix"},
        ),
        (
            "https://\u0430pple.com",
            {"suspicious_script_combination"},
        ),
        (
            "https://bücher.de",
            set(),
        ),
        (
            "https://日本語カタカナ.jp",
            set(),
        ),
        (
            "www.example.com",
            set(),
        ),
        (
            "http://192.0.2.1:8080/login",
            {
                "insecure_scheme",
                "ip_based_hostname",
                "non_standard_port",
            },
        ),
    ],
)
def test_detect_url_indicators(
    url,
    expected_categories,
):
    analysis = analyze_url(url)
    indicators = detect_url_indicators(analysis)

    actual_categories = {
        indicator.category
        for indicator in indicators
    }

    assert actual_categories == expected_categories


def test_userinfo_does_not_expose_credentials():
    analysis = analyze_url(
        "https://testuser:testpassword@example.com"
    )

    indicators = detect_url_indicators(analysis)

    assert len(indicators) == 1

    serialized = indicators[0].model_dump_json()

    assert "testuser" not in serialized
    assert "testpassword" not in serialized


def test_suspicious_script_evidence():
    analysis = analyze_url(
        "https://login.\u0430pple.com"
    )

    indicators = detect_url_indicators(analysis)

    assert len(indicators) == 1
    assert indicators[0].evidence == "\u0430pple"



@pytest.mark.parametrize(
    "message, expected_url, expected_categories",
    [
        (
            "Visit https://[2001:db8::1]",
            "https://[2001:db8::1]",
            {"ip_based_hostname"},
        ),
        (
            "Visit https://[2001:db8::1].",
            "https://[2001:db8::1]",
            {"ip_based_hostname"},
        ),
        (
            "Visit (https://[2001:db8::1]).",
            "https://[2001:db8::1]",
            {"ip_based_hostname"},
        ),
        (
            "Visit http://[2001:db8::1]:8080/login.",
            "http://[2001:db8::1]:8080/login",
            {
                "ip_based_hostname",
                "insecure_scheme",
                "non_standard_port",
            },
        ),
        (
            "Visit https://[2001:db8::1]:443.",
            "https://[2001:db8::1]:443",
            {"ip_based_hostname"},
        ),
    ],
)
def test_ipv6_message_to_indicators(
    message,
    expected_url,
    expected_categories,
):
    results = analyze_message_urls(message)

    assert len(results) == 1

    analysis = results[0]

    assert analysis.original_url == expected_url
    assert analysis.status == "completed"

    assert analysis.parsed_url is not None
    assert analysis.parsed_url.hostname == "2001:db8::1"

    assert analysis.domain_info is not None
    assert analysis.domain_info.host_type == "ip_address"
    assert analysis.domain_info.ip_version == 6

    indicators = detect_url_indicators(analysis)

    actual_categories = {
        indicator.category
        for indicator in indicators
    }

    assert actual_categories == expected_categories



def test_multiple_url_types_in_message():
    message = (
        "Visit https://example.com or "
        "(http://[2001:db8::1]:8080/login)."
    )

    results = analyze_message_urls(message)

    assert len(results) == 2

    standard_url = results[0]
    ipv6_url = results[1]

    assert standard_url.status == "completed"
    assert ipv6_url.status == "completed"

    assert detect_url_indicators(standard_url) == []

    indicators = detect_url_indicators(ipv6_url)

    assert {
        indicator.category
        for indicator in indicators
    } == {
        "ip_based_hostname",
        "insecure_scheme",
        "non_standard_port",
    }



@pytest.mark.parametrize(
    "url",
    [
        "https://bit.ly/example",
        "https://tinyurl.com/example",
        "https://t.co/example",
        "https://ow.ly/example",
        "https://www.tinyurl.com/example",
        "https://BIT.LY/example",
        "https://bit.ly./example",
    ],
)
def test_known_url_shortener(url):
    analysis = analyze_url(url)
    indicators = detect_url_indicators(analysis)

    assert "url_shortener" in {
        indicator.category
        for indicator in indicators
    }


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com",
        "https://bit.ly.example.com",
        "https://fakebit.ly/example",
        "https://example.com/bit.ly",
        "https://example.com?redirect=bit.ly",
        "https://tinyurl.com.example.org",
    ],
)
def test_url_shortener_false_positives(url):
    analysis = analyze_url(url)
    indicators = detect_url_indicators(analysis)

    assert "url_shortener" not in {
        indicator.category
        for indicator in indicators
    }


def test_url_shortener_evidence():
    analysis = analyze_url(
        "https://bit.ly/example"
    )

    indicators = detect_url_indicators(analysis)

    assert len(indicators) == 1
    assert indicators[0].category == "url_shortener"
    assert indicators[0].evidence == "bit.ly"


def test_shortener_with_insecure_scheme():
    analysis = analyze_url(
        "http://bit.ly/example"
    )

    indicators = detect_url_indicators(analysis)

    assert {
        indicator.category
        for indicator in indicators
    } == {
        "url_shortener",
        "insecure_scheme",
    }


def test_shortener_in_message():
    message = "Please visit https://bit.ly/example."

    results = analyze_message_urls(message)

    assert len(results) == 1

    indicators = detect_url_indicators(results[0])

    assert {
        indicator.category
        for indicator in indicators
    } == {"url_shortener"}



@pytest.mark.parametrize(
    "url",
    [
        "https://a.b.c.d.example.com",
        "https://a.b.c.d.e.example.com",
        "https://a.b.c.d.example.com.sg",
        "https://a.b.c.d.example.co.in",
        "https://a.b.c.d.alice.github.io",
        "https://A.B.C.D.EXAMPLE.COM",
        "https://a.b.c.d.example.com./login",
    ],
)
def test_excessive_subdomains(url):
    analysis = analyze_url(url)
    indicators = detect_url_indicators(analysis)

    assert "excessive_subdomains" in {
        indicator.category
        for indicator in indicators
    }


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com",
        "https://www.example.com",
        "https://a.b.example.com",
        "https://a.b.c.example.com",
        "https://a.b.c.example.com.sg",
        "https://a.b.c.example.co.in",
        "https://alice.github.io",
        "https://a.b.c.alice.github.io",
        "https://192.0.2.1",
        "https://[2001:db8::1]",
        "https://a.b.c.d.localhost",
        "https://a.b.c.d.example.invalid",
        "https://example..com",
        "https://example.com/a.b.c.d",
    ],
)
def test_excessive_subdomain_false_positives(url):
    analysis = analyze_url(url)
    indicators = detect_url_indicators(analysis)

    assert "excessive_subdomains" not in {
        indicator.category
        for indicator in indicators
    }


def test_excessive_subdomain_evidence():
    analysis = analyze_url(
        "https://a.b.c.d.example.com"
    )

    indicators = detect_url_indicators(analysis)

    assert len(indicators) == 1
    assert indicators[0].category == "excessive_subdomains"
    assert indicators[0].evidence == "4 subdomain labels"


def test_excessive_subdomains_with_other_indicators():
    analysis = analyze_url(
        "http://a.b.c.d.example.com:8080"
    )

    indicators = detect_url_indicators(analysis)

    assert {
        indicator.category
        for indicator in indicators
    } == {
        "excessive_subdomains",
        "insecure_scheme",
        "non_standard_port",
    }



@pytest.mark.parametrize(
    "url",
    [
        "https://secure-login-verify.example.com",
        "https://urgent-bank-account.example.com",
        "https://secure-login.bank-verify.com",
        "https://secure-login-verify.com",
        "https://secure.login.verify.example.com",
        "https://SECURE-LOGIN-VERIFY.EXAMPLE.COM",
        "https://secure-login-verify.example.com.sg",
        "https://secure-login-verify.github.io",
    ],
)
def test_contextual_keyword_combination(url):
    analysis = analyze_url(url)
    indicators = detect_url_indicators(analysis)

    assert "contextual_keyword_combination" in {
        indicator.category
        for indicator in indicators
    }


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com",
        "https://example.com/login",
        "https://secure.example.com",
        "https://secure-login.example.com",
        "https://login-login-login.example.com",
        "https://login-password-otp.example.com",
        "https://secure-login-password.example.com",
        "https://secure-login.login.com",
        "https://example.com/secure/login/verify",
        "https://secure.example.com/login/verify",
        "https://example.com?redirect=secure-login-verify",
        "https://example.com#secure-login-verify",
        "https://secure-login-verify@\u200b\u200bexample.com".replace(
            "\u200b", ""
        ),
        "https://192.0.2.1/secure/login/verify",
        "https://secure-login-verify.localhost",
        "https://secure-login-verify.invalid",
    ],
)
def test_contextual_keyword_non_triggering_cases(url):
    analysis = analyze_url(url)
    indicators = detect_url_indicators(analysis)

    assert "contextual_keyword_combination" not in {
        indicator.category
        for indicator in indicators
    }


def test_contextual_keyword_evidence():
    analysis = analyze_url(
        "https://secure-login.bank-verify.com"
    )

    indicators = detect_url_indicators(analysis)

    contextual_indicators = [
        indicator
        for indicator in indicators
        if indicator.category
        == "contextual_keyword_combination"
    ]

    assert len(contextual_indicators) == 1

    assert contextual_indicators[0].evidence == (
        "bank, login, secure, verify"
    )


def test_contextual_keywords_with_other_indicators():
    analysis = analyze_url(
        "http://secure-login-verify.example.com:8080"
    )

    indicators = detect_url_indicators(analysis)

    assert {
        indicator.category
        for indicator in indicators
    } == {
        "contextual_keyword_combination",
        "insecure_scheme",
        "non_standard_port",
    }
