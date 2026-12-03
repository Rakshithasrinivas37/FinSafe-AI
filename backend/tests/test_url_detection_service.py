from backend.app.services.url_analysis.url_detection_service import (
    detect_message_urls,
)


def test_message_without_urls():
    results = detect_message_urls(
        "Please contact your bank."
    )

    assert results == []


def test_empty_message():
    assert detect_message_urls("") == []


def test_url_without_indicators():
    results = detect_message_urls(
        "Visit https://example.com"
    )

    assert len(results) == 1

    result = results[0]

    assert result.analysis.status == "completed"
    assert result.indicators == []
    assert result.has_indicators is False


def test_url_with_indicators():
    results = detect_message_urls(
        "Visit http://bit.ly/sample"
    )

    assert len(results) == 1

    result = results[0]

    assert result.has_indicators is True

    assert {
        indicator.category
        for indicator in result.indicators
    } == {
        "insecure_scheme",
        "url_shortener",
    }


def test_multiple_urls():
    results = detect_message_urls(
        "Visit https://example.com or "
        "http://bit.ly/sample"
    )

    assert len(results) == 2

    assert results[0].analysis.original_url == (
        "https://example.com"
    )

    assert results[0].has_indicators is False

    assert results[1].analysis.original_url == (
        "http://bit.ly/sample"
    )

    assert results[1].has_indicators is True


def test_contextual_keyword_detection():
    results = detect_message_urls(
        "Verify at "
        "https://secure-login-verify.example.com"
    )

    assert len(results) == 1

    assert {
        indicator.category
        for indicator in results[0].indicators
    } == {
        "contextual_keyword_combination",
    }


def test_failed_url_does_not_interrupt_analysis():
    results = detect_message_urls(
        "Visit https://example.com:99999 or "
        "https://example.org"
    )

    assert len(results) == 2

    assert results[0].analysis.status == (
        "parsing_failed"
    )

    assert {
        indicator.category
        for indicator in results[0].indicators
    } == {
        "url_parsing_failure",
    }

    assert results[1].analysis.status == "completed"
    assert results[1].indicators == []


def test_ipv6_url_detection():
    results = detect_message_urls(
        "Visit http://[2001:db8::1]:8080/login"
    )

    assert len(results) == 1

    assert {
        indicator.category
        for indicator in results[0].indicators
    } == {
        "insecure_scheme",
        "ip_based_hostname",
        "non_standard_port",
    }


def test_duplicate_urls_preserve_occurrences():
    results = detect_message_urls(
        "Visit https://example.com and "
        "https://example.com"
    )

    assert len(results) == 2

    assert (
        results[0].analysis.original_url
        == results[1].analysis.original_url
    )


def test_url_detection_serialization():
    results = detect_message_urls(
        "Visit http://bit.ly/sample"
    )

    serialized = results[0].model_dump()

    assert serialized["analysis"]["status"] == (
        "completed"
    )

    assert len(serialized["indicators"]) == 2
