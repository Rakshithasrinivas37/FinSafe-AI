import pytest

from backend.app.services.url_analysis.unicode_analyzer import (
    analyze_label,
    analyze_unicode_hostname,
    identify_script,
)


@pytest.mark.parametrize(
    "character, expected",
    [
        ("a", "Latin"),
        ("ü", "Latin"),
        ("é", "Latin"),
        ("\u0430", "Cyrillic"),
        ("α", "Greek"),
        ("例", "Han"),
        ("अ", "Devanagari"),
        ("ಅ", "Kannada"),
        ("1", None),
        ("-", None),
        (".", None),
        ("\u0301", None),
    ],
)
def test_identify_script(character, expected):
    assert identify_script(character) == expected


@pytest.mark.parametrize(
    "label, expected_scripts",
    [
        ("apple", ["Latin"]),
        ("bücher", ["Latin"]),
        ("bank123", ["Latin"]),
        ("secure-login", ["Latin"]),
        ("例子", ["Han"]),
        ("пример", ["Cyrillic"]),
        ("12345", []),
    ],
)
def test_single_script_label(label, expected_scripts):
    result = analyze_label(label)

    assert result.scripts == expected_scripts
    assert result.is_mixed_script is False
    assert result.has_suspicious_script_combination is False


@pytest.mark.parametrize(
    "label",
    [
        "\u0430pple",
        "\u03b1pple",
    ],
)
def test_suspicious_mixed_script_label(label):
    result = analyze_label(label)

    assert result.is_mixed_script is True
    assert result.has_suspicious_script_combination is True


def test_japanese_mixed_script_label():
    result = analyze_label("日本語カタカナ")

    assert result.scripts == ["Han", "Katakana"]
    assert result.is_mixed_script is True
    assert result.has_suspicious_script_combination is False


@pytest.mark.parametrize(
    "hostname",
    [
        "example.com",
        "bücher.de",
        "例子.com",
        "пример.com",
        "shop.例子.com",
    ],
)
def test_hostname_without_mixed_script_labels(hostname):
    result = analyze_unicode_hostname(hostname)

    assert result.has_mixed_script_labels is False
    assert result.has_suspicious_script_combination is False


def test_hostname_with_suspicious_label():
    result = analyze_unicode_hostname(
        "login.\u0430pple.com"
    )

    assert result.has_mixed_script_labels is True
    assert result.has_suspicious_script_combination is True

    suspicious_labels = [
        label.label
        for label in result.labels
        if label.has_suspicious_script_combination
    ]

    assert suspicious_labels == ["\u0430pple"]


def test_unclassified_script():
    result = analyze_label("\u0531")

    assert result.has_unclassified_characters is True
    assert result.has_suspicious_script_combination is False


def test_empty_hostname():
    result = analyze_unicode_hostname("")

    assert result.labels == []
    assert result.has_mixed_script_labels is False
    assert result.has_suspicious_script_combination is False
