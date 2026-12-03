
import regex

from backend.app.schemas.unicode_analysis import (
    LabelScriptAnalysis,
    UnicodeAnalysis,
)

SUPPORTED_SCRIPTS = (
    "Latin",
    "Cyrillic",
    "Greek",
    "Han",
    "Hiragana",
    "Katakana",
    "Hangul",
    "Bopomofo",
    "Devanagari",
    "Kannada",
    "Tamil",
    "Telugu",
    "Malayalam",
    "Bengali",
    "Gujarati",
    "Arabic",
    "Hebrew",
    "Thai",
)

SCRIPT_PATTERNS = {
    script: regex.compile(
        rf"\p{{Script={script}}}"
    )
    for script in SUPPORTED_SCRIPTS
}

NEUTRAL_PATTERN = regex.compile(
    r"[\p{Script=Common}\p{Script=Inherited}]"
)

SUSPICIOUS_SCRIPT_PAIRS = (
    frozenset({"Latin", "Cyrillic"}),
    frozenset({"Latin", "Greek"}),
    frozenset({"Cyrillic", "Greek"}),
)


def identify_script(character: str) -> str | None:
    """Identify the script of a single Unicode character."""

    if NEUTRAL_PATTERN.fullmatch(character):
        return None

    for script, pattern in SCRIPT_PATTERNS.items():
        if pattern.fullmatch(character):
            return script

    return "Other"


def analyze_label(label: str) -> LabelScriptAnalysis:
    """Analyze Unicode scripts within a domain label."""

    scripts = set()
    has_unclassified_characters = False

    for character in label:
        script = identify_script(character)

        if script is None:
            continue

        if script == "Other":
            has_unclassified_characters = True
            continue

        scripts.add(script)

    is_mixed_script = len(scripts) > 1

    has_suspicious_combination = any(
        pair.issubset(scripts)
        for pair in SUSPICIOUS_SCRIPT_PAIRS
    )

    return LabelScriptAnalysis(
        label=label,
        scripts=sorted(scripts),
        is_mixed_script=is_mixed_script,
        has_suspicious_script_combination=(
            has_suspicious_combination
        ),
        has_unclassified_characters=(
            has_unclassified_characters
        ),
    )


def analyze_unicode_hostname(
    hostname: str,
) -> UnicodeAnalysis:
    """Analyze scripts in a normalized Unicode hostname."""

    labels = [
        analyze_label(label)
        for label in hostname.split(".")
        if label
    ]

    return UnicodeAnalysis(
        hostname=hostname,
        labels=labels,
        has_mixed_script_labels=any(
            label.is_mixed_script
            for label in labels
        ),
        has_suspicious_script_combination=any(
            label.has_suspicious_script_combination
            for label in labels
        ),
        has_unclassified_characters=any(
            label.has_unclassified_characters
            for label in labels
        ),
    )
