from backend.app.schemas.redaction import DetectedSpan
from backend.app.services.privacy.patterns import (
    AMOUNT_PATTERN,
    CREDENTIAL_PATTERN,
    DURATION_PATTERN,
    NUMBER_PATTERN,
)
from backend.app.services.url_analysis.url_extractor import (
    extract_url_spans,
)


def detect_amount_spans(
    message: str,
) -> list[DetectedSpan]:

    return [
        DetectedSpan(
            start=match.start(),
            end=match.end(),
            category="AMOUNT",
        )
        for match in AMOUNT_PATTERN.finditer(message)
    ]


def detect_credential_spans(
    message: str,
) -> list[DetectedSpan]:

    spans = []

    for match in CREDENTIAL_PATTERN.finditer(message):
        value = match.group("credential")

        value = value.rstrip(".!?")

        if not value:
            continue

        start = match.start("credential")

        spans.append(
            DetectedSpan(
                start=start,
                end=start + len(value),
                category="CREDENTIAL",
            )
        )

    return spans


def detect_duration_spans(
    message: str,
) -> list[DetectedSpan]:

    return [
        DetectedSpan(
            start=match.start("duration"),
            end=match.end("duration"),
            category="DURATION",
        )
        for match in DURATION_PATTERN.finditer(message)
    ]


def detect_number_spans(
    message: str,
) -> list[DetectedSpan]:

    return [
        DetectedSpan(
            start=match.start(),
            end=match.end(),
            category="NUMBER",
        )
        for match in NUMBER_PATTERN.finditer(message)
    ]


def detect_url_spans(message: str) -> list[DetectedSpan]:
    """Detect complete URL spans for privacy protection."""

    return [
        DetectedSpan(
            start=span.start,
            end=span.raw_end,
            category="URL",
        )
        for span in extract_url_spans(message)
    ]