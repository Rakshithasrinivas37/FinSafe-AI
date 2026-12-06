from functools import lru_cache

from presidio_analyzer import AnalyzerEngine

from backend.app.schemas.redaction import DetectedSpan
from backend.app.services.privacy.constants import (
    PRESIDIO_ENTITIES,
    PROTECTED_TERMINOLOGY,
)


@lru_cache(maxsize=1)
def get_analyzer() -> AnalyzerEngine:
    """Initialize and reuse the Presidio analyzer."""

    return AnalyzerEngine()


def should_exclude_presidio_entity(
    entity_type: str,
    value: str,
) -> bool:

    return (
        entity_type == "PERSON"
        and value.casefold() in PROTECTED_TERMINOLOGY
    )


def detect_presidio_spans(
    message: str,
) -> list[DetectedSpan]:

    analyzer = get_analyzer()

    results = analyzer.analyze(
        text=message,
        language="en",
        entities=list(PRESIDIO_ENTITIES),
    )

    spans = []

    for result in results:

        value = message[result.start:result.end]

        if should_exclude_presidio_entity(
            result.entity_type,
            value,
        ):
            continue

        spans.append(
            DetectedSpan(
                start=result.start,
                end=result.end,
                category=result.entity_type,
            )
        )

    return spans