from backend.app.schemas.redaction import DetectedSpan
from backend.app.services.privacy.constants import SPAN_PRIORITY


def spans_overlap(
    first: DetectedSpan,
    second: DetectedSpan,
) -> bool:

    return (
        first.start < second.end
        and second.start < first.end
    )


def merge_spans(
    first: DetectedSpan,
    second: DetectedSpan,
) -> DetectedSpan:

    if not spans_overlap(first, second):
        raise ValueError(
            "Cannot merge non-overlapping spans"
        )

    category = max(
        (first.category, second.category),
        key=lambda category: SPAN_PRIORITY[category],
    )

    url_indices = tuple(
        sorted(
            set(first.url_indices)
            | set(second.url_indices)
        )
    )

    return DetectedSpan(
        start=min(first.start, second.start),
        end=max(first.end, second.end),
        category=category,
        url_indices=url_indices,
    )


def resolve_redaction_spans(
    spans: list[DetectedSpan],
) -> list[DetectedSpan]:

    if not spans:
        return []

    sorted_spans = sorted(
        spans,
        key=lambda span: (span.start, span.end),
    )

    resolved = [sorted_spans[0]]

    for current in sorted_spans[1:]:
        previous = resolved[-1]

        if spans_overlap(previous, current):
            resolved[-1] = merge_spans(
                previous,
                current,
            )
        else:
            resolved.append(current)

    return resolved