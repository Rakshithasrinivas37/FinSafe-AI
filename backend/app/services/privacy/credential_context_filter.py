from backend.app.schemas.redaction import DetectedSpan
from backend.app.services.privacy.patterns import (
    QUOTED_CREDENTIAL_PATTERN,
)


def filter_credential_context_spans(
    message: str,
    spans: list[DetectedSpan],
) -> list[DetectedSpan]:
    """Remove false PERSON detections within quoted assignments."""

    quoted_assignments = [
        (
            match.start(),
            match.end(),
            match.start("credential"),
            match.end("credential"),
        )
        for match in QUOTED_CREDENTIAL_PATTERN.finditer(message)
    ]

    if not quoted_assignments:
        return spans

    filtered_spans: list[DetectedSpan] = []

    for span in spans:
        if span.category != "PERSON":
            filtered_spans.append(span)
            continue

        is_credential_false_positive = any(
            assignment_start <= span.start
            and span.end <= assignment_end
            and span.start < credential_end
            and span.end > credential_start
            for (
                assignment_start,
                assignment_end,
                credential_start,
                credential_end,
            ) in quoted_assignments
        )

        if not is_credential_false_positive:
            filtered_spans.append(span)

    return filtered_spans