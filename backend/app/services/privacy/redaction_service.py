from backend.app.schemas.redaction import DetectedSpan
from backend.app.services.privacy.constants import (
    REDACTION_PLACEHOLDERS,
)
from backend.app.services.privacy.credential_context_filter import (
    filter_credential_context_spans,
)
from backend.app.services.privacy.custom_detectors import (
    detect_amount_spans,
    detect_credential_spans,
    detect_duration_spans,
    detect_number_spans,
    detect_url_reference_spans,
    detect_url_spans,
)
from backend.app.services.privacy.duration_normalizer import (
    classify_duration,
)
from backend.app.services.privacy.preservation_resolver import (
    resolve_contextual_preservation,
)
from backend.app.services.privacy.presidio_detector import (
    detect_presidio_spans,
)
from backend.app.services.privacy.span_resolver import (
    resolve_redaction_spans,
)


def get_replacement(
    message: str,
    span: DetectedSpan,
) -> str:

    if span.category == "URL":
        if not span.url_indices:
            raise ValueError(
                "URL span is missing occurrence indices"
            )

        return " ".join(
            f"[URL_{index}]"
            for index in span.url_indices
        )

    if span.category == "DURATION":
        value = message[span.start:span.end]
        return classify_duration(value)

    if span.category not in REDACTION_PLACEHOLDERS:
        raise ValueError(
            f"Unsupported redaction category: {span.category}"
        )

    return REDACTION_PLACEHOLDERS[span.category]


def apply_redaction(
    message: str,
    spans: list[DetectedSpan],
) -> str:

    result = message

    sorted_spans = sorted(
        spans,
        key=lambda span: span.start,
        reverse=True,
    )

    for span in sorted_spans:
        if span.end > len(message):
            raise ValueError(
                "Redaction span exceeds message length"
            )

        replacement = get_replacement(message, span)

        result = (
            result[:span.start]
            + replacement
            + result[span.end:]
        )

    return result

def collect_detected_spans(
    message: str,
) -> list[DetectedSpan]:

    if not message.strip():
        return []

    spans: list[DetectedSpan] = []

    spans.extend(detect_url_spans(message))
    spans.extend(detect_url_reference_spans(message))
    spans.extend(detect_credential_spans(message))
    spans.extend(detect_amount_spans(message))
    spans.extend(detect_duration_spans(message))
    spans.extend(detect_number_spans(message))

    presidio_spans = detect_presidio_spans(message)

    filtered_presidio_spans = filter_credential_context_spans(
        message=message,
        spans=presidio_spans,
    )

    spans.extend(filtered_presidio_spans)

    return spans

def collect_redaction_spans(
    message: str,
) -> list[DetectedSpan]:

    spans = collect_detected_spans(message)

    return resolve_redaction_spans(spans)


def collect_contextual_redaction_spans(
    message: str,
) -> tuple[list[DetectedSpan], list[DetectedSpan]]:

    spans = collect_detected_spans(message)

    redaction_spans, approved_spans = (
        resolve_contextual_preservation(
            message,
            spans,
        )
    )

    return (
        resolve_redaction_spans(redaction_spans),
        approved_spans,
    )


def redact_with_authorized_positions(
    message: str,
) -> tuple[str, frozenset[int]]:
    """Screen content and track approved output positions."""

    redactions, approved = (
        collect_contextual_redaction_spans(message)
    )

    redactions = sorted(
        redactions,
        key=lambda span: span.start,
    )

    approved_positions: set[int] = set()

    for span in approved:
        if span.end > len(message):
            raise ValueError("Invalid approved span.")

        if span.category not in {
            "AMOUNT",
            "DURATION",
            "NUMBER",
        }:
            raise ValueError("Invalid approved category.")

        approved_positions.update(
            range(span.start, span.end)
        )

    parts: list[str] = []
    authorized: set[int] = set()

    cursor = 0
    output_offset = 0

    for span in redactions:
        if (
            span.start < cursor
            or span.end > len(message)
        ):
            raise ValueError("Invalid redaction span.")

        if any(
            position in approved_positions
            for position in range(span.start, span.end)
        ):
            raise ValueError(
                "Conflicting privacy decisions."
            )

        unchanged = message[cursor:span.start]

        parts.append(unchanged)

        authorized.update(
            output_offset + position - cursor
            for position in range(cursor, span.start)
            if position in approved_positions
        )

        output_offset += len(unchanged)

        replacement = get_replacement(message, span)

        # Normalize only internally generated URL placeholders.
        if span.category == "URL":
            replacement = " ".join(
                "[URL]" for _ in span.url_indices
            )

        parts.append(replacement)

        output_offset += len(replacement)
        cursor = span.end

    parts.append(message[cursor:])

    authorized.update(
        output_offset + position - cursor
        for position in range(cursor, len(message))
        if position in approved_positions
    )

    return "".join(parts), frozenset(authorized)


def redact_message(
    message: str,
    *,
    context_aware: bool = False,
) -> str:
    """Redact sensitive information from a message."""

    if not message.strip():
        return message

    if context_aware:
        resolved_spans, _ = (
            collect_contextual_redaction_spans(message)
        )
    else:
        resolved_spans = collect_redaction_spans(message)

    return apply_redaction(
        message,
        resolved_spans,
    )