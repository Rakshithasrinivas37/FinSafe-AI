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

def collect_redaction_spans(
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

    return resolve_redaction_spans(spans)


def redact_message(message: str) -> str:
    """Redact sensitive information from a message."""

    if not message.strip():
        return message

    resolved_spans = collect_redaction_spans(message)

    return apply_redaction(message, resolved_spans)