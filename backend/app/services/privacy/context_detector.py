import re

from backend.app.schemas.redaction import DetectedSpan
from backend.app.schemas.sensitivity import (
    SensitivityDecision,
    SensitivityReason,
)
from backend.app.services.privacy.context_patterns import (
    AMOUNT_CONTEXT_PATTERNS,
    CREDENTIAL_LENGTH_PATTERN,
    DURATION_CONTEXT_PATTERN,
    INVESTMENT_RETURN_PATTERN,
    PROMOTIONAL_PREFIX_PATTERN,
    PROMOTIONAL_SUFFIX_PATTERN,
    SENSITIVE_CONTEXT_PATTERNS,
    TASK_PREFIX_PATTERN,
    TASK_SUFFIX_PATTERN,
)
from backend.app.services.privacy.sensitivity_policy import (
    CONTEXTUAL_CATEGORIES,
    classify_span_sensitivity,
)

CONTEXT_WINDOW = 80

CLAUSE_BOUNDARY_PATTERN = re.compile(
    r"(?<!\d)[.!?]|[.!?](?!\d)|"
    r"[;\r\n]|"
    r"\b(?:but|however|whereas|instead)\b",
    re.IGNORECASE,
)


def get_local_context(
    message: str,
    span: DetectedSpan,
) -> tuple[str, str]:

    left = message[
        max(0, span.start - CONTEXT_WINDOW):span.start
    ]

    right = message[
        span.end:span.end + CONTEXT_WINDOW
    ]

    left = CLAUSE_BOUNDARY_PATTERN.split(left)[-1]
    right = CLAUSE_BOUNDARY_PATTERN.split(right)[0]

    return left, right


def detect_sensitive_context(
    left: str,
    right: str,
) -> SensitivityReason | None:

    context = f"{left} {right}"

    for reason, pattern in SENSITIVE_CONTEXT_PATTERNS:
        if pattern.search(context):
            return reason

    return None


def detect_amount_context(
    left: str,
) -> SensitivityReason | None:

    for reason, pattern in AMOUNT_CONTEXT_PATTERNS:
        if pattern.search(left):
            return reason

    return None


def detect_number_context(
    value: str,
    left: str,
    right: str,
) -> SensitivityReason | None:

    # Preserve only bounded ASCII numerical quantities.
    if (
        not value.isascii()
        or not value.isdigit()
        or len(value) > 3
    ):
        return None

    quantity = int(value)

    if right.lstrip().startswith("%"):
        if INVESTMENT_RETURN_PATTERN.search(left):
            return (
                SensitivityReason.ADVERTISED_INVESTMENT_RETURN
            )

        if (
            PROMOTIONAL_PREFIX_PATTERN.search(left)
            and PROMOTIONAL_SUFFIX_PATTERN.search(right)
        ):
            return SensitivityReason.PROMOTIONAL_PERCENTAGE

    if (
        1 <= quantity <= 100
        and TASK_PREFIX_PATTERN.search(left)
        and TASK_SUFFIX_PATTERN.search(right)
    ):
        return SensitivityReason.TASK_QUANTITY

    if (
        3 <= quantity <= 12
        and CREDENTIAL_LENGTH_PATTERN.search(right)
    ):
        return SensitivityReason.CREDENTIAL_LENGTH

    return None


def detect_duration_context(
    left: str,
    right: str,
) -> SensitivityReason | None:

    if DURATION_CONTEXT_PATTERN.search(
        f"{left} {right}"
    ):
        return SensitivityReason.ORDINARY_DURATION

    return None


def assess_contextual_sensitivity(
    message: str,
    span: DetectedSpan,
) -> SensitivityDecision:

    if span.end > len(message):
        raise ValueError("Span exceeds message length.")

    if span.category not in CONTEXTUAL_CATEGORIES:
        return classify_span_sensitivity(span)

    left, right = get_local_context(message, span)

    sensitive_reason = detect_sensitive_context(
        left,
        right,
    )

    if sensitive_reason is not None:
        return classify_span_sensitivity(
            span,
            contextual_reason=sensitive_reason,
        )

    value = message[span.start:span.end]

    reason = None

    if span.category == "AMOUNT":
        reason = detect_amount_context(left)

    elif span.category == "DURATION":
        reason = detect_duration_context(
            left,
            right,
        )

    elif span.category == "NUMBER":
        reason = detect_number_context(
            value,
            left,
            right,
        )

    return classify_span_sensitivity(
        span,
        contextual_reason=reason,
    )