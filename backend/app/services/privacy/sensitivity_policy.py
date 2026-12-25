from backend.app.schemas.redaction import DetectedSpan
from backend.app.schemas.sensitivity import (
    SensitivityDecision,
    SensitivityLevel,
    SensitivityReason,
)

PROTECTED_CATEGORIES = frozenset({
    "URL",
    "URL_REFERENCE",
    "CREDENTIAL",
    "CREDIT_CARD",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "PERSON",
})

CONTEXTUAL_CATEGORIES = frozenset({
    "AMOUNT",
    "DURATION",
    "NUMBER",
})

SENSITIVE_REASONS = frozenset({
    SensitivityReason.PROTECTED_ENTITY,
    SensitivityReason.AUTHENTICATION_CREDENTIAL,
    SensitivityReason.FINANCIAL_IDENTIFIER,
    SensitivityReason.PERSONAL_IDENTIFIER,
    SensitivityReason.PRIVATE_FINANCIAL_AMOUNT,
    SensitivityReason.PRIVATE_TRANSACTION,
})

NON_SENSITIVE_REASONS = frozenset({
    SensitivityReason.ADVERTISED_EARNINGS,
    SensitivityReason.ADVERTISED_FEE,
    SensitivityReason.ADVERTISED_REWARD,
    SensitivityReason.PROMOTIONAL_PERCENTAGE,
    SensitivityReason.ADVERTISED_INVESTMENT_RETURN,
    SensitivityReason.ORDINARY_DURATION,
    SensitivityReason.TASK_QUANTITY,
    SensitivityReason.CREDENTIAL_LENGTH,
})

UNCERTAIN_REASONS = frozenset({
    SensitivityReason.CONFLICTING_CONTEXT,
    SensitivityReason.INSUFFICIENT_CONTEXT,
    SensitivityReason.UNSUPPORTED_CATEGORY,
})


def create_sensitivity_decision(
    *,
    start: int,
    end: int,
    reason: SensitivityReason,
) -> SensitivityDecision:

    if not isinstance(reason, SensitivityReason):
        raise TypeError("Invalid sensitivity reason.")

    if reason in SENSITIVE_REASONS:
        level = SensitivityLevel.SENSITIVE

    elif reason in NON_SENSITIVE_REASONS:
        level = SensitivityLevel.NON_SENSITIVE

    else:
        level = SensitivityLevel.UNCERTAIN

    return SensitivityDecision(
        start=start,
        end=end,
        level=level,
        reason=reason,
    )


def classify_span_sensitivity(
    span: DetectedSpan,
    *,
    contextual_reason: SensitivityReason | None = None,
) -> SensitivityDecision:

    if span.category in PROTECTED_CATEGORIES:
        reason = SensitivityReason.PROTECTED_ENTITY

    elif span.category not in CONTEXTUAL_CATEGORIES:
        reason = SensitivityReason.UNSUPPORTED_CATEGORY

    elif contextual_reason is None:
        reason = SensitivityReason.INSUFFICIENT_CONTEXT

    else:
        reason = contextual_reason

    return create_sensitivity_decision(
        start=span.start,
        end=span.end,
        reason=reason,
    )