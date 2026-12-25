from backend.app.schemas.redaction import DetectedSpan
from backend.app.schemas.sensitivity import (
    SensitivityDecision,
    SensitivityLevel,
    SensitivityReason,
)
from backend.app.services.privacy.context_detector import (
    assess_contextual_sensitivity,
)
from backend.app.services.privacy.span_resolver import (
    spans_overlap,
)


def contains_span(
    outer: DetectedSpan,
    inner: DetectedSpan,
) -> bool:

    return (
        outer.start <= inner.start
        and inner.end <= outer.end
    )


def is_redundant_number(
    candidate: DetectedSpan,
    other: DetectedSpan,
    decision: SensitivityDecision,
) -> bool:

    return (
        candidate.category in {"AMOUNT", "DURATION"}
        and other.category == "NUMBER"
        and contains_span(candidate, other)
        and decision.level == SensitivityLevel.UNCERTAIN
        and decision.reason
        == SensitivityReason.INSUFFICIENT_CONTEXT
    )


def resolve_contextual_preservation(
    message: str,
    spans: list[DetectedSpan],
) -> tuple[list[DetectedSpan], list[DetectedSpan]]:

    assessed = [
        (
            span,
            assess_contextual_sensitivity(message, span),
        )
        for span in spans
    ]

    approved: list[DetectedSpan] = []

    for index, (candidate, decision) in enumerate(assessed):

        if decision.should_redact:
            continue

        blocked = False

        for other_index, (
            other,
            other_decision,
        ) in enumerate(assessed):

            if index == other_index:
                continue

            if not spans_overlap(candidate, other):
                continue

            if is_redundant_number(
                candidate,
                other,
                other_decision,
            ):
                continue

            # Any other overlapping redaction decision
            # takes precedence.
            if other_decision.should_redact:
                blocked = True
                break

            # Do not approve ambiguous partial overlaps.
            if not (
                contains_span(candidate, other)
                or contains_span(other, candidate)
            ):
                blocked = True
                break

        if not blocked:
            approved.append(candidate)

    redaction_spans: list[DetectedSpan] = []

    for span, decision in assessed:

        if span in approved:
            continue

        redundant = any(
            is_redundant_number(
                candidate,
                span,
                decision,
            )
            for candidate in approved
        )

        if redundant:
            continue

        redaction_spans.append(span)

        # Final safeguard
        # Revoke conflicting approvals until no conflicts remain.
        while True:
            conflicting = [
                candidate
                for candidate in approved
                if any(
                    spans_overlap(candidate, span)
                    for span in redaction_spans
                )
            ]

            if not conflicting:
                break

            redaction_spans.extend(conflicting)

            approved = [
                candidate
                for candidate in approved
                if candidate not in conflicting
            ]

    return redaction_spans, approved