import json

from backend.app.schemas.reference_classification import (
    ReferenceClassification,
)
from backend.app.services.evidence_candidate_service import (
    generate_evidence_candidates,
)
from backend.app.services.financial_classification_policy import (
    validate_classification,
)


class ReferenceClassificationError(ValueError):
    """Reference-based classification cannot be accepted."""


MAX_RESPONSE_BYTES = 65536
MAX_EVIDENCE_LENGTH = 512


def validate_reference_classification(
    response_json: str,
    *,
    screened_message: str,
):
    if not isinstance(response_json, str):
        raise ReferenceClassificationError(
            "Invalid response type."
        )

    if len(response_json.encode("utf-8")) > MAX_RESPONSE_BYTES:
        raise ReferenceClassificationError(
            "Response size exceeded."
        )

    response = ReferenceClassification.model_validate_json(
        response_json
    )

    candidates = {
        candidate.id: candidate
        for candidate in generate_evidence_candidates(
            screened_message
        )
    }

    resolved_indicators = []

    for indicator in response.indicators:

        ids = indicator.evidence_ids

        if len(set(ids)) != len(ids):
            raise ReferenceClassificationError(
                "Duplicate evidence references."
            )

        if any(ref not in candidates for ref in ids):
            raise ReferenceClassificationError(
                "Unknown evidence reference."
            )

        selected = sorted(
            (candidates[ref] for ref in ids),
            key=lambda candidate: candidate.start,
        )

        start = selected[0].start
        end = selected[-1].end

        evidence = screened_message[start:end]

        if len(evidence) > MAX_EVIDENCE_LENGTH:
            raise ReferenceClassificationError(
                "Resolved evidence exceeds length limit."
            )

        resolved_indicators.append(
            {
                "category": indicator.category,
                "evidence": evidence,
                "explanation": indicator.explanation,
            }
        )

    resolved = response.model_dump(mode="json")
    resolved["indicators"] = resolved_indicators

    return validate_classification(
        json.dumps(
            resolved,
            ensure_ascii=True,
            allow_nan=False,
        ),
        screened_message=screened_message,
    )