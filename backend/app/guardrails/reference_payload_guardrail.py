import json
from dataclasses import asdict

from backend.app.guardrails.classification_payload_guardrail import (
    ClassificationPayloadError,
    prepare_classification_payload,
)
from backend.app.services.evidence_candidate_service import (
    generate_evidence_candidates,
)

MAX_PAYLOAD_BYTES = 65536


def prepare_reference_payload(
    message: str,
    *,
    context_aware: bool = False,
) -> tuple[str, str]:

    screened, _ = prepare_classification_payload(
        message,
        context_aware=context_aware,
    )

    candidates = generate_evidence_candidates(screened)

    if not candidates:
        raise ClassificationPayloadError(
            "No evidence candidates."
        )

    for candidate in candidates:
        if candidate.text != screened[
            candidate.start:candidate.end
        ]:
            raise ClassificationPayloadError(
                "Evidence candidate integrity failure."
            )

    payload = json.dumps(
        {
            "message": screened,
            "evidence_candidates": [
                asdict(candidate)
                for candidate in candidates
            ],
        },
        ensure_ascii=True,
        allow_nan=False,
    )

    if len(payload.encode("utf-8")) > MAX_PAYLOAD_BYTES:
        raise ClassificationPayloadError(
            "Reference payload exceeds limit."
        )

    return screened, payload