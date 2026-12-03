
from collections import Counter

from backend.app.schemas.llm_evidence import LLMEvidence
from backend.app.schemas.llm_response import LLMStructuredResponse


class EvidenceValidationError(Exception):
    """Raised when LLM evidence references are invalid."""


def validate_evidence_references(
    response: LLMStructuredResponse,
    evidence_items: list[LLMEvidence],
) -> None:
    """Validate LLM references against prepared evidence."""

    expected_ids = Counter(
        item.evidence_id
        for item in evidence_items
    )

    returned_ids = Counter(
        item.evidence_id
        for item in response.indicator_explanations
    )

    if any(
        count > 1
        for count in expected_ids.values()
    ):
        raise EvidenceValidationError(
            "Prepared evidence contains duplicate IDs."
        )

    if expected_ids != returned_ids:
        raise EvidenceValidationError(
            "LLM evidence references do not match "
            "the prepared evidence."
        )
