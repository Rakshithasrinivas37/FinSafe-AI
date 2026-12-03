
from backend.app.schemas.indicators import DetectedIndicator
from backend.app.schemas.llm_evidence import LLMEvidence
from backend.app.schemas.url_detection import URLDetectionResult
from backend.app.services.llm.evidence_descriptions import (
    TEXT_EVIDENCE_DESCRIPTIONS,
    URL_EVIDENCE_DESCRIPTIONS,
)


class EvidencePreparationError(Exception):
    """Raised when evidence cannot be safely prepared."""


def prepare_llm_evidence(
    indicators: list[DetectedIndicator],
    url_results: list[URLDetectionResult],
) -> list[LLMEvidence]:
    """Prepare privacy-minimized evidence for the LLM."""

    evidence_items: list[LLMEvidence] = []

    # Step 1: Prepare text evidence.
    for indicator in indicators:
        description = TEXT_EVIDENCE_DESCRIPTIONS.get(
            indicator.category
        )

        if description is None:
            raise EvidencePreparationError(
                "Unsupported text indicator category."
            )

        evidence_items.append(
            LLMEvidence(
                evidence_id=f"E{len(evidence_items) + 1:03d}",
                source="text",
                category=indicator.category,
                evidence=description,
            )
        )

    # Step 2: Prepare URL evidence.
    for url_index, result in enumerate(
        url_results,
        start=1,
    ):
        for indicator in result.indicators:
            description = URL_EVIDENCE_DESCRIPTIONS.get(
                indicator.category
            )

            if description is None:
                raise EvidencePreparationError(
                    "Unsupported URL indicator category."
                )

            evidence_items.append(
                LLMEvidence(
                    evidence_id=f"E{len(evidence_items) + 1:03d}",
                    source="url",
                    category=indicator.category,
                    evidence=description,
                    url_index=url_index,
                )
            )

    return evidence_items
