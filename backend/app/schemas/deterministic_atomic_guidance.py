"""Experimental response for server-resolved, human-reviewed atomic guidance."""
from typing import Literal, Self

from pydantic import model_validator

from backend.app.schemas.atomic_approval import SHA256
from backend.app.schemas.atomic_guidance import ActionID
from backend.app.schemas.generated_guidance import EvidenceText, SourceID
from backend.app.schemas.grounded_guidance import (
    GroundedGuidance,
    GuidanceRecommendation,
)


class ApprovedAtomicRecommendation(GuidanceRecommendation):
    recommendation_id: ActionID
    source_id: SourceID
    evidence_quote: EvidenceText
    action_binding_sha256: SHA256


class DeterministicAtomicGuidance(GroundedGuidance):
    """Standalone pilot contract; the existing API schema is unchanged."""

    generation_method: Literal["deterministic_approved_atomic_actions"] = (
        "deterministic_approved_atomic_actions"
    )
    recommendations: tuple[ApprovedAtomicRecommendation, ...] = ()
    approval_manifest_sha256: SHA256 | None = None
    human_content_approval_verified: bool = False

    @model_validator(mode="after")
    def check_approval_metadata(self) -> Self:
        if self.status == "unavailable":
            if self.human_content_approval_verified or self.approval_manifest_sha256 is not None:
                raise ValueError("Unavailable guidance cannot claim content approval.")
            return self
        if not self.human_content_approval_verified or self.approval_manifest_sha256 is None:
            raise ValueError("Available atomic guidance requires approval metadata.")
        passages = {citation.source_id: citation.summary for citation in self.citations}
        for item in self.recommendations:
            if not item.recommendation_id.startswith(item.source_id + "-"):
                raise ValueError("Atomic recommendation source mismatch.")
            if item.evidence_quote not in passages[item.source_id]:
                raise ValueError("Atomic recommendation evidence mismatch.")
        return self
