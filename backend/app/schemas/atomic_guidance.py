"""Experimental catalog-guided draft and server-resolved evidence contracts."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from backend.app.schemas.generated_guidance import (
    MAX_ATOMIC_RECOMMENDATIONS,
    ActionText,
    EvidenceText,
    SourceID,
)

ActionID = Annotated[str, StringConstraints(pattern=r"^SG-[0-9]{3}-A[0-9]{2}$")]


class AtomicGeneratedRecommendation(BaseModel):
    """Provider may rewrite an action, but cannot supply citation metadata."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    action_id: ActionID
    action: ActionText


class AtomicGeneratedDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    recommendations: tuple[AtomicGeneratedRecommendation, ...] = Field(
        min_length=1, max_length=MAX_ATOMIC_RECOMMENDATIONS,
    )


class ResolvedAtomicRecommendation(AtomicGeneratedRecommendation):
    """Evidence is bound locally using the authorized action ID."""

    source_id: SourceID
    evidence_quote: EvidenceText


class ResolvedAtomicDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    recommendations: tuple[ResolvedAtomicRecommendation, ...] = Field(
        min_length=1, max_length=MAX_ATOMIC_RECOMMENDATIONS,
    )
    semantic_validation_performed: Literal[False] = False
    production_approved: Literal[False] = False
