"""Experimental LLM draft; never a verified financial-safety response."""
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

MAX_ATOMIC_RECOMMENDATIONS = 12

ActionText = Annotated[str, StringConstraints(min_length=10, max_length=400, pattern=r"\S")]
SourceID = Annotated[str, StringConstraints(pattern=r"^SG-[0-9]{3}$")]
EvidenceText = Annotated[str, StringConstraints(min_length=20, max_length=1200, pattern=r"\S")]


class GeneratedRecommendation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    # Atomicity is a semantic property; schema descriptions are a contract,
    # not proof that the model produced exactly one action.
    action: ActionText = Field(
        description="One independently verifiable safety action, preserving its conditions and negations."
    )
    source_id: SourceID = Field(description="The supplied source ID for this action.")
    evidence_quote: EvidenceText = Field(
        description="A verbatim complete supporting sentence or consecutive sentences from that source."
    )


class GeneratedGuidanceDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    recommendations: tuple[GeneratedRecommendation, ...] = Field(
        min_length=1,
        max_length=MAX_ATOMIC_RECOMMENDATIONS,
        description="Separate atomic actions, each carrying its own citation and evidence.",
    )
