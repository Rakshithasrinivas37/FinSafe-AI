"""Structured response for the deterministic pilot guidance layer."""
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class GuidanceRecommendation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    recommendation_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    source_id: str = Field(min_length=1)


class GuidanceCitation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    source_id: str
    chunk_id: str
    title: str
    publisher: str
    url: str
    jurisdiction: str
    reviewed_on: str
    summary: str
    text_sha256: str
    content_kind: Literal["curated_paraphrase"] = "curated_paraphrase"


class GroundedGuidance(BaseModel):
    """Evidence-backed advice is separate from the scam classification."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    status: Literal["available", "partial", "unavailable"]
    reason: Literal[
        "matched_topics",
        "partial_route",
        "unsupported_jurisdiction",
        "classification_unavailable",
        "uncertain_classification",
        "not_applicable",
        "no_supported_topic",
        "validation_failed",
        "retrieval_error",
    ]
    jurisdiction: str
    routing_status: str
    recommendations: tuple[GuidanceRecommendation, ...] = ()
    citations: tuple[GuidanceCitation, ...] = ()
    unmapped_scam_types: tuple[str, ...] = ()
    limitations: tuple[str, ...]
    generation_method: Literal["extractive_curated_actions"] = "extractive_curated_actions"
    live_source_verification_performed: Literal[False] = False
    external_llm_called_by_service: Literal[False] = False
    production_approved: Literal[False] = False

    @model_validator(mode="after")
    def check_citation_consistency(self) -> Self:
        ids = [citation.source_id for citation in self.citations]
        recommendation_ids = [item.recommendation_id for item in self.recommendations]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate citation source.")
        if len(recommendation_ids) != len(set(recommendation_ids)):
            raise ValueError("Duplicate recommendation ID.")
        if {item.source_id for item in self.recommendations} != set(ids):
            raise ValueError("Every recommendation requires a citation and every citation must be used.")
        if any(citation.jurisdiction != self.jurisdiction for citation in self.citations):
            raise ValueError("Citation jurisdiction mismatch.")
        if self.status == "unavailable":
            if self.recommendations or self.citations:
                raise ValueError("Unavailable guidance cannot contain recommendations or citations.")
            if self.reason in {"matched_topics", "partial_route"}:
                raise ValueError("Unavailable guidance has an inconsistent reason.")
        else:
            if not self.recommendations or not self.citations:
                raise ValueError("Available guidance requires cited recommendations.")
            expected_reason = "matched_topics" if self.status == "available" else "partial_route"
            if self.reason != expected_reason:
                raise ValueError("Inconsistent guidance status and reason.")
            if self.status == "partial" and not self.unmapped_scam_types:
                raise ValueError("Partial guidance must identify unmapped scam types.")
            if self.status == "available" and self.unmapped_scam_types:
                raise ValueError("Available guidance cannot conceal unmapped scam types.")
        return self
