"""Strict contracts for the versioned human content approval manifest."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, StringConstraints

from backend.app.schemas.atomic_guidance import ActionID
from backend.app.schemas.generated_guidance import ActionText, EvidenceText, SourceID

SHA256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
NonEmpty = Annotated[str, StringConstraints(min_length=1, pattern=r"\S")]
ReviewStatus = Literal["approved", "rejected", "needs_revision", "pending"]


class FrozenApprovalModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class ApprovalReview(FrozenApprovalModel):
    reviewer: NonEmpty
    reviewed_on: Annotated[str, StringConstraints(pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")]
    timezone: Literal["Asia/Singapore"]
    method: Literal["human_review_user_submitted"]
    source_review_confirmed: Literal[True]
    source_review_confirmation_provenance: Literal["reviewer_self_attestation"]
    reviewer_comments: str | None
    scope: NonEmpty


class ApprovalSource(FrozenApprovalModel):
    source_id: SourceID
    title: NonEmpty
    publisher: NonEmpty
    url: Annotated[str, StringConstraints(pattern=r"^https://\S+$")]
    source_sha256: SHA256
    content_kind: Literal["curated_paraphrase"]


class ActionApproval(FrozenApprovalModel):
    action_id: ActionID
    source_id: SourceID
    source_sha256: SHA256
    canonical_action: ActionText
    evidence_quote: EvidenceText
    action_binding_sha256: SHA256
    review_status: ReviewStatus


class ApprovalSummary(FrozenApprovalModel):
    reviewed_actions: int
    approved_actions: int
    rejected_actions: int
    needs_revision_actions: int
    pending_actions: int
    # Content approval is not overall application deployment approval.
    production_approved: Literal[False]


class AtomicApprovalManifest(FrozenApprovalModel):
    manifest_id: Literal["finsafe_atomic_action_approval_v1"]
    manifest_version: Literal[1]
    catalog_version: Literal["atomic_action_catalog_v1"]
    jurisdiction: Literal["Singapore"]
    catalog_binding_sha256: SHA256
    v3_canonical_sha256: SHA256
    nli_evaluation_canonical_sha256: SHA256
    review: ApprovalReview
    sources: tuple[ApprovalSource, ...]
    actions: tuple[ActionApproval, ...]
    summary: ApprovalSummary
