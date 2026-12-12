import json

from pydantic import ValidationError

from backend.app.schemas.llm_payload import LLMPayload
from backend.app.services.llm.evidence_descriptions import (
    TEXT_EVIDENCE_DESCRIPTIONS,
    URL_EVIDENCE_DESCRIPTIONS,
)

MAX_PAYLOAD_BYTES = 32 * 1024

ALLOWED_LIMITATIONS = frozenset({
    "Detected indicators do not prove fraud.",
    "Absence of indicators does not guarantee safety.",
    "No remote website inspection was performed.",
    "The shortened URL destination has not been verified.",
    "Some domain information could not be established.",
    "Analysis of one or more URLs was incomplete.",
})

REQUIRED_LIMITATIONS = frozenset({
    "Detected indicators do not prove fraud.",
    "Absence of indicators does not guarantee safety.",
})


class PayloadGuardrailError(Exception):
    """Raised when an outbound LLM payload is unsafe."""


def validate_llm_payload(
    payload: dict,
) -> str:
    """Validate and serialize an approved outbound LLM payload."""

    # Step 1: Strict structural validation.
    try:
        validated = LLMPayload.model_validate(payload)

    except ValidationError:
        raise PayloadGuardrailError(
            "Invalid outbound payload structure."
        ) from None

    # Step 2: Validate evidence categories and descriptions.
    for index, item in enumerate(
        validated.indicators,
        start=1,
    ):
        if item.evidence_id != f"E{index:03d}":
            raise PayloadGuardrailError(
                "Invalid evidence ID sequence."
            )

        descriptions = (
            TEXT_EVIDENCE_DESCRIPTIONS
            if item.source == "text"
            else URL_EVIDENCE_DESCRIPTIONS
        )

        expected_description = descriptions.get(
            item.category
        )

        if expected_description is None:
            raise PayloadGuardrailError(
                "Unsupported evidence category."
            )

        if item.evidence != expected_description:
            raise PayloadGuardrailError(
                "Unapproved evidence description."
            )

    # Step 3: Validate analysis limitations.
    limitations = set(
        validated.analysis_limitations
    )

    if not limitations.issubset(ALLOWED_LIMITATIONS):
        raise PayloadGuardrailError(
            "Unapproved analysis limitation."
        )

    if not REQUIRED_LIMITATIONS.issubset(limitations):
        raise PayloadGuardrailError(
            "Required analysis limitations are missing."
        )

    if len(limitations) != len(
        validated.analysis_limitations
    ):
        raise PayloadGuardrailError(
            "Duplicate analysis limitations."
        )

    # Step 4: Serialize only validated fields.
    serialized = json.dumps(
        validated.model_dump(
            mode="json",
            exclude_none=True,
        ),
        indent=2,
        ensure_ascii=True,
        allow_nan=False,
    )

    # Step 5: Enforce outbound payload size.
    if len(serialized.encode("utf-8")) > MAX_PAYLOAD_BYTES:
        raise PayloadGuardrailError(
            "Outbound payload exceeds the size limit."
        )

    return serialized