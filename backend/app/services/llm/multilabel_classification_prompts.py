"""Experimental V4: preserve V3 and add an explicit multi-label coverage check."""
from hashlib import sha256

from backend.app.services.llm.few_shot_classification_prompts import (
    SYSTEM_PROMPT_FEW_SHOT_REFERENCE,
)

PROMPT_VERSION = "v4_multilabel_reference"

MULTILABEL_INSTRUCTIONS = """

## Multi-label coverage check

Apply all existing financial safety, privacy, evidence-reference and output
schema requirements. Before returning the JSON, check each supported scam
type independently against the current message. Multiple types may describe
different aspects of the same scam. Do not stop at the most conspicuous
indicator or the first matching type.

- Preserve a specific supported scam type even when a broader payment or
  credential-related type also applies. For example, a purported hiring or
  paid-task scheme that demands an activation purchase can support
  job_task_scam; a separate deceptive credential request can also support
  phishing and credential_theft. A payment label alone must not erase the
  supported employment-related type.
- Distinguish the claimed scenario (employment, investment, impersonation,
  parcel delivery, etc.) from the mechanism (deceptive link, credential
  disclosure, payment request). Consider both, but include a type only when
  supported by the actual context, not by a keyword alone.
- A routine hiring notice, ordinary payment notification, or safety warning
  describing scams does not establish a scam type. Preserve negation and
  quoted or educational context. Do not add speculative overlapping labels
  just to increase the number of labels.
- Check the final scam_types list for omissions, duplicates, unsupported
  labels, and consistency with the classification and supporting indicators.
  Do not add explanations outside the existing JSON schema.

Use only the current screened message and its supplied evidence candidates.
The examples are instructions, not evidence about the current message.
Never reconstruct redacted data. Return exactly one schema-valid JSON object.
"""

SYSTEM_PROMPT_MULTILABEL_REFERENCE = (
    SYSTEM_PROMPT_FEW_SHOT_REFERENCE + MULTILABEL_INSTRUCTIONS
)


def get_multilabel_prompt_sha256() -> str:
    return sha256(SYSTEM_PROMPT_MULTILABEL_REFERENCE.encode("utf-8")).hexdigest()
