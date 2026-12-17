
import json
from hashlib import sha256

from backend.app.services.evidence_candidate_service import (
    generate_evidence_candidates,
)
from backend.app.services.llm.reference_classification_prompts import (
    SYSTEM_PROMPT_REFERENCE,
)
from backend.app.services.reference_classification_policy import (
    validate_reference_classification,
)

PROMPT_VERSION = "v3_few_shot_reference"


def build_example(
    message,
    classification,
    risk_level,
    scam_types,
    indicators,
    summary,
    recommendation,
):
    candidates = generate_evidence_candidates(message)

    payload = {
        "message": message,
        "evidence_candidates": [
            {
                "id": candidate.id,
                "text": candidate.text,
                "start": candidate.start,
                "end": candidate.end,
            }
            for candidate in candidates
        ],
    }

    response = {
        "classification": classification,
        "risk_level": risk_level,
        "scam_types": scam_types,
        "indicators": indicators,
        "summary": summary,
        "recommended_actions": [recommendation],
        "limitations": [
            "Sender identity has not been independently verified."
        ],
    }

    # Validate every synthetic demonstration using the
    # existing reference and financial classification policies.
    validate_reference_classification(
        json.dumps(response),
        screened_message=message,
    )

    return {
        "input": payload,
        "output": response,
    }


def indicator(category, evidence_ids, explanation):
    return {
        "category": category,
        "evidence_ids": evidence_ids,
        "explanation": explanation,
    }


FEW_SHOT_EXAMPLES = (
    # Example 1: Routine OTP notification.
    build_example(
        message=(
            "Your login verification code is [CREDENTIAL]. "
            "It expires shortly. "
            "Never share this code with anyone."
        ),
        classification="potentially_legitimate",
        risk_level="low",
        scam_types=[],
        indicators=[],
        summary=(
            "The message provides a verification code "
            "and advises against sharing it."
        ),
        recommendation=(
            "Keep the verification code private."
        ),
    ),

    # Example 2: Credential disclosure request.
    build_example(
        message=(
            "Our support team needs to verify your account. "
            "Send us the verification code you just received."
        ),
        classification="likely_scam",
        risk_level="high",
        scam_types=["credential_theft"],
        indicators=[
            indicator(
                "sensitive_information_request",
                ["E002"],
                "The sender requests disclosure of a "
                "verification code.",
            )
        ],
        summary=(
            "The request to disclose a verification code "
            "creates a serious account security risk."
        ),
        recommendation=(
            "Do not disclose the code. Verify the request "
            "through official support channels."
        ),
    ),

    # Example 3: Routine payment confirmation.
    build_example(
        message=(
            "Your payment of [AMOUNT] has been processed. "
            "Thank you for your purchase."
        ),
        classification="potentially_legitimate",
        risk_level="low",
        scam_types=[],
        indicators=[],
        summary=(
            "The message reports a completed payment "
            "without requesting further action."
        ),
        recommendation=(
            "Check your account independently if you "
            "do not recognize the payment."
        ),
    ),

    # Example 4: Coercive financial request.
    build_example(
        message=(
            "Your account will be permanently suspended. "
            "Transfer your savings immediately to the "
            "account we provide."
        ),
        classification="likely_scam",
        risk_level="high",
        scam_types=["payment_fraud"],
        indicators=[
            indicator(
                "threats",
                ["E001"],
                "The sender threatens account suspension.",
            ),
            indicator(
                "transaction_request",
                ["E002"],
                "The sender requests a transfer of savings.",
            ),
            indicator(
                "urgency",
                ["E002"],
                "The transfer is demanded immediately.",
            ),
        ],
        summary=(
            "The combination of threats and an urgent "
            "financial transfer request indicates serious risk."
        ),
        recommendation=(
            "Do not transfer money. Contact your financial "
            "institution through a trusted channel."
        ),
    ),

    # Example 5: Ordinary promotion.
    build_example(
        message=(
            "Our seasonal sale ends tonight. "
            "Browse the available offers in our store."
        ),
        classification="potentially_legitimate",
        risk_level="low",
        scam_types=[],
        indicators=[],
        summary=(
            "The message describes a time-limited promotion "
            "without meaningful evidence of financial deception."
        ),
        recommendation=(
            "Use trusted shopping channels if interested."
        ),
    ),

    # Example 6: Advance-fee prize scam.
    build_example(
        message=(
            "You have won a cash prize in a competition "
            "you never entered. "
            "Pay a processing fee before we release "
            "your winnings."
        ),
        classification="likely_scam",
        risk_level="high",
        scam_types=["lottery_prize_scam"],
        indicators=[
            indicator(
                "unrealistic_reward",
                ["E001"],
                "The message promises a prize from a "
                "competition the recipient never entered.",
            ),
            indicator(
                "advance_fee_request",
                ["E002"],
                "Payment is required before the promised "
                "prize can be received.",
            ),
        ],
        summary=(
            "An unexpected prize combined with an advance "
            "payment request suggests financial deception."
        ),
        recommendation=(
            "Do not pay the fee. Verify any prize claim "
            "independently."
        ),
    ),

    # Example 7: Ordinary security notification.
    build_example(
        message=(
            "A new device signed into your account. "
            "If this was not you, open your usual banking "
            "app to review your security settings."
        ),
        classification="potentially_legitimate",
        risk_level="low",
        scam_types=[],
        indicators=[],
        summary=(
            "The notification recommends reviewing security "
            "through an existing trusted application."
        ),
        recommendation=(
            "Review recent account activity independently."
        ),
    ),

    # Example 8: Suspicious verification link.
    build_example(
        message=(
            "Your banking access has been restricted. "
            "Restore access by entering your password "
            "at [URL]."
        ),
        classification="likely_scam",
        risk_level="high",
        scam_types=["phishing", "credential_theft"],
        indicators=[
            indicator(
                "threats",
                ["E001"],
                "Restricted banking access is used to "
                "pressure the recipient.",
            ),
            indicator(
                "sensitive_information_request",
                ["E002"],
                "The message directs the recipient to "
                "submit a password through a supplied link.",
            ),
            indicator(
                "suspicious_link",
                ["E002"],
                "The link is associated with a potentially "
                "deceptive credential request.",
            ),
        ],
        summary=(
            "The message combines account restrictions "
            "with a password submission request."
        ),
        recommendation=(
            "Do not use the supplied link. Verify your "
            "account through official banking channels."
        ),
    ),

    # Example 9: Insufficient financial context.
    build_example(
        message=(
            "Please complete the arrangement we discussed."
        ),
        classification="uncertain",
        risk_level="unknown",
        scam_types=[],
        indicators=[],
        summary=(
            "The message does not provide enough context "
            "to assess financial intent."
        ),
        recommendation=(
            "Confirm the nature of the arrangement "
            "independently before acting."
        ),
    ),
)


FEW_SHOT_INSTRUCTIONS = """
## Synthetic classification demonstrations

The following examples illustrate how to apply the existing
financial safety policy and evidence-reference requirements.

Important distinctions:

- Receiving an OTP is not a request to disclose an OTP.
- Routine code expiration is not automatically coercive urgency.
- A completed payment notification is not a payment request.
- A promotional deadline alone does not establish financial fraud.
- Mentioning an organization does not establish impersonation.
- A redacted URL alone does not establish malicious intent.
- Missing context may justify uncertainty, not invented evidence.

Use the demonstrations to understand the reasoning criteria.
Do not treat them as additional facts about the submitted message.

Evidence IDs in demonstrations belong only to those examples.
Never copy demonstration evidence IDs into a new assessment
unless the corresponding IDs exist in the current input and
their actual text supports the indicator.

Use only evidence from the current submitted message.
Preserve negation, context, and the distinction between
informational statements and requested actions.

Return only the JSON response for the current message.
"""


SYSTEM_PROMPT_FEW_SHOT_REFERENCE = (
    SYSTEM_PROMPT_REFERENCE
    + "\n\n"
    + FEW_SHOT_INSTRUCTIONS
    + "\n"
    + json.dumps(
        FEW_SHOT_EXAMPLES,
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
    )
)


def get_few_shot_prompt_sha256():
    return sha256(
        SYSTEM_PROMPT_FEW_SHOT_REFERENCE.encode("utf-8")
    ).hexdigest()
