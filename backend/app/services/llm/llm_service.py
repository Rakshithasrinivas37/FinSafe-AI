import os

import httpx
from dotenv import load_dotenv

from backend.app.guardrails.payload_guardrail import (
    PayloadGuardrailError,
    validate_llm_payload,
)
from backend.app.schemas.llm_evidence import LLMEvidence
from backend.app.schemas.llm_response import LLMStructuredResponse
from backend.app.schemas.risk import RiskAssessment
from backend.app.services.llm.evidence_validator import (
    EvidenceValidationError,
)
from backend.app.services.llm.explanation_renderer import (
    render_structured_explanation,
)
from backend.app.services.llm.prompts import (
    EVIDENCE_SYSTEM_PROMPT,
    EVIDENCE_USER_PROMPT_TEMPLATE,
)
from backend.app.services.llm.retry_service import (
    execute_with_retry,
)

load_dotenv()

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
REQUEST_TIMEOUT = 30.0

class LLMServiceError(Exception):
    """Raised when the LLM service cannot generate an explanation."""


def build_detection_context(
    evidence_items: list[LLMEvidence],
    risk_assessment: RiskAssessment,
    *,
    has_urls: bool,
) -> dict:
    """Build privacy-minimized detection context."""

    categories = {
        item.category
        for item in evidence_items
    }

    limitations = [
        "Detected indicators do not prove fraud.",
        "Absence of indicators does not guarantee safety.",
    ]

    if has_urls:
        limitations.append(
            "No remote website inspection was performed."
        )

    if "url_shortener" in categories:
        limitations.append(
            "The shortened URL destination has not been verified."
        )

    if "unrecognized_public_suffix" in categories:
        limitations.append(
            "Some domain information could not be established."
        )

    if categories.intersection({
        "invalid_hostname",
        "url_parsing_failure",
    }):
        limitations.append(
            "Analysis of one or more URLs was incomplete."
        )

    return {
        "risk_level": risk_assessment.risk_level,
        "indicators": [
            item.model_dump(exclude_none=True)
            for item in evidence_items
        ],
        "analysis_limitations": limitations,
    }



def generate_structured_explanation(
    evidence_items: list[LLMEvidence],
    risk_assessment: RiskAssessment,
    *,
    has_urls: bool,
) -> str:
    """Generate an explanation from prepared evidence."""

    api_key = os.getenv("GROQ_API_KEY")
    model = "openai/gpt-oss-120b"

    if not api_key:
        raise LLMServiceError(
            "GROQ_API_KEY is missing."
        )

    detection_context = build_detection_context(
    evidence_items,
    risk_assessment,
    has_urls=has_urls,
    )

    try:
        validated_payload = validate_llm_payload(
            detection_context
        )

    except PayloadGuardrailError as exc:
        raise LLMServiceError(
            "Outbound payload rejected by security guardrail."
        ) from exc

    user_prompt = EVIDENCE_USER_PROMPT_TEMPLATE.format(
        detection_results=validated_payload,
    )

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": EVIDENCE_SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],
        "temperature": 0.2,
        "max_tokens": 2000,
        "top_p": 0.9,
        "response_format": {
            "type": "json_object",
        },
    }

    try:
        response = execute_with_retry(
            lambda: httpx.post(
                GROQ_API_URL,
                headers=headers,
                json=payload,
                timeout=REQUEST_TIMEOUT,
            )
        )

        response_data = response.json()

        if not isinstance(response_data, dict):
            raise LLMServiceError(
                "Invalid provider response structure."
            )

        choices = response_data.get("choices")

        if not isinstance(choices, list) or not choices:
            raise LLMServiceError(
                "The LLM provider returned no choices."
            )

        choice = choices[0]

        if not isinstance(choice, dict):
            raise LLMServiceError(
                "Invalid choice structure."
            )

        if choice.get("finish_reason") != "stop":
            raise LLMServiceError(
                "The LLM response did not complete normally."
            )

        message = choice.get("message")

        if not isinstance(message, dict):
            raise LLMServiceError(
                "Invalid message structure."
            )

        content = message.get("content")

        if not isinstance(content, str) or not content.strip():
            raise LLMServiceError(
                "The LLM returned empty content."
            )

        structured_response = (
            LLMStructuredResponse.model_validate_json(
                content
            )
        )

        return render_structured_explanation(
            structured_response,
            evidence_items,
            risk_assessment,
        )

    except httpx.TimeoutException as exc:
        raise LLMServiceError(
            "The LLM request timed out."
        ) from exc

    except httpx.HTTPStatusError as exc:
        status_code = exc.response.status_code
        raise LLMServiceError(
            f"The LLM provider returned HTTP {status_code}."
        ) from exc

    except httpx.RequestError as exc:
        raise LLMServiceError(
            "Unable to connect to the LLM provider."
        ) from exc

    except EvidenceValidationError as exc:
        raise LLMServiceError(
            "The LLM returned invalid evidence references."
        ) from exc

    except ValueError as exc:
        raise LLMServiceError(
            "The LLM returned an invalid structured response."
        ) from exc
