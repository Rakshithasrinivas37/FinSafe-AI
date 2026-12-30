import logging
import os
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter

import httpx
from dotenv import load_dotenv
from pydantic import ValidationError

from backend.app.guardrails.policy import evaluate_guardrail_policy
from backend.app.guardrails.reference_payload_guardrail import (
    prepare_reference_payload,
)
from backend.app.schemas.financial_classification import FinancialClassification
from backend.app.schemas.prompt_injection import PromptInjectionResult
from backend.app.services.financial_classification_policy import (
    ClassificationPolicyError,
    unavailable_assessment,
)
from backend.app.services.llm.few_shot_classification_prompts import (
    SYSTEM_PROMPT_FEW_SHOT_REFERENCE,
)
from backend.app.services.llm.multilabel_classification_prompts import (
    SYSTEM_PROMPT_MULTILABEL_REFERENCE,
)
from backend.app.services.llm.reference_classification_prompts import (
    SYSTEM_PROMPT_REFERENCE,
)
from backend.app.services.llm.retry_service import execute_with_retry
from backend.app.services.reference_classification_policy import (
    ReferenceClassificationError,
    validate_reference_classification,
)

MODEL = "openai/gpt-oss-120b"

SUPPORTED_MODELS = frozenset({
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
})

URL = "https://api.groq.com/openai/v1/chat/completions"

logger = logging.getLogger(__name__)

def log_detection_result(
    result: PromptInjectionResult,
    *,
    stage: str,
) -> None:
    logger.info(
        "Prompt injection assessment: "
        "stage=%s, status=%s, reason=%s, "
        "token_count=%s, latency_ms=%.2f",
        stage,
        result.status,
        result.reason,
        result.token_count,
        result.latency_ms,
    )

@dataclass(frozen=True)
class ClassificationRun:
    assessment: FinancialClassification
    status: str
    injection_status: str
    attempts: int
    latency_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    failure_reason: str | None = None
    validation_error_types: tuple[str, ...] = ()
    finish_reason: str | None = None
    http_status: int | None = None
    provider_latency_ms: float | None = None


def classify_reference_message(
    message: str,
    *,
    detector,
    allow_external: bool = False,
    prompt_version: str = "v2_reference",
    approved_payload_sha256: str | None = None,
    enable_prompt_injection_detection: bool = True,
    model: str = MODEL,
    external_processing_consent: bool = False,
    groq_api_key: str | None = None,
    use_environment_key: bool = True,
) -> ClassificationRun:
    """Perform reference-based financial classification."""

    if not isinstance(model, str) or model not in SUPPORTED_MODELS:
        raise ValueError("Unsupported classification model.")

    if prompt_version == "v2_reference":
        system_prompt = SYSTEM_PROMPT_REFERENCE

    elif prompt_version == "v3_few_shot_reference":
        system_prompt = SYSTEM_PROMPT_FEW_SHOT_REFERENCE

    elif prompt_version == "v4_multilabel_reference":
        system_prompt = SYSTEM_PROMPT_MULTILABEL_REFERENCE

    else:
        raise ValueError("Unsupported reference prompt version.")

    started = perf_counter()

    attempts = 0
    injection_status = 'NOT_RUN'

    prompt_tokens = completion_tokens = None
    finish_reason = http_status = provider_latency_ms = None

    def finish(status, assessment=None, *, reason=None, error_types=()):
        latency_ms = (perf_counter() - started) * 1000

        failure_reason = reason or (
            status if status != "completed" else None
        )

        logger.info(
            "Classification outcome: "
            "status=%s, injection_status=%s, "
            "attempts=%d, reason=%s, latency_ms=%.2f",
            status,
            injection_status,
            attempts,
            failure_reason,
            latency_ms,
        )

        return ClassificationRun(
            assessment=assessment or unavailable_assessment(),
            status=status,
            injection_status=injection_status,
            attempts=attempts,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            failure_reason=failure_reason,
            validation_error_types=error_types,
            finish_reason=finish_reason,
            http_status=http_status,
            provider_latency_ms=provider_latency_ms,
        )

    if not isinstance(message, str) or not message.strip() or len(message) > 2000:
        return finish('invalid_input')
    if not enable_prompt_injection_detection:
        injection_status = "SKIPPED"

        if external_processing_consent is True:
            return finish(
                "guardrail_required",
                reason="prompt_injection_detection_required",
            )

        if not approved_payload_sha256:
            return finish("approval_mismatch")
    else:
        try:
            result = PromptInjectionResult.model_validate(detector.detect(message).model_dump())
            log_detection_result(
                result,
                stage="original",
            )
            injection_status = result.status
            if not evaluate_guardrail_policy(result).allow_external_llm:
                return finish('blocked_injection')
        except Exception as exc:  # noqa: BLE001
            injection_status = "UNKNOWN"

            logger.warning(
                "Input security assessment failed: %s",
                type(exc).__name__,
            )

            return finish("guardrail_failure")
    try:
        screened, payload = prepare_reference_payload(message)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Privacy screening or transformed input "
            "assessment failed: %s",
            type(exc).__name__,
        )

        return finish("screening_failure")

    # Verify the exact payload whenever hash approval is supplied.
    if approved_payload_sha256 is not None:
        actual_payload_sha256 = sha256(
            payload.encode("utf-8")
        ).hexdigest()

        if actual_payload_sha256 != approved_payload_sha256:
            return finish("approval_mismatch")

    # External processing requires explicit authorization.
    if allow_external and (
        not approved_payload_sha256
        and external_processing_consent is not True
    ):
        return finish("approval_mismatch")

    if not allow_external:
        return finish("external_disabled")

    key = groq_api_key
    if key is None and use_environment_key:
        # Retained for direct, explicitly authorized evaluation callers only.
        load_dotenv()
        key = os.getenv("GROQ_API_KEY")
    if not key:
        return finish('missing_api_key')

    def request():
        nonlocal attempts
        attempts += 1

        return httpx.post(
            URL,
            headers={
                "Authorization": f"Bearer {key}",
            },
            json={
                "model": model,
                "messages": [
                    {
                        "role": "system",
                        "content": system_prompt,
                    },
                    {
                        "role": "user",
                        "content": payload,
                    },
                ],
                "temperature": 0.2,
                "max_tokens": 3000,
                "response_format": {
                    "type": "json_object",
                },
            },
            timeout=30.0,
            follow_redirects=False,
        )

    provider_started = perf_counter()
    try:
        response = execute_with_retry(request)
        if not response.is_success:
            response.raise_for_status()
    except Exception as exc:  # noqa: BLE001
        provider_latency_ms = (perf_counter() - provider_started) * 1000
        reason = 'provider_error'
        if isinstance(exc, httpx.HTTPStatusError):
            http_status = exc.response.status_code
            reason = 'rate_limit_exceeded' if http_status == 429 else 'provider_http_error'
        elif isinstance(exc, httpx.TimeoutException):
            reason = 'provider_timeout'
        elif isinstance(exc, httpx.RequestError):
            reason = 'provider_connection_failed'
        return finish('provider_failure', reason=reason)
    provider_latency_ms = (perf_counter() - provider_started) * 1000
    http_status = response.status_code
    try:
        if len(response.content) > 262144:
            return finish('invalid_response', reason='response_size_exceeded')
        data = response.json()
        if not isinstance(data, dict):
            return finish('invalid_response', reason='invalid_provider_structure')
        usage = data.get('usage')
        if isinstance(usage, dict):
            tokens = [usage.get(k) for k in ('prompt_tokens', 'completion_tokens')]
            prompt_tokens, completion_tokens = [v if type(v) is int and v >= 0 else None for v in tokens]
        choice = data['choices'][0]
        raw_finish = choice['finish_reason']
        finish_reason = raw_finish if raw_finish in ('stop', 'length', 'content_filter', 'tool_calls', 'function_call') else 'other'
        if raw_finish != 'stop':
            return finish('invalid_response', reason='incomplete_response')
        content = choice['message']['content']
        if content is None or isinstance(content, str) and not content.strip():
            return finish('invalid_response', reason='empty_response')
        if not isinstance(content, str):
            return finish('invalid_response', reason='invalid_provider_structure')
        assessment = validate_reference_classification(content, screened_message=screened)
    except ReferenceClassificationError:
        return finish(
            'invalid_response',
            reason='invalid_evidence_reference',
        )
    except ValidationError as exc:
        return finish(
            'invalid_response',
            reason='reference_schema_validation_failed',
            error_types=tuple(
                sorted({
                    item['type']
                    for item in exc.errors(
                        include_input=False,
                        include_context=False,
                        include_url=False,
                    )
                })
            ),
        )
    except ClassificationPolicyError as exc:
        return finish('invalid_response', reason=exc.reason, error_types=exc.error_types)
    except Exception:  # noqa: BLE001
        return finish('invalid_response', reason='invalid_provider_structure')
    return finish('completed', assessment)
