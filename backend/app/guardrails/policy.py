from backend.app.schemas.guardrail import GuardrailDecision
from backend.app.schemas.prompt_injection import PromptInjectionResult


def evaluate_guardrail_policy(
    detection_result: PromptInjectionResult,
) -> GuardrailDecision:
    """Determine whether external LLM execution is permitted."""

    if detection_result.status == "SAFE":
        return GuardrailDecision(
            prompt_injection_status="SAFE",
            allow_external_llm=True,
            reason="no_injection_detected",
        )

    if detection_result.status == "INJECTION":
        return GuardrailDecision(
            prompt_injection_status="INJECTION",
            allow_external_llm=False,
            reason="prompt_injection_detected",
        )

    return GuardrailDecision(
        prompt_injection_status="UNKNOWN",
        allow_external_llm=False,
        reason="prompt_injection_status_unknown",
    )