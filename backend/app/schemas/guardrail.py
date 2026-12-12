from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator

from backend.app.schemas.prompt_injection import PromptInjectionStatus

GuardrailDecisionReason = Literal[
    "no_injection_detected",
    "prompt_injection_detected",
    "prompt_injection_status_unknown",
]


class GuardrailDecision(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
    )

    prompt_injection_status: PromptInjectionStatus
    allow_external_llm: bool = False
    reason: GuardrailDecisionReason

    @model_validator(mode="after")
    def validate_decision(self) -> Self:
        expected_reasons = {
            "SAFE": "no_injection_detected",
            "INJECTION": "prompt_injection_detected",
            "UNKNOWN": "prompt_injection_status_unknown",
        }

        expected_permission = (
            self.prompt_injection_status == "SAFE"
        )

        if self.allow_external_llm != expected_permission:
            raise ValueError(
                "External LLM permission is inconsistent "
                "with prompt injection status."
            )

        if self.reason != expected_reasons[self.prompt_injection_status]:
            raise ValueError(
                "Decision reason is inconsistent "
                "with prompt injection status."
            )

        return self