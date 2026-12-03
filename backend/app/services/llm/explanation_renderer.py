
import re

from backend.app.schemas.llm_evidence import LLMEvidence
from backend.app.schemas.llm_response import LLMStructuredResponse
from backend.app.schemas.risk import RiskAssessment
from backend.app.services.llm.evidence_validator import (
    validate_evidence_references,
)

MARKDOWN_PATTERN = re.compile(
    r"([\\`*_{}\[\]()#+\-.!|>~<&])"
)


def escape_markdown(value: str) -> str:
    """Render generated content as plain Markdown text."""

    normalized = " ".join(value.split())

    return MARKDOWN_PATTERN.sub(
        r"\\\1",
        normalized,
    )


def render_structured_explanation(
    response: LLMStructuredResponse,
    evidence_items: list[LLMEvidence],
    risk_assessment: RiskAssessment,
) -> str:
    """Render validated evidence and generated explanations."""

    validate_evidence_references(
        response,
        evidence_items,
    )

    explanations = {
        item.evidence_id: item.explanation
        for item in response.indicator_explanations
    }

    sections = [
        (
            "## Risk assessment\n\n"
            f"**Risk level:** "
            f"{risk_assessment.risk_level.title()}"
        ),
        (
            "## Summary\n\n"
            f"{escape_markdown(response.summary)}"
        ),
    ]

    if evidence_items:
        indicator_section = [
            "## Detected warning signs"
        ]

        for evidence in evidence_items:
            category = escape_markdown(
                evidence.category.replace("_", " ").title()
            )

            if evidence.source == "url":
                source = f"URL {evidence.url_index}"
            else:
                source = "Message text"

            explanation = explanations[
                evidence.evidence_id
            ]

            indicator_section.append(
                f"### {category}\n\n"
                f"**Source:** {source}\n\n"
                f"**Evidence:** "
                f"{escape_markdown(evidence.evidence)}\n\n"
                f"{escape_markdown(explanation)}"
            )

        sections.append(
            "\n\n".join(indicator_section)
        )

    if response.recommended_actions:
        actions = "\n".join(
            f"{index}. {escape_markdown(action)}"
            for index, action in enumerate(
                response.recommended_actions,
                start=1,
            )
        )

        sections.append(
            f"## Recommended actions\n\n{actions}"
        )

    sections.append(
        "## Important limitations\n\n"
        f"{escape_markdown(risk_assessment.explanation)}\n\n"
        f"{escape_markdown(response.limitations)}"
    )

    return "\n\n".join(sections)
