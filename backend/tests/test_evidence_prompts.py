
import json
from string import Formatter

from backend.app.services.llm.prompts import (
    EVIDENCE_SYSTEM_PROMPT,
    EVIDENCE_USER_PROMPT_TEMPLATE,
)


def test_system_prompt_is_not_empty():
    assert EVIDENCE_SYSTEM_PROMPT.strip()


def test_user_prompt_is_not_empty():
    assert EVIDENCE_USER_PROMPT_TEMPLATE.strip()


def test_user_prompt_placeholder():
    placeholders = {
        field_name
        for _, field_name, _, _ in Formatter().parse(
            EVIDENCE_USER_PROMPT_TEMPLATE
        )
        if field_name is not None
    }

    assert placeholders == {"detection_results"}


def test_user_prompt_formatting():
    detection_results = {
        "risk_level": "medium",
        "indicators": [
            {
                "evidence_id": "E001",
                "source": "url",
                "category": "url_shortener",
                "evidence": "Known URL shortening service",
                "url_index": 1,
            }
        ],
        "analysis_limitations": [
            "The final destination has not been verified."
        ],
    }

    serialized = json.dumps(
        detection_results,
        indent=2,
    )

    prompt = EVIDENCE_USER_PROMPT_TEMPLATE.format(
        detection_results=serialized,
    )

    assert serialized in prompt
    assert "{detection_results}" not in prompt


def test_prompt_without_indicators():
    detection_results = {
        "risk_level": "low",
        "indicators": [],
        "analysis_limitations": [],
    }

    serialized = json.dumps(detection_results)

    prompt = EVIDENCE_USER_PROMPT_TEMPLATE.format(
        detection_results=serialized,
    )

    assert serialized in prompt
