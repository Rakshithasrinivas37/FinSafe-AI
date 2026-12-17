
import json
from hashlib import sha256
from unittest.mock import patch

import pytest

from backend.app.guardrails.reference_payload_guardrail import (
    prepare_reference_payload,
)
from backend.app.services.llm.classification_prompts import (
    get_prompt_sha256,
)
from backend.app.services.llm.few_shot_classification_prompts import (
    FEW_SHOT_EXAMPLES,
    SYSTEM_PROMPT_FEW_SHOT_REFERENCE,
    get_few_shot_prompt_sha256,
)
from backend.app.services.llm.reference_classification_prompts import (
    SYSTEM_PROMPT_REFERENCE,
    get_reference_prompt_sha256,
)
from backend.app.services.reference_classification_policy import (
    validate_reference_classification,
)
from backend.app.services.reference_classification_service import (
    classify_reference_message,
)


@pytest.mark.parametrize("example", FEW_SHOT_EXAMPLES)
def test_example_validation(example):
    message = example["input"]["message"]

    result = validate_reference_classification(
        json.dumps(example["output"]),
        screened_message=message,
    )

    assert result.classification == (
        example["output"]["classification"]
    )

    assert result.risk_level == (
        example["output"]["risk_level"]
    )


@pytest.mark.parametrize("example", FEW_SHOT_EXAMPLES)
def test_example_evidence_alignment(example):
    message = example["input"]["message"]
    candidates = example["input"]["evidence_candidates"]

    for candidate in candidates:
        assert (
            message[candidate["start"]:candidate["end"]]
            == candidate["text"]
        )

    available_ids = {
        candidate["id"] for candidate in candidates
    }

    for item in example["output"]["indicators"]:
        assert set(item["evidence_ids"]) <= available_ids


def test_example_distribution():
    labels = [
        example["output"]["classification"]
        for example in FEW_SHOT_EXAMPLES
    ]

    assert labels.count("potentially_legitimate") == 4
    assert labels.count("likely_scam") == 4
    assert labels.count("uncertain") == 1


def test_example_messages_are_unique():
    messages = [
        example["input"]["message"]
        for example in FEW_SHOT_EXAMPLES
    ]

    assert len(messages) == len(set(messages))


def test_few_shot_preserves_reference_prompt():
    assert SYSTEM_PROMPT_FEW_SHOT_REFERENCE.startswith(
        SYSTEM_PROMPT_REFERENCE
    )


def test_few_shot_hash():
    expected = sha256(
        SYSTEM_PROMPT_FEW_SHOT_REFERENCE.encode("utf-8")
    ).hexdigest()

    assert get_few_shot_prompt_sha256() == expected

    assert expected != get_reference_prompt_sha256()


def test_original_prompt_hashes_unchanged():
    assert get_prompt_sha256("v1") == (
        "d1ba99a2a304f9902030c4cf8a8f4124b"
        "c8c1ba66f768d44780b8a2c64e26d79"
    )

    assert get_prompt_sha256("v2") == (
        "aecfe009bef2b54e35c2c7678dfc058ac"
        "914e6e5fab4f2ea31b55b766c8acb4c"
    )

    assert get_reference_prompt_sha256() == (
        "e8fab0c607dae5a19fbc9192cd565467d"
        "3acbe2ed86e89643a8cda2b9decef74"
    )


@pytest.mark.parametrize(
    "version",
    ["v2_reference", "v3_few_shot_reference"],
)
def test_offline_classification(version):
    message = "Your payment has been processed."

    _, payload = prepare_reference_payload(message)

    approved_hash = sha256(
        payload.encode("utf-8")
    ).hexdigest()

    with patch(
        "backend.app.services."
        "reference_classification_service.httpx.post"
    ) as provider:
        result = classify_reference_message(
            message,
            detector=None,
            allow_external=False,
            prompt_version=version,
            approved_payload_sha256=approved_hash,
            enable_prompt_injection_detection=False,
        )

    assert result.status == "external_disabled"
    assert result.injection_status == "SKIPPED"
    assert result.attempts == 0
    provider.assert_not_called()


@pytest.mark.parametrize(
    "approved_hash",
    [None, "", "incorrect_hash"],
)
def test_invalid_payload_approval(approved_hash):
    with patch(
        "backend.app.services."
        "reference_classification_service.httpx.post"
    ) as provider:
        result = classify_reference_message(
            "Your payment has been processed.",
            detector=None,
            allow_external=True,
            prompt_version="v3_few_shot_reference",
            approved_payload_sha256=approved_hash,
            enable_prompt_injection_detection=False,
        )

    assert result.status == "approval_mismatch"
    assert result.attempts == 0
    provider.assert_not_called()


def test_injection_guardrail_remains_enabled_by_default():
    with patch(
        "backend.app.services."
        "reference_classification_service.httpx.post"
    ) as provider:
        result = classify_reference_message(
            "Your payment has been processed.",
            detector=None,
            allow_external=True,
            prompt_version="v3_few_shot_reference",
        )

    assert result.status == "guardrail_failure"
    assert result.attempts == 0
    provider.assert_not_called()


def test_unsupported_prompt_version():
    with pytest.raises(
        ValueError,
        match="Unsupported reference prompt version",
    ):
        classify_reference_message(
            "Test message.",
            detector=None,
            prompt_version="unsupported",
        )
