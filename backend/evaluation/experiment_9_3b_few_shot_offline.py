import hashlib
import json
import os
from collections import Counter
from unittest.mock import patch

from backend.evaluation import experiment_9_2e_live_comparison as baseline

EXPECTED_PROMPT_SHA256 = (
    "2bfcb9dd86e5a23f935c42774f4b065f"
    "33f060b2ab6ac85683b1b0acbb639915"
)

PROMPT_VERSION = "v3_few_shot_reference"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    require(
        os.environ.get("HF_HUB_OFFLINE") == "1",
        "Hugging Face offline mode required.",
    )

    require(
        os.environ.get("TRANSFORMERS_OFFLINE") == "1",
        "Transformers offline mode required.",
    )

    with (
        patch(
            "socket.socket.connect",
            side_effect=RuntimeError("Network access prohibited"),
        ) as connect,
        patch(
            "socket.socket.connect_ex",
            side_effect=RuntimeError("Network access prohibited"),
        ) as connect_ex,
        patch(
            "socket.socket.sendto",
            side_effect=RuntimeError("Network access prohibited"),
        ) as sendto,
        patch(
            "socket.getaddrinfo",
            side_effect=RuntimeError("DNS access prohibited"),
        ) as dns,
        patch(
            "httpx.post",
            side_effect=RuntimeError("External API access prohibited"),
        ) as provider,
    ):
        from backend.app.guardrails.reference_payload_guardrail import (
            prepare_reference_payload,
        )
        from backend.app.services.llm.few_shot_classification_prompts import (
            FEW_SHOT_EXAMPLES,
            get_few_shot_prompt_sha256,
        )
        from backend.app.services.reference_classification_service import (
            classify_reference_message,
        )

        records = baseline.preflight()

        require(len(records) == 28, "Unexpected sample size.")

        require(
            get_few_shot_prompt_sha256() == EXPECTED_PROMPT_SHA256,
            "Few-shot prompt integrity check failed.",
        )

        require(
            len(FEW_SHOT_EXAMPLES) == 9,
            "Unexpected number of examples.",
        )

        statuses = Counter()
        sources = Counter()
        reference_labels = Counter()
        record_ids = set()

        for record in records:
            (
                record_id,
                source,
                _publisher_label,
                message,
                review,
                approved_hash,
                reasons,
            ) = record

            require(
                record_id not in record_ids,
                "Duplicate record ID.",
            )
            record_ids.add(record_id)

            require(not reasons, f"{record_id}: exclusion reasons found.")

            _, payload = prepare_reference_payload(message)

            actual_hash = hashlib.sha256(
                payload.encode("utf-8")
            ).hexdigest()

            require(
                actual_hash == approved_hash,
                f"{record_id}: payload integrity failure.",
            )

            result = classify_reference_message(
                message,
                detector=None,
                allow_external=False,
                prompt_version=PROMPT_VERSION,
                approved_payload_sha256=approved_hash,
                enable_prompt_injection_detection=False,
            )

            require(
                result.status == "external_disabled",
                f"{record_id}: unexpected offline status.",
            )

            require(
                result.injection_status == "SKIPPED",
                f"{record_id}: unexpected injection status.",
            )

            require(
                result.attempts == 0,
                f"{record_id}: unexpected provider attempt.",
            )

            statuses[result.status] += 1
            sources[source] += 1
            reference_labels[review["reference_label"]] += 1

            print(f"{record_id}: PASS")

        network_attempts = sum(
            mock.call_count
            for mock in (connect, connect_ex, sendto, dns)
        )

        require(network_attempts == 0, "Network access attempted.")
        require(provider.call_count == 0, "Provider access attempted.")

        require(
            dict(reference_labels)
            == {
                "FLAGGED": 5,
                "NOT_FLAGGED": 21,
                "UNCERTAIN": 2,
            },
            "Reference distribution changed.",
        )

        baseline.verify_hashes()

        summary = {
            "experiment": "9.3B",
            "prompt_version": PROMPT_VERSION,
            "prompt_sha256": EXPECTED_PROMPT_SHA256,
            "few_shot_examples": len(FEW_SHOT_EXAMPLES),
            "records": len(records),
            "sources": dict(sources),
            "reference_labels": dict(reference_labels),
            "statuses": dict(statuses),
            "payload_integrity": "PASS",
            "external_api_attempts": provider.call_count,
            "network_attempts": network_attempts,
            "prompt_injection_detection_enabled": False,
            "live_evaluation_approved": False,
            "production_approved": False,
            "status": "PASS",
        }

        print("\n" + "=" * 65)
        print("EXPERIMENT 9.3B — FEW-SHOT OFFLINE VERIFICATION")
        print("=" * 65)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()