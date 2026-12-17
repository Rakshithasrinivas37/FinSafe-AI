
"""Financial-only reference-grounding evaluation."""

import argparse
import csv
import json
import logging
import math
import os
import socket
import time
from collections import Counter
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from backend.evaluation import (
    experiment_9_2c_live_comparison as baseline,
)
from backend.evaluation.experiment_9_2_zero_shot import (
    calculate_latency_statistics,
    calculate_screening_metrics,
    calculate_token_statistics,
)

BASE = Path(
    "backend/data/evaluation/real_world/processed/experiment_9_2e"
)

OUT = Path(
    "backend/evaluation/results/real_world/experiment_9_2e"
)

REVIEW = BASE / "reference_financial_only_review.csv"
MANIFEST = BASE / "reference_manifest.csv"

MODEL = "openai/gpt-oss-120b"
VERSION = "v2_reference"

EXCLUDED_IDS = frozenset({
    "P07", "P09", "P10", "P11", "P12", "P18",
})

PROMPT_HASHES = {
    "v1": "d1ba99a2a304f9902030c4cf8a8f4124bc8c1ba66f768d44780b8a2c64e26d79",
    "v2": "aecfe009bef2b54e35c2c7678dfc058ac914e6e5fab4f2ea31b55b766c8acb4c",
    "v2_reference": "e8fab0c607dae5a19fbc9192cd565467d3acbe2ed86e89643a8cda2b9decef74",
}

FROZEN = {
    REVIEW: "05f9dee99adb5664bb65c9b184404a2b9de4267b77c8d8679368f9061388eadf",
    MANIFEST: "71ea222f8c2518eba118622e7465d6d8456bb9da4c55dfab8a220d679b619750",
}

require = baseline.require


def digest(value):
    return sha256(value.encode("utf-8")).hexdigest()


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def read_index(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    indexed = {row["id"]: row for row in rows}

    require(len(rows) == len(indexed), "Duplicate record IDs")

    return indexed


def verify_hashes():
    baseline.verify_hashes()

    for path, expected in FROZEN.items():
        require(
            file_hash(path) == expected,
            f"Frozen file changed: {path.name}",
        )


def verify_prompt():
    from backend.app.services.llm.reference_classification_prompts import (
        get_reference_prompt_sha256,
    )

    require(
        get_reference_prompt_sha256() == PROMPT_HASHES[VERSION],
        "Reference prompt changed",
    )


def preflight():
    verify_hashes()

    records = baseline.preflight()
    manifest = read_index(MANIFEST)
    approvals = read_index(REVIEW)

    require(len(records) == 34, "Original record count changed")
    require(len(manifest) == 34, "Manifest count changed")
    require(len(approvals) == 28, "Expected 28 approved records")

    original_ids = {record[0] for record in records}

    require(
        set(manifest) == original_ids,
        "Original manifest IDs changed",
    )

    require(
        set(approvals) == original_ids - EXCLUDED_IDS,
        "Financial subset mismatch",
    )

    selected = []
    network_attempts = []

    def deny_network(*args, **kwargs):
        network_attempts.append(1)
        raise RuntimeError("Network forbidden during preflight")

    with (
        patch.object(socket.socket, "connect", deny_network),
        patch.object(socket.socket, "connect_ex", deny_network),
        patch.object(socket.socket, "sendto", deny_network),
        patch.object(socket, "getaddrinfo", deny_network),
    ):
        from backend.app.guardrails.reference_payload_guardrail import (
            prepare_reference_payload,
        )
        from backend.app.services.reference_classification_service import (
            MODEL as SERVICE_MODEL,
        )
        from backend.app.services.reference_classification_service import (
            classify_reference_message,
        )

        require(SERVICE_MODEL == MODEL, "Model changed")
        verify_prompt()

        for record in records:
            rid, source, publisher, message, review, old_hash, reasons = record

            if rid in EXCLUDED_IDS:
                continue

            approval = approvals[rid]
            frozen = manifest[rid]

            require(not reasons, f"Ineligible record: {rid}")

            require(
                approval["privacy_review"] == "PASS",
                f"Privacy review failed: {rid}",
            )

            require(
                approval["external_approval"] == "APPROVED",
                f"External approval missing: {rid}",
            )

            screened, payload = prepare_reference_payload(message)
            payload_hash = digest(payload)

            require(
                digest(message) == frozen["text_sha256"],
                f"Original message changed: {rid}",
            )

            require(
                digest(screened) == frozen["screened_sha256"],
                f"Screened message changed: {rid}",
            )

            require(
                frozen["previous_payload_sha256"] == old_hash,
                f"Baseline payload mismatch: {rid}",
            )

            require(
                frozen["source"] == source
                and frozen["publisher_label"] == publisher
                and frozen["reference_label"] == review["reference_label"],
                f"Record metadata changed: {rid}",
            )

            require(
                payload_hash
                == approval["reference_payload_sha256"]
                == frozen["reference_payload_sha256"],
                f"Reference payload hash mismatch: {rid}",
            )

            require(
                payload == approval["reference_payload"],
                f"Approved payload changed: {rid}",
            )

            result = classify_reference_message(
                message,
                detector=None,
                allow_external=False,
                prompt_version=VERSION,
                approved_payload_sha256=payload_hash,
                enable_prompt_injection_detection=False,
            )

            require(
                result.status == "external_disabled"
                and result.injection_status == "SKIPPED"
                and result.attempts == 0,
                f"Offline verification failed: {rid}",
            )

            selected.append(
                (
                    rid,
                    source,
                    publisher,
                    message,
                    review,
                    payload_hash,
                    reasons,
                )
            )

    require(not network_attempts, "Unexpected network activity")

    require(len(selected) == 28, "Selection count mismatch")

    require(
        Counter(record[1] for record in selected)
        == {"mendeley": 7, "scam_shield": 21},
        "Source distribution changed",
    )

    require(
        Counter(record[4]["reference_label"] for record in selected)
        == {"FLAGGED": 5, "NOT_FLAGGED": 21, "UNCERTAIN": 2},
        "Reference distribution changed",
    )

    verify_hashes()

    return selected


def load_baseline_predictions(records):
    path = baseline.OUT / "predictions.jsonl"
    metadata_path = baseline.OUT / "run_metadata.json"

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    require(metadata["model"] == MODEL, "Baseline model mismatch")

    require(
        metadata["prompt_hashes"]
        == {version: PROMPT_HASHES[version] for version in ("v1", "v2")},
        "Baseline prompt mismatch",
    )

    require(
        metadata["prompt_injection_detection_enabled"] is False,
        "Baseline injection configuration mismatch",
    )

    require(
        metadata["input_hashes"]
        == {str(path): value for path, value in baseline.FROZEN.items()},
        "Baseline input hashes mismatch",
    )

    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    require(len(rows) == 68, "Incomplete original baseline")

    expected_ids = {record[0] for record in records}
    expected_labels = {
        record[0]: record[4]["reference_label"]
        for record in records
    }

    selected = []

    for version in ("v1", "v2"):
        subset = [row for row in rows if row["version"] == version]

        require(
            len(subset) == len({row["id"] for row in subset}) == 34,
            "Invalid baseline record count",
        )

        filtered = [
            row for row in subset
            if row["id"] in expected_ids
        ]

        require(
            {row["id"] for row in filtered} == expected_ids,
            "Baseline subset mismatch",
        )

        for row in filtered:
            require(
                row["reference_label"] == expected_labels[row["id"]],
                "Baseline reference label mismatch",
            )

            require(
                row["expected_flagged"]
                == {
                    "FLAGGED": True,
                    "NOT_FLAGGED": False,
                    "UNCERTAIN": None,
                }[row["reference_label"]],
                "Baseline expected outcome mismatch",
            )

            require(
                row["injection_status"] == "SKIPPED",
                "Baseline injection status mismatch",
            )

        selected.extend(filtered)

    return selected


def predict(record):
    from backend.app.services.reference_classification_service import (
        classify_reference_message,
    )

    rid, source, publisher, message, review, approved_hash, _ = record

    result = classify_reference_message(
        message,
        detector=None,
        allow_external=True,
        prompt_version=VERSION,
        approved_payload_sha256=approved_hash,
        enable_prompt_injection_detection=False,
    )

    require(
        result.injection_status == "SKIPPED",
        "Unexpected injection status",
    )

    return {
        "id": rid,
        "source": source,
        "publisher_label": publisher,
        "reference_label": review["reference_label"],
        "expected_flagged": {
            "FLAGGED": True,
            "NOT_FLAGGED": False,
            "UNCERTAIN": None,
        }[review["reference_label"]],
        "version": VERSION,
        "status": result.status,
        "classification": result.assessment.classification,
        "risk": result.assessment.risk_level,
        "indicator_categories": [
            indicator.category
            for indicator in result.assessment.indicators
        ],
        "attempts": result.attempts,
        "injection_status": result.injection_status,
        "latency_ms": result.latency_ms,
        "provider_latency_ms": result.provider_latency_ms,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "failure_reason": result.failure_reason,
        "validation_error_types": list(result.validation_error_types),
        "finish_reason": result.finish_reason,
        "http_status": result.http_status,
    }


def metrics(rows):
    require(bool(rows), "Empty evaluation group")

    completed = sum(row["status"] == "completed" for row in rows)

    binary_rows = [
        row for row in rows
        if row["expected_flagged"] is not None
    ]

    screening = calculate_screening_metrics(rows)

    cm = screening["definitive_confusion_matrix"]

    return {
        "records": len(rows),
        "completed": completed,
        "completion_rate": completed / len(rows),
        "status_counts": dict(
            Counter(row["status"] for row in rows)
        ),
        "failure_reasons": dict(
            Counter(
                row["failure_reason"]
                for row in rows
                if row["failure_reason"]
            )
        ),
        "outcomes": dict(
            Counter(baseline.outcome(row) for row in rows)
        ),
        "screening": screening,
        "end_to_end_binary_accuracy": (
            (cm["tp"] + cm["tn"]) / len(binary_rows)
            if binary_rows else None
        ),
        "uncertain_reference_outcomes": dict(
            Counter(
                baseline.outcome(row)
                for row in rows
                if row["expected_flagged"] is None
            )
        ),
        "latency_completed": calculate_latency_statistics(rows),
        "tokens": calculate_token_statistics(rows),
        "provider_attempts": sum(row["attempts"] for row in rows),
    }


def compare(rows):
    versions = ("v1", "v2", VERSION)

    reports = {}
    indexed = {}

    for version in versions:
        subset = [row for row in rows if row["version"] == version]

        indexed[version] = {
            row["id"]: row for row in subset
        }

        require(
            len(subset) == len(indexed[version]) == 28,
            f"Incomplete evaluation: {version}",
        )

        reports[version] = {
            "overall": metrics(subset),
            "by_source": {
                source: metrics([
                    row for row in subset
                    if row["source"] == source
                ])
                for source in ("mendeley", "scam_shield")
            },
        }

    require(
        set(indexed["v1"])
        == set(indexed["v2"])
        == set(indexed[VERSION]),
        "Paired evaluation IDs differ",
    )

    disagreements = []

    for rid in indexed["v1"]:
        paired = {
            version: indexed[version][rid]
            for version in versions
        }

        require(
            len({
                row["reference_label"]
                for row in paired.values()
            }) == 1,
            "Paired reference labels differ",
        )

        outcomes = {
            version: baseline.outcome(row)
            for version, row in paired.items()
        }

        if len(set(outcomes.values())) > 1:
            disagreements.append({
                "id": rid,
                "reference_label": paired["v1"]["reference_label"],
                "outcomes": outcomes,
            })

    reference_rows = list(indexed[VERSION].values())

    return {
        "experiment": "9.2E",
        "scope": "financial_only",
        "records": 28,
        "excluded_ids": sorted(EXCLUDED_IDS),
        "versions": reports,
        "disagreements": disagreements,
        "reference_validation": {
            "invalid_evidence_reference": sum(
                row["failure_reason"] == "invalid_evidence_reference"
                for row in reference_rows
            ),
            "ungrounded_evidence": sum(
                row["failure_reason"] == "ungrounded_evidence"
                for row in reference_rows
            ),
            "reference_schema_validation_failed": sum(
                row["failure_reason"]
                == "reference_schema_validation_failed"
                for row in reference_rows
            ),
        },
        "semantic_grounding_review": "PENDING",
        "independent_evaluation": False,
        "prompt_injection_detection_enabled": False,
        "production_approved": False,
    }


def write_json(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(
            value,
            handle,
            indent=2,
            ensure_ascii=True,
            allow_nan=False,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--live", action="store_true")
    parser.add_argument("--approve-external", action="store_true")
    parser.add_argument("--delay", type=float, default=20)
    parser.add_argument("--output", type=Path, default=OUT)

    args = parser.parse_args()

    require(
        args.live == args.approve_external,
        "Live execution requires both approval flags",
    )

    require(
        math.isfinite(args.delay) and args.delay >= 0,
        "Invalid request delay",
    )

    require(
        os.getenv("HF_HUB_OFFLINE")
        == os.getenv("TRANSFORMERS_OFFLINE")
        == "1",
        "Set offline model environment variables",
    )

    require(
        not args.live or not args.output.exists(),
        "Output directory already exists",
    )

    logging.disable(logging.CRITICAL)

    records = preflight()
    baseline_rows = load_baseline_predictions(records)

    baseline_hashes = {
        baseline.OUT / "predictions.jsonl": file_hash(
            baseline.OUT / "predictions.jsonl"
        ),
        baseline.OUT / "run_metadata.json": file_hash(
            baseline.OUT / "run_metadata.json"
        ),
    }

    summary = {
        "experiment": "9.2E",
        "scope": "financial_only",
        "offline_verification": "PASS",
        "records": len(records),
        "excluded_records": len(EXCLUDED_IDS),
        "reference_distribution": dict(
            Counter(
                record[4]["reference_label"]
                for record in records
            )
        ),
        "approved_records": len(records),
        "baseline_predictions_reused": len(baseline_rows),
        "planned_initial_api_calls": len(records),
        "model": MODEL,
        "prompt_version": VERSION,
        "prompt_sha256": PROMPT_HASHES[VERSION],
        "approval_sha256": FROZEN[REVIEW],
        "prompt_injection_detection_enabled": False,
        "external_attempts_during_preflight": 0,
        "network_attempts_during_preflight": 0,
        "live_requested": args.live,
        "production_approved": False,
    }

    print(json.dumps(summary, indent=2))

    print("\nFINANCIAL-ONLY BASELINE METRICS")

    for version in ("v1", "v2"):
        subset = [
            row for row in baseline_rows
            if row["version"] == version
        ]

        print(version)
        print(json.dumps(metrics(subset), indent=2, allow_nan=False))

    if not args.live:
        return

    from dotenv import load_dotenv

    load_dotenv()

    require(bool(os.getenv("GROQ_API_KEY")), "Missing Groq API key")

    args.output.mkdir(parents=True, exist_ok=False, mode=0o700)

    write_json(
        args.output / "run_metadata.json",
        {
            **summary,
            "delay_seconds": args.delay,
            "input_hashes": {
                str(path): value
                for path, value in {
                    **baseline.FROZEN,
                    **FROZEN,
                    **baseline_hashes,
                }.items()
            },
        },
    )

    reference_rows = []

    with (args.output / "predictions.jsonl").open(
        "x", encoding="utf-8"
    ) as handle:

        for index, record in enumerate(records, start=1):
            verify_hashes()
            verify_prompt()

            for path, expected in baseline_hashes.items():
                require(
                    file_hash(path) == expected,
                    "Baseline artifact changed",
                )

            row = predict(record)

            handle.write(
                json.dumps(row, allow_nan=False) + "\n"
            )

            handle.flush()
            os.fsync(handle.fileno())

            reference_rows.append(row)

            print(
                f"{index}/{len(records)} "
                f"{row['id']} {row['status']}",
                flush=True,
            )

            if (
                row["status"] in {
                    "approval_mismatch",
                    "screening_failure",
                    "invalid_input",
                    "missing_api_key",
                }
                or row["http_status"] in {401, 403}
            ):
                raise RuntimeError(
                    "Stopped on configuration or approval failure"
                )

            if index < len(records):
                time.sleep(args.delay)

    verify_hashes()
    verify_prompt()

    for path, expected in baseline_hashes.items():
        require(
            file_hash(path) == expected,
            "Baseline artifact changed",
        )

    report = compare(baseline_rows + reference_rows)

    write_json(
        args.output / "comparative_report.json",
        report,
    )

    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
