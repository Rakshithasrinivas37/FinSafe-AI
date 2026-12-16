"""Experiment 9.3C: matched few-shot financial classification."""

import argparse
import hashlib
import json
import logging
import math
import os
import time
from collections import Counter
from pathlib import Path

from backend.evaluation import experiment_9_2e_live_comparison as baseline
from backend.evaluation import experiment_9_3b_few_shot_offline as offline

OUT = Path(
    "backend/evaluation/results/real_world/experiment_9_3c"
)

RULE_REPORT = Path(
    "backend/evaluation/results/real_world/"
    "experiment_9_2g_rule_based/comparative_report.json"
)

ZERO_SHOT_PREDICTIONS = baseline.OUT / "predictions.jsonl"

VERSION = "v3_few_shot_reference"

MODEL_NAME = "openai/gpt-oss-120b"

EXPECTED_PROMPT_SHA256 = (
    "2bfcb9dd86e5a23f935c42774f4b065f"
    "33f060b2ab6ac85683b1b0acbb639915"
)

EXPECTED_ZERO_SHOT_SHA256 = (
    "6f96ecd034fe8b49b757632b1c0a1453"
    "e58479ef4f839dd92a692bd4537e6e8b"
)

EXPECTED_ZERO_SHOT_PROMPT_SHA256 = (
    "e8fab0c607dae5a19fbc9192cd565467"
    "d3acbe2ed86e89643a8cda2b9decef74"
)

require = baseline.require


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, allow_nan=False)


def read_jsonl(path):
    with path.open(encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def verify_integrity():
    from backend.app.services.llm.few_shot_classification_prompts import (
        get_few_shot_prompt_sha256,
    )
    from backend.app.services.llm.reference_classification_prompts import (
        get_reference_prompt_sha256,
    )
    from backend.app.services.reference_classification_service import (
        MODEL,
    )

    baseline.verify_hashes()

    require(
        MODEL == MODEL_NAME,
        "Model changed.",
    )

    require(
        get_few_shot_prompt_sha256()
        == EXPECTED_PROMPT_SHA256,
        "Few-shot prompt changed.",
    )

    require(
        get_reference_prompt_sha256()
        == EXPECTED_ZERO_SHOT_PROMPT_SHA256,
        "Zero-shot prompt changed.",
    )

    require(
        file_hash(ZERO_SHOT_PREDICTIONS)
        == EXPECTED_ZERO_SHOT_SHA256,
        "Official zero-shot predictions changed.",
    )


def load_zero_shot(records):
    rows = read_jsonl(ZERO_SHOT_PREDICTIONS)

    rows = [
        row for row in rows
        if row["version"] == "v2_reference"
    ]

    indexed = {row["id"]: row for row in rows}

    require(
        len(rows) == len(indexed) == 28,
        "Incomplete zero-shot baseline.",
    )

    require(
        set(indexed) == {record[0] for record in records},
        "Baseline record IDs changed.",
    )

    for record in records:
        rid, source, publisher, _, review, _, _ = record
        row = indexed[rid]

        require(
            row["reference_label"]
            == review["reference_label"],
            f"{rid}: reference label mismatch.",
        )

        require(
            row["source"] == source
            and row["publisher_label"] == publisher,
            f"{rid}: source metadata mismatch.",
        )

        require(
            row["injection_status"] == "SKIPPED",
            f"{rid}: experimental configuration mismatch.",
        )

    return rows


def predict(record):
    from backend.app.services.reference_classification_service import (
        classify_reference_message,
    )

    (
        rid,
        source,
        publisher,
        message,
        review,
        approved_hash,
        reasons,
    ) = record

    require(not reasons, f"{rid}: record excluded.")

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
        "Unexpected prompt injection status.",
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
        "validation_error_types": list(
            result.validation_error_types
        ),
        "finish_reason": result.finish_reason,
        "http_status": result.http_status,
    }


def outcome(row):
    if row["status"] != "completed":
        return "FAILED"

    return {
        "suspicious": "FLAGGED",
        "likely_scam": "FLAGGED",
        "potentially_legitimate": "NOT_FLAGGED",
        "uncertain": "UNCERTAIN",
    }[row["classification"]]


def metrics(rows):
    from backend.evaluation.experiment_9_2_zero_shot import (
        calculate_latency_statistics,
        calculate_screening_metrics,
        calculate_token_statistics,
    )

    screening = calculate_screening_metrics(rows)

    cm = screening["definitive_confusion_matrix"]

    positives = sum(
        row["expected_flagged"] is True
        for row in rows
    )

    negatives = sum(
        row["expected_flagged"] is False
        for row in rows
    )

    binary_count = positives + negatives

    tp = cm["tp"]
    tn = cm["tn"]
    fp = cm["fp"]

    # Failed or uncertain positive assessments are
    # counted as missed positives in end-to-end F1.
    missed_positives = positives - tp

    f1_denominator = 2 * tp + fp + missed_positives

    screening["end_to_end_binary_accuracy"] = (
        (tp + tn) / binary_count
        if binary_count else None
    )

    screening["end_to_end_f1"] = (
        2 * tp / f1_denominator
        if f1_denominator else None
    )

    screening["end_to_end_false_negative_rate"] = (
        missed_positives / positives
        if positives else None
    )

    completed = [
        row for row in rows
        if row["status"] == "completed"
    ]

    latency = calculate_latency_statistics(rows)

    values = sorted(
        row["latency_ms"] for row in completed
    )

    if values:
        latency["p99_ms"] = values[
            math.ceil(0.99 * len(values)) - 1
        ]

    return {
        "records": len(rows),
        "screening": screening,
        "completion_rate_all": len(completed) / len(rows),
        "status_counts": dict(
            Counter(row["status"] for row in rows)
        ),
        "outcomes": dict(
            Counter(outcome(row) for row in rows)
        ),
        "failure_reasons": dict(
            Counter(
                row["failure_reason"]
                for row in rows
                if row["failure_reason"]
            )
        ),
        "validation_error_types": dict(
            Counter(
                error
                for row in rows
                for error in row.get(
                    "validation_error_types", []
                )
            )
        ),
        "uncertain_reference_outcomes": dict(
            Counter(
                outcome(row)
                for row in rows
                if row["expected_flagged"] is None
            )
        ),
        "latency_completed": latency,
        "tokens": calculate_token_statistics(rows),
        "provider_attempts": sum(
            row["attempts"] for row in rows
        ),
    }


def evaluate_gates(report):
    screening = report["screening"]

    def meets(value, target):
        return value is not None and value >= target

    fpr = screening["end_to_end_false_positive_rate"]

    return {
        "completion_rate_100_percent": (
            report["completion_rate_all"] == 1.0
        ),
        "accuracy_at_least_90_percent": meets(
            screening["end_to_end_binary_accuracy"], 0.90
        ),
        "precision_at_least_90_percent": meets(
            screening["precision"], 0.90
        ),
        "recall_at_least_95_percent": meets(
            screening["end_to_end_recall"], 0.95
        ),
        "f1_at_least_90_percent": meets(
            screening["end_to_end_f1"], 0.90
        ),
        "fpr_at_most_5_percent": (
            fpr is not None and fpr <= 0.05
        ),
        "zero_invalid_evidence_references": (
            report["failure_reasons"].get(
                "invalid_evidence_reference", 0
            ) == 0
        ),
        "zero_ungrounded_evidence_failures": (
            report["failure_reasons"].get(
                "ungrounded_evidence", 0
            ) == 0
        ),
    }


def compare(zero_shot, few_shot, rule_report):
    zero_index = {
        row["id"]: row for row in zero_shot
    }

    few_index = {
        row["id"]: row for row in few_shot
    }

    require(
        len(few_shot) == len(few_index) == 28,
        "Incomplete few-shot evaluation.",
    )

    require(
        set(zero_index) == set(few_index),
        "Paired record IDs differ.",
    )

    paired = []

    for rid, zero in zero_index.items():
        few = few_index[rid]

        require(
            zero["reference_label"]
            == few["reference_label"],
            "Paired reference labels differ.",
        )

        paired.append({
            "id": rid,
            "reference_label": zero["reference_label"],
            "zero_shot_outcome": outcome(zero),
            "few_shot_outcome": outcome(few),
            "zero_shot_classification": zero["classification"],
            "few_shot_classification": few["classification"],
            "zero_shot_risk": zero["risk"],
            "few_shot_risk": few["risk"],
            "outcome_changed": outcome(zero) != outcome(few),
        })

    reports = {}

    for name, rows in (
        ("zero_shot_reference", zero_shot),
        ("few_shot_reference", few_shot),
    ):
        reports[name] = {
            "overall": metrics(rows),
            "by_source": {
                source: metrics([
                    row for row in rows
                    if row["source"] == source
                ])
                for source in ("mendeley", "scam_shield")
            },
        }

    gates = evaluate_gates(
        reports["few_shot_reference"]["overall"]
    )

    return {
        "experiment": "9.3C",
        "records": 28,
        "binary_reference_records": 26,
        "uncertain_reference_records": 2,
        "model": MODEL_NAME,
        "prompt_version": VERSION,
        "prompt_sha256": EXPECTED_PROMPT_SHA256,
        "rule_based_baseline": rule_report,
        "classification_results": reports,
        "paired_results": paired,
        "changed_outcomes": [
            row for row in paired
            if row["outcome_changed"]
        ],
        "quality_gates": gates,
        "all_quality_gates_passed": all(gates.values()),
        "semantic_grounding_review": "PENDING",
        "independent_evaluation": False,
        "prompt_injection_detection_enabled": False,
        "production_approved": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--live", action="store_true")

    parser.add_argument(
        "--approve-external",
        action="store_true",
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=20,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=OUT,
    )

    args = parser.parse_args()

    require(
        args.live == args.approve_external,
        "Live evaluation requires explicit external approval.",
    )

    require(
        math.isfinite(args.delay) and args.delay >= 0,
        "Invalid delay.",
    )

    require(
        os.getenv("HF_HUB_OFFLINE")
        == os.getenv("TRANSFORMERS_OFFLINE")
        == "1",
        "Model offline variables required.",
    )

    require(
        not args.live or not args.output.exists(),
        "Output directory already exists.",
    )

    logging.disable(logging.CRITICAL)

    # Reuse the successful offline verification.
    offline.main()

    verify_integrity()

    records = baseline.preflight()

    require(len(records) == 28, "Sample size changed.")

    zero_shot = load_zero_shot(records)

    rule_report_hash = file_hash(RULE_REPORT)

    rule_report = json.loads(
        RULE_REPORT.read_text(encoding="utf-8")
    )

    metadata = {
        "experiment": "9.3C",
        "model": MODEL_NAME,
        "prompt_version": VERSION,
        "prompt_sha256": EXPECTED_PROMPT_SHA256,
        "zero_shot_prompt_sha256": (
            EXPECTED_ZERO_SHOT_PROMPT_SHA256
        ),
        "zero_shot_predictions_sha256": (
            EXPECTED_ZERO_SHOT_SHA256
        ),
        "rule_report_sha256": rule_report_hash,
        "approved_payload_hashes": {
            record[0]: record[5]
            for record in records
        },
        "records": len(records),
        "planned_initial_calls": len(records),
        "delay_seconds": args.delay,
        "live": args.live,
        "external_approval": args.approve_external,
        "prompt_injection_detection_enabled": False,
        "production_approved": False,
    }

    print(json.dumps(metadata, indent=2))

    if not args.live:
        print("LIVE PREFLIGHT: PASS")
        print("External API calls: 0")
        return

    from dotenv import load_dotenv

    load_dotenv()

    require(
        bool(os.getenv("GROQ_API_KEY")),
        "Missing GROQ_API_KEY.",
    )

    args.output.mkdir(
        parents=True,
        exist_ok=False,
        mode=0o700,
    )

    write_json(
        args.output / "run_metadata.json",
        metadata,
    )

    rows = []

    started = time.perf_counter()

    with (args.output / "predictions.jsonl").open(
        "x", encoding="utf-8"
    ) as file:

        for index, record in enumerate(records, start=1):

            verify_integrity()

            require(
                file_hash(RULE_REPORT) == rule_report_hash,
                "Rule-based baseline changed.",
            )

            row = predict(record)

            rows.append(row)

            file.write(
                json.dumps(row, allow_nan=False) + "\n"
            )

            file.flush()
            os.fsync(file.fileno())

            print(
                f"[{index}/{len(records)}] "
                f"{row['id']} | "
                f"{row['status']} | "
                f"{row['classification']} | "
                f"{row['risk']} | "
                f"{row['latency_ms']:.2f} ms",
                flush=True,
            )

            require(
                row["status"] not in {
                    "approval_mismatch",
                    "screening_failure",
                    "invalid_input",
                    "missing_api_key",
                },
                "Execution stopped due to safety failure.",
            )

            require(
                row["http_status"] not in {401, 403},
                "Provider authentication failure.",
            )

            if index < len(records):
                time.sleep(args.delay)

    verify_integrity()

    require(
        file_hash(RULE_REPORT) == rule_report_hash,
        "Rule-based baseline changed.",
    )

    report = compare(
        zero_shot,
        rows,
        rule_report,
    )

    report["elapsed_seconds"] = (
        time.perf_counter() - started
    )

    write_json(
        args.output / "comparative_report.json",
        report,
    )

    print("\n" + "=" * 65)
    print("EXPERIMENT 9.3C — LIVE FEW-SHOT EVALUATION")
    print("=" * 65)

    print(json.dumps(
        report["classification_results"],
        indent=2,
    ))

    print("\nQUALITY GATES")

    print(json.dumps(
        report["quality_gates"],
        indent=2,
    ))

    print(
        "\nAll quality gates passed:",
        report["all_quality_gates_passed"],
    )

    print(f"Results saved to: {args.output}")


if __name__ == "__main__":
    main()