
import json
import logging
import os
import socket
from collections import Counter
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch

from backend.evaluation import (
    experiment_9_2e_live_comparison as baseline,
)

OUT = Path(
    "backend/evaluation/results/real_world/"
    "experiment_9_2g_rule_based"
)


def evaluate_message(message):
    from backend.app.schemas.message import MessageAnalysisRequest
    from backend.app.services.indicator_service import (
        extract_financial_transaction_requests,
        extract_secrecy_indicators,
        extract_sensitive_information_requests,
        extract_threat_indicators,
        extract_urgency_indicators,
    )
    from backend.app.services.risk_assessment.combined_risk_assessor import (
        assess_combined_risk,
    )
    from backend.app.services.url_analysis.url_detection_service import (
        detect_message_urls,
    )

    start = perf_counter()

    try:
        request = MessageAnalysisRequest(message=message)
        text = request.message

        indicators = (
            extract_urgency_indicators(text)
            + extract_threat_indicators(text)
            + extract_sensitive_information_requests(text)
            + extract_financial_transaction_requests(text)
            + extract_secrecy_indicators(text)
        )

        url_results = detect_message_urls(text)

        assessment = assess_combined_risk(
            indicators,
            url_results,
        )

        risk = assessment.risk_level

        if risk not in {"low", "medium", "high"}:
            raise ValueError("Unexpected risk level.")

        return {
            "status": "completed",
            "risk": risk,
            "predicted_flagged": risk in {"medium", "high"},
            "indicator_categories": sorted({
                item.category for item in indicators
            }),
            "url_count": len(url_results),
            "failure_reason": None,
            "latency_ms": (perf_counter() - start) * 1000,
        }

    except Exception as exc: # noqa: BLE001
        return {
            "status": "failed",
            "risk": "unknown",
            "predicted_flagged": None,
            "indicator_categories": [],
            "url_count": None,
            "failure_reason": type(exc).__name__,
            "latency_ms": (perf_counter() - start) * 1000,
        }


def divide(numerator, denominator):
    return numerator / denominator if denominator else None


def calculate_metrics(rows):
    binary = [
        row for row in rows
        if row["reference_label"] in {
            "FLAGGED", "NOT_FLAGGED"
        }
    ]

    tp = tn = fp = fn = 0
    failed_positive = failed_negative = 0

    for row in binary:
        expected = row["reference_label"] == "FLAGGED"
        predicted = row["predicted_flagged"]

        if predicted is None:
            if expected:
                failed_positive += 1
            else:
                failed_negative += 1

        elif expected and predicted:
            tp += 1

        elif expected and not predicted:
            fn += 1

        elif not expected and predicted:
            fp += 1

        else:
            tn += 1

    definitive = tp + tn + fp + fn
    positives = tp + fn + failed_positive
    negatives = tn + fp + failed_negative

    completed = [
        row for row in rows
        if row["status"] == "completed"
    ]

    latencies = [
        row["latency_ms"]
        for row in completed
        if row.get("latency_ms") is not None
    ]

    return {
        "total_records": len(rows),
        "binary_records": len(binary),
        "uncertain_reference_records": len(rows) - len(binary),
        "completed": len(completed),
        "completion_rate": divide(len(completed), len(rows)),
        "definitive_binary_predictions": definitive,
        "confusion_matrix": {
            "TP": tp,
            "TN": tn,
            "FP": fp,
            "FN": fn,
        },
        "failed_positive": failed_positive,
        "failed_negative": failed_negative,
        "definitive_accuracy": divide(tp + tn, definitive),
        "end_to_end_accuracy": divide(tp + tn, len(binary)),
        "precision": divide(tp, tp + fp),
        "definitive_recall": divide(tp, tp + fn),
        "end_to_end_recall": divide(tp, positives),
        "definitive_f1": divide(2 * tp, 2 * tp + fp + fn),
        "end_to_end_f1": divide(
            2 * tp,
            2 * tp + fp + fn + failed_positive,
        ),
        "false_positive_rate": divide(fp, negatives),
        "false_negative_rate": divide(fn, positives),
        "positive_failure_rate": divide(
            failed_positive, positives
        ),
        "negative_failure_rate": divide(
            failed_negative, negatives
        ),
        "average_successful_latency_ms": (
            mean(latencies) if latencies else None
        ),
        "status_counts": dict(
            Counter(row["status"] for row in rows)
        ),
    }


def load_zero_shot(records):
    path = baseline.OUT / "predictions.jsonl"

    with path.open(encoding="utf-8") as source:
        rows = [
            json.loads(line)
            for line in source
            if line.strip()
        ]

    baseline.require(
        len(rows) == 28,
        "Unexpected zero-shot record count.",
    )

    baseline.require(
        len({row["id"] for row in rows}) == 28,
        "Duplicate zero-shot IDs.",
    )

    expected = {
        record[0]: record[4]["reference_label"]
        for record in records
    }

    baseline.require(
        {row["id"] for row in rows} == set(expected),
        "Zero-shot record alignment failed.",
    )

    normalized = []

    for row in rows:
        baseline.require(
            row["reference_label"] == expected[row["id"]],
            "Reference label mismatch.",
        )

        baseline.require(
            row["version"] == "v2_reference",
            "Unexpected zero-shot version.",
        )

        baseline.require(
            row["injection_status"] == "SKIPPED",
            "Unexpected injection configuration.",
        )

        classification = row["classification"]

        if row["status"] != "completed":
            predicted = None
        elif classification in {"suspicious", "likely_scam"}:
            predicted = True
        elif classification == "potentially_legitimate":
            predicted = False
        else:
            predicted = None

        normalized.append({
            "id": row["id"],
            "reference_label": row["reference_label"],
            "status": row["status"],
            "risk": row["risk"],
            "predicted_flagged": predicted,
            "latency_ms": row["latency_ms"],
        })

    return normalized


def main():
    baseline.require(
        os.getenv("HF_HUB_OFFLINE") == "1"
        and os.getenv("TRANSFORMERS_OFFLINE") == "1",
        "Offline configuration required.",
    )

    baseline.require(
        not OUT.exists(),
        "Evaluation output already exists.",
    )

    logging.disable(logging.CRITICAL)

    network_attempts = []

    def deny_network(*args, **kwargs):
        network_attempts.append("blocked")
        raise RuntimeError("Network access prohibited.")

    baseline_path = baseline.OUT / "predictions.jsonl"
    original_hash = baseline.file_hash(baseline_path)

    with (
        patch.object(socket.socket, "connect", deny_network),
        patch.object(socket.socket, "connect_ex", deny_network),
        patch.object(socket.socket, "sendto", deny_network),
        patch.object(socket, "getaddrinfo", deny_network),
    ):
        from backend.app.guardrails.reference_payload_guardrail import (
            prepare_reference_payload,
        )

        records = baseline.preflight()

        baseline.require(
            len(records) == 28,
            "Expected 28 approved records.",
        )

        zero_shot = load_zero_shot(records)

        original_results = []
        screened_results = []

        for record in records:
            (
                record_id,
                source,
                publisher_label,
                message,
                review,
                approved_hash,
                reasons,
            ) = record

            baseline.require(
                not reasons,
                "Unexpected record exclusion.",
            )

            screened, payload = prepare_reference_payload(message)

            baseline.require(
                baseline.digest(payload) == approved_hash,
                "Approved payload mismatch.",
            )

            metadata = {
                "id": record_id,
                "source": source,
                "publisher_label": publisher_label,
                "reference_label": review["reference_label"],
            }

            original_results.append({
                **metadata,
                "input_variant": "original",
                **evaluate_message(message),
            })

            screened_results.append({
                **metadata,
                "input_variant": "screened",
                **evaluate_message(screened),
            })

            print(f"{record_id}: evaluated")

    baseline.require(
        not network_attempts,
        "Unexpected network access attempted.",
    )

    baseline.verify_hashes()
    baseline.verify_prompt()

    baseline.require(
        baseline.file_hash(baseline_path) == original_hash,
        "Original zero-shot predictions changed.",
    )

    original_metrics = calculate_metrics(original_results)
    screened_metrics = calculate_metrics(screened_results)
    zero_shot_metrics = calculate_metrics(zero_shot)

    baseline.require(
        zero_shot_metrics["confusion_matrix"] == {
            "TP": 5,
            "TN": 17,
            "FP": 2,
            "FN": 0,
        },
        "Official zero-shot confusion matrix mismatch.",
    )

    baseline.require(
        zero_shot_metrics["failed_negative"] == 2,
        "Official zero-shot failure count mismatch.",
    )

    original_index = {
        row["id"]: row for row in original_results
    }

    screened_index = {
        row["id"]: row for row in screened_results
    }

    paired_predictions = []

    for row in zero_shot:
        record_id = row["id"]

        paired_predictions.append({
            "id": record_id,
            "reference_label": row["reference_label"],
            "rule_original_risk": original_index[record_id]["risk"],
            "rule_original_flagged": (
                original_index[record_id]["predicted_flagged"]
            ),
            "rule_screened_risk": screened_index[record_id]["risk"],
            "rule_screened_flagged": (
                screened_index[record_id]["predicted_flagged"]
            ),
            "zero_shot_risk": row["risk"],
            "zero_shot_flagged": row["predicted_flagged"],
        })

    report = {
        "experiment": "9.2G",
        "evaluation": "matched_rule_based_comparison",
        "total_records": 28,
        "reference_distribution": dict(
            Counter(
                row["reference_label"]
                for row in zero_shot
            )
        ),
        "rule_based_original": original_metrics,
        "rule_based_screened": screened_metrics,
        "zero_shot_reference": zero_shot_metrics,
        "paired_predictions": paired_predictions,
        "zero_shot_predictions_sha256": original_hash,
        "network_attempts": len(network_attempts),
        "external_llm_calls": 0,
        "prompt_injection_detection_enabled": False,
        "independent_evaluation": False,
        "production_approved": False,
        "original_results_modified": False,
        "latency_comparison_note": (
            "Rule timing covers local indicator extraction, "
            "URL analysis and risk assessment. LLM timing "
            "comes from the original classification run."
        ),
    }

    OUT.mkdir(
        parents=True,
        exist_ok=False,
        mode=0o700,
    )

    with (OUT / "rule_predictions.jsonl").open(
        "x", encoding="utf-8"
    ) as output:
        for row in original_results + screened_results:
            output.write(
                json.dumps(row, allow_nan=False) + "\n"
            )

    with (OUT / "comparative_report.json").open(
        "x", encoding="utf-8"
    ) as output:
        json.dump(
            report,
            output,
            indent=2,
            allow_nan=False,
        )

    print("\nCOMPARATIVE REPORT")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
