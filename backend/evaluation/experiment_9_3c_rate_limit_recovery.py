"""Recover rate-limited few-shot assessments without altering originals."""

import argparse
import json
import logging
import math
import os
import time
from collections import Counter
from pathlib import Path

from backend.evaluation import experiment_9_3b_few_shot_offline as offline
from backend.evaluation import experiment_9_3c_few_shot_live as live

OUT = Path(
    "backend/evaluation/results/real_world/"
    "experiment_9_3c_rate_limit_recovery"
)

ORIGINAL_PREDICTIONS = live.OUT / "predictions.jsonl"
ORIGINAL_METADATA = live.OUT / "run_metadata.json"
ORIGINAL_REPORT = live.OUT / "comparative_report.json"

EXPECTED_FAILED_IDS = {
    "P16",
    "SS-REVIEW-017",
    "SS-REVIEW-018",
    "SS-REVIEW-020",
    "SS-REVIEW-021",
    "SS-REVIEW-022",
    "SS-REVIEW-024",
    "SS-REVIEW-027",
    "SS-REVIEW-030",
}

require = live.require


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def capture_hashes():
    paths = (
        ORIGINAL_PREDICTIONS,
        ORIGINAL_METADATA,
        ORIGINAL_REPORT,
        live.RULE_REPORT,
        live.ZERO_SHOT_PREDICTIONS,
    )

    return {
        str(path): live.file_hash(path)
        for path in paths
    }


def verify_hashes(expected):
    live.verify_integrity()

    for path, expected_hash in expected.items():
        require(
            live.file_hash(Path(path)) == expected_hash,
            f"Original artifact changed: {path}",
        )


def load_original(records):
    metadata = read_json(ORIGINAL_METADATA)
    rows = live.read_jsonl(ORIGINAL_PREDICTIONS)

    require(
        metadata["model"] == live.MODEL_NAME,
        "Original model mismatch.",
    )

    require(
        metadata["prompt_version"] == live.VERSION,
        "Original prompt version mismatch.",
    )

    require(
        metadata["prompt_sha256"]
        == live.EXPECTED_PROMPT_SHA256,
        "Original prompt hash mismatch.",
    )

    require(
        metadata["prompt_injection_detection_enabled"]
        is False,
        "Original experimental configuration changed.",
    )

    require(
        metadata["external_approval"] is True,
        "Original external approval missing.",
    )

    require(
        metadata["approved_payload_hashes"]
        == {
            record[0]: record[5]
            for record in records
        },
        "Approved payload hashes changed.",
    )

    require(
        metadata["rule_report_sha256"]
        == live.file_hash(live.RULE_REPORT),
        "Original rule report hash mismatch.",
    )

    indexed = {
        row["id"]: row
        for row in rows
    }

    require(
        len(rows) == len(indexed) == 28,
        "Original prediction count mismatch.",
    )

    require(
        set(indexed) == {
            record[0] for record in records
        },
        "Original record IDs changed.",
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
            row["version"] == live.VERSION,
            f"{rid}: prompt version mismatch.",
        )

        require(
            row["injection_status"] == "SKIPPED",
            f"{rid}: injection status mismatch.",
        )

        require(
            row["expected_flagged"]
            == {
                "FLAGGED": True,
                "NOT_FLAGGED": False,
                "UNCERTAIN": None,
            }[review["reference_label"]],
            f"{rid}: reference mapping mismatch.",
        )

    statuses = Counter(
        row["status"] for row in rows
    )

    require(
        statuses == {
            "completed": 19,
            "provider_failure": 9,
        },
        "Unexpected original status distribution.",
    )

    failed = {
        row["id"]
        for row in rows
        if row["status"] == "provider_failure"
        and row["failure_reason"] == "rate_limit_exceeded"
    }

    require(
        failed == EXPECTED_FAILED_IDS,
        "Rate-limited record IDs changed.",
    )

    require(
        sum(row["attempts"] for row in rows) == 33,
        "Original provider attempt count changed.",
    )

    return rows


def select_recovery_records(records, original):
    failed_ids = {
        row["id"]
        for row in original
        if row["status"] == "provider_failure"
        and row["failure_reason"] == "rate_limit_exceeded"
    }

    selected = [
        record
        for record in records
        if record[0] in failed_ids
    ]

    require(
        len(selected) == 9,
        "Unexpected recovery sample size.",
    )

    require(
        Counter(
            record[4]["reference_label"]
            for record in selected
        )
        == {
            "FLAGGED": 1,
            "NOT_FLAGGED": 8,
        },
        "Recovery reference distribution changed.",
    )

    return selected


def combine_predictions(original, recovered):
    recovered_index = {
        row["id"]: row
        for row in recovered
    }

    require(
        len(recovered_index) == len(recovered),
        "Duplicate recovery predictions.",
    )

    require(
        set(recovered_index).issubset(
            EXPECTED_FAILED_IDS
        ),
        "Unexpected recovery record.",
    )

    combined = []

    for original_row in original:
        rid = original_row["id"]

        if rid not in recovered_index:
            combined.append(dict(original_row))
            continue

        recovery_row = recovered_index[rid]

        require(
            original_row["status"] == "provider_failure"
            and original_row["failure_reason"]
            == "rate_limit_exceeded",
            "Attempted to replace an ineligible result.",
        )

        for field in (
            "reference_label",
            "expected_flagged",
            "source",
            "publisher_label",
            "version",
        ):
            require(
                original_row[field] == recovery_row[field],
                f"{rid}: recovery metadata mismatch.",
            )

        # Use the recovery outcome even if it fails.
        # Never select whichever prediction looks better.
        combined.append(dict(recovery_row))

    require(
        len(combined) == 28,
        "Combined prediction count mismatch.",
    )

    return combined


def build_report(
    original,
    recovered,
    combined,
    zero_shot,
    rule_report,
    stop_reason,
):
    original_metrics = live.metrics(original)
    combined_metrics = live.metrics(combined)

    original_attempts = sum(
        row["attempts"] for row in original
    )

    recovery_attempts = sum(
        row["attempts"] for row in recovered
    )

    successful_recoveries = sum(
        row["status"] == "completed"
        for row in recovered
    )

    original_tokens = original_metrics["tokens"][
        "total_reported_tokens"
    ]

    recovery_tokens = sum(
        row["prompt_tokens"] + row["completion_tokens"]
        for row in recovered
        if row["prompt_tokens"] is not None
        and row["completion_tokens"] is not None
    )

    comparison = live.compare(
        zero_shot,
        combined,
        rule_report,
    )

    gates = live.evaluate_gates(combined_metrics)

    return {
        "experiment": "9.3C.1",
        "model": live.MODEL_NAME,
        "prompt_version": live.VERSION,
        "prompt_sha256": live.EXPECTED_PROMPT_SHA256,
        "original_records": len(original),
        "recovery_eligible_records": 9,
        "recovery_executed_records": len(recovered),
        "successful_recoveries": successful_recoveries,
        "remaining_unsuccessful_records": sum(
            row["status"] != "completed"
            for row in combined
        ),
        "recovery_execution_complete": (
            len(recovered) == 9
        ),
        "stop_reason": stop_reason,
        "original_first_run": original_metrics,
        "combined_recovery_run": combined_metrics,
        "comparison": comparison,
        "cumulative_provider_usage": {
            "original_attempts": original_attempts,
            "recovery_attempts": recovery_attempts,
            "total_attempts": (
                original_attempts + recovery_attempts
            ),
            "original_reported_tokens": original_tokens,
            "recovery_reported_tokens": recovery_tokens,
            "total_reported_tokens": (
                original_tokens + recovery_tokens
            ),
            "includes_unreported_failed_attempts": False,
        },
        "quality_gates": gates,
        "all_quality_gates_passed": all(gates.values()),
        "original_results_preserved": True,
        "selective_recovery": True,
        "independent_evaluation": False,
        "semantic_grounding_review": "PENDING",
        "prompt_injection_detection_enabled": False,
        "production_approved": False,
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--live",
        action="store_true",
    )

    parser.add_argument(
        "--approve-external",
        action="store_true",
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=60,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=OUT,
    )

    args = parser.parse_args()

    require(
        args.live == args.approve_external,
        "Live recovery requires explicit approval.",
    )

    require(
        math.isfinite(args.delay)
        and args.delay >= 60,
        "Recovery delay must be at least 60 seconds.",
    )

    require(
        os.getenv("HF_HUB_OFFLINE")
        == os.getenv("TRANSFORMERS_OFFLINE")
        == "1",
        "Model offline variables required.",
    )

    require(
        not args.live or not args.output.exists(),
        "Recovery output already exists.",
    )

    logging.disable(logging.CRITICAL)

    # Verify the unchanged few-shot configuration.
    offline.main()

    original_hashes = capture_hashes()

    verify_hashes(original_hashes)

    records = live.baseline.preflight()

    original = load_original(records)

    selected = select_recovery_records(
        records,
        original,
    )

    zero_shot = live.load_zero_shot(records)

    rule_report = read_json(live.RULE_REPORT)

    verify_hashes(original_hashes)

    metadata = {
        "experiment": "9.3C.1",
        "model": live.MODEL_NAME,
        "prompt_version": live.VERSION,
        "prompt_sha256": live.EXPECTED_PROMPT_SHA256,
        "original_artifact_hashes": original_hashes,
        "original_records": len(original),
        "preserved_completed_records": 19,
        "recovery_records": len(selected),
        "recovery_ids": [
            record[0] for record in selected
        ],
        "approved_payload_hashes": {
            record[0]: record[5]
            for record in selected
        },
        "planned_initial_calls": len(selected),
        "delay_seconds": args.delay,
        "live": args.live,
        "external_approval": args.approve_external,
        "stop_on_rate_limit": True,
        "prompt_injection_detection_enabled": False,
        "production_approved": False,
    }

    print("\nRECOVERY PREFLIGHT")
    print(json.dumps(metadata, indent=2))

    if not args.live:
        print("\nRECOVERY PREFLIGHT: PASS")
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

    live.write_json(
        args.output / "run_metadata.json",
        metadata,
    )

    recovered = []
    stop_reason = None
    started = time.perf_counter()

    with (args.output / "recovery_predictions.jsonl").open(
        "x", encoding="utf-8"
    ) as file:

        for index, record in enumerate(
            selected, start=1
        ):
            verify_hashes(original_hashes)

            row = live.predict(record)

            recovered.append(row)

            file.write(
                json.dumps(row, allow_nan=False) + "\n"
            )

            file.flush()
            os.fsync(file.fileno())

            print(
                f"[{index}/{len(selected)}] "
                f"{row['id']} | "
                f"{row['status']} | "
                f"{row['classification']} | "
                f"{row['failure_reason']}",
                flush=True,
            )

            if (
                row["failure_reason"]
                == "rate_limit_exceeded"
                or row["http_status"] == 429
            ):
                stop_reason = "persistent_rate_limit"

            elif row["http_status"] in {401, 403}:
                stop_reason = "provider_authentication_failure"

            elif row["status"] in {
                "approval_mismatch",
                "screening_failure",
                "invalid_input",
                "missing_api_key",
            }:
                stop_reason = "safety_failure"

            elif row["status"] == "provider_failure":
                stop_reason = "provider_failure"

            if stop_reason:
                print(
                    f"Recovery stopped: {stop_reason}",
                    flush=True,
                )
                break

            if index < len(selected):
                time.sleep(args.delay)

    verify_hashes(original_hashes)

    combined = combine_predictions(
        original,
        recovered,
    )

    with (args.output / "combined_predictions.jsonl").open(
        "x", encoding="utf-8"
    ) as file:
        for row in combined:
            file.write(
                json.dumps(row, allow_nan=False) + "\n"
            )

    report = build_report(
        original,
        recovered,
        combined,
        zero_shot,
        rule_report,
        stop_reason,
    )

    report["elapsed_seconds"] = (
        time.perf_counter() - started
    )

    live.write_json(
        args.output / "recovery_report.json",
        report,
    )

    print("\n" + "=" * 65)
    print("EXPERIMENT 9.3C.1 — RECOVERY RESULTS")
    print("=" * 65)

    print(json.dumps({
        "recovery_executed_records": len(recovered),
        "successful_recoveries": report[
            "successful_recoveries"
        ],
        "remaining_unsuccessful_records": report[
            "remaining_unsuccessful_records"
        ],
        "stop_reason": stop_reason,
        "combined_metrics": report[
            "combined_recovery_run"
        ],
        "cumulative_provider_usage": report[
            "cumulative_provider_usage"
        ],
        "quality_gates": report["quality_gates"],
        "all_quality_gates_passed": report[
            "all_quality_gates_passed"
        ],
    }, indent=2))

    print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()