"""Resumable recovery for rate-limited few-shot evaluations."""

import argparse
import json
import logging
import math
import os
import time
from pathlib import Path

from backend.evaluation import (
    experiment_9_3b_few_shot_offline as offline,
)
from backend.evaluation import (
    experiment_9_3c_few_shot_live as live,
)
from backend.evaluation import (
    experiment_9_3c_rate_limit_recovery as recovery,
)

OUT = Path(
    "backend/evaluation/results/real_world/"
    "experiment_9_3c_resumable_recovery"
)

FIRST_RECOVERY = recovery.OUT

ESTIMATED_TOKENS_PER_RECORD = 5000

require = live.require

FROZEN_ORIGINAL_HASHES = {
    recovery.ORIGINAL_PREDICTIONS: (
        "7b5fed5a55f5fb86d3593fe781f49b45"
        "da5f95de82de771246d5286cb651d8ac"
    ),
    recovery.ORIGINAL_METADATA: (
        "e3d9239a970e993d8dfb3803a7da282"
        "af9abf94a9223f2ce487c86124e066ef5"
    ),
    recovery.ORIGINAL_REPORT: (
        "68f190557d4fe66285c87d098a1ac87"
        "afb6bab6a791c558bd6aad6de7f68c159"
    ),
    live.RULE_REPORT: (
        "f2bb1fce0d3d9d01515671a10f8994"
        "1ecbf316e4cba965da33e262e592eb52c8"
    ),
}


def verify_original_artifacts():
    live.verify_integrity()

    for path, expected in FROZEN_ORIGINAL_HASHES.items():
        require(
            live.file_hash(path) == expected,
            f"Frozen original artifact changed: {path.name}",
        )


def is_recoverable(row):
    return (
        row["status"] == "provider_failure"
        and row["failure_reason"] == "rate_limit_exceeded"
    )


def session_directories():
    if not OUT.exists():
        return []

    directories = sorted(
        path
        for path in OUT.iterdir()
        if path.is_dir()
        and path.name.startswith("session_")
    )

    expected = [
        f"session_{index:04d}"
        for index in range(1, len(directories) + 1)
    ]

    require(
        [path.name for path in directories] == expected,
        "Recovery session sequence is invalid.",
    )

    return directories


def capture_artifact_hashes(directories):
    hashes = {}

    for directory in directories:
        for filename in (
            "run_metadata.json",
            "recovery_predictions.jsonl",
            "combined_predictions.jsonl",
            "recovery_report.json",
        ):
            path = directory / filename

            require(
                path.is_file(),
                f"Incomplete historical session: {path}",
            )

            hashes[str(path)] = live.file_hash(path)

    return hashes


def verify_history(hashes):
    verify_original_artifacts()

    for path, expected in hashes.items():
        require(
            live.file_hash(Path(path)) == expected,
            f"Historical artifact changed: {path}",
        )


def validate_session_metadata(metadata, records):
    require(
        metadata["model"] == live.MODEL_NAME,
        "Historical model mismatch.",
    )

    require(
        metadata["prompt_version"] == live.VERSION,
        "Historical prompt version mismatch.",
    )

    require(
        metadata["prompt_sha256"]
        == live.EXPECTED_PROMPT_SHA256,
        "Historical prompt hash mismatch.",
    )

    require(
        metadata["external_approval"] is True,
        "Historical external approval missing.",
    )

    require(
        metadata["prompt_injection_detection_enabled"]
        is False,
        "Historical experimental configuration mismatch.",
    )

    approved = {
        record[0]: record[5]
        for record in records
    }

    for rid, payload_hash in metadata[
        "approved_payload_hashes"
    ].items():

        require(
            approved.get(rid) == payload_hash,
            f"{rid}: historical payload mismatch.",
        )


def apply_session(current, predictions, allowed_ids):
    indexed = {
        row["id"]: dict(row)
        for row in current
    }

    seen = set()

    for row in predictions:
        rid = row["id"]

        require(
            rid not in seen,
            f"{rid}: duplicate session prediction.",
        )

        require(
            rid in indexed and rid in allowed_ids,
            f"{rid}: unexpected recovery record.",
        )

        previous = indexed[rid]

        require(
            is_recoverable(previous),
            f"{rid}: previous result is not recoverable.",
        )

        for field in (
            "reference_label",
            "expected_flagged",
            "source",
            "publisher_label",
            "version",
        ):
            require(
                row[field] == previous[field],
                f"{rid}: historical metadata mismatch.",
            )

        require(
            row["injection_status"] == "SKIPPED",
            f"{rid}: injection configuration mismatch.",
        )

        indexed[rid] = dict(row)
        seen.add(rid)

    return [
        indexed[row["id"]]
        for row in current
    ]


def load_history(records):
    original = recovery.load_original(records)

    directories = [
        FIRST_RECOVERY,
        *session_directories(),
    ]

    hashes = capture_artifact_hashes(directories)

    current = [dict(row) for row in original]

    all_attempt_rows = [
        dict(row) for row in original
    ]

    prior_hashes = {}

    for directory in directories:

        metadata = recovery.read_json(
            directory / "run_metadata.json"
        )

        validate_session_metadata(
            metadata,
            records,
        )

        if directory != FIRST_RECOVERY:
            require(
                metadata["historical_artifact_hashes"]
                == prior_hashes,
                "Historical session hash chain mismatch.",
            )

        predictions = live.read_jsonl(
            directory / "recovery_predictions.jsonl"
        )

        allowed_ids = set(
            metadata["approved_payload_hashes"]
        )

        current = apply_session(
            current,
            predictions,
            allowed_ids,
        )

        stored_combined = live.read_jsonl(
            directory / "combined_predictions.jsonl"
        )

        require(
            current == stored_combined,
            f"Combined predictions mismatch: {directory}",
        )

        all_attempt_rows.extend(predictions)

        prior_hashes.update(
            capture_artifact_hashes([directory])
        )

    verify_history(hashes)

    return (
        original,
        current,
        all_attempt_rows,
        hashes,
    )


def calculate_usage(rows):
    reported = [
        row for row in rows
        if row["prompt_tokens"] is not None
        and row["completion_tokens"] is not None
    ]

    prompt_tokens = sum(
        row["prompt_tokens"]
        for row in reported
    )

    completion_tokens = sum(
        row["completion_tokens"]
        for row in reported
    )

    return {
        "record_executions": len(rows),
        "provider_attempts": sum(
            row["attempts"] for row in rows
        ),
        "records_with_reported_usage": len(reported),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_reported_tokens": (
            prompt_tokens + completion_tokens
        ),
        "includes_unreported_failed_attempts": False,
    }


def write_jsonl(path, rows):
    with path.open("x", encoding="utf-8") as file:
        for row in rows:
            file.write(
                json.dumps(row, allow_nan=False) + "\n"
            )


def build_report(
    original,
    previous,
    recovered,
    combined,
    historical_attempts,
    zero_shot,
    rule_report,
    stop_reason,
):
    combined_metrics = live.metrics(combined)

    gates = live.evaluate_gates(combined_metrics)

    return {
        "experiment": "9.3C.2",
        "model": live.MODEL_NAME,
        "prompt_version": live.VERSION,
        "prompt_sha256": live.EXPECTED_PROMPT_SHA256,
        "original_first_run": live.metrics(original),
        "previous_combined_run": live.metrics(previous),
        "combined_recovery_run": combined_metrics,
        "session_executed_records": len(recovered),
        "session_successful_recoveries": sum(
            row["status"] == "completed"
            for row in recovered
        ),
        "remaining_rate_limited_ids": [
            row["id"]
            for row in combined
            if is_recoverable(row)
        ],
        "remaining_unsuccessful_records": sum(
            row["status"] != "completed"
            for row in combined
        ),
        "stop_reason": stop_reason,
        "session_usage": calculate_usage(recovered),
        "cumulative_provider_usage": calculate_usage(
            historical_attempts + recovered
        ),
        "comparison": live.compare(
            zero_shot,
            combined,
            rule_report,
        ),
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
        "--max-records",
        type=int,
        default=6,
    )

    parser.add_argument(
        "--token-budget",
        type=int,
        default=35000,
    )

    args = parser.parse_args()

    require(
        args.live == args.approve_external,
        "Live recovery requires explicit approval.",
    )

    require(
        math.isfinite(args.delay)
        and args.delay >= 60,
        "Delay must be at least 60 seconds.",
    )

    require(
        args.max_records > 0,
        "Maximum records must be positive.",
    )

    require(
        args.token_budget
        >= ESTIMATED_TOKENS_PER_RECORD,
        "Session token budget is too small.",
    )

    require(
        os.getenv("HF_HUB_OFFLINE")
        == os.getenv("TRANSFORMERS_OFFLINE")
        == "1",
        "Model offline variables required.",
    )

    logging.disable(logging.CRITICAL)

    offline.main()

    verify_original_artifacts()

    records = live.baseline.preflight()

    (
        original,
        current,
        historical_attempts,
        history_hashes,
    ) = load_history(records)

    remaining_ids = {
        row["id"]
        for row in current
        if is_recoverable(row)
    }

    pending = [
        record
        for record in records
        if record[0] in remaining_ids
    ]

    maximum_by_budget = (
        args.token_budget
        // ESTIMATED_TOKENS_PER_RECORD
    )

    selected = pending[
        :min(args.max_records, maximum_by_budget)
    ]

    zero_shot = live.load_zero_shot(records)

    rule_report = recovery.read_json(
        live.RULE_REPORT
    )

    next_session = len(session_directories()) + 1

    session_dir = OUT / f"session_{next_session:04d}"

    metadata = {
        "experiment": "9.3C.2",
        "session": next_session,
        "model": live.MODEL_NAME,
        "prompt_version": live.VERSION,
        "prompt_sha256": live.EXPECTED_PROMPT_SHA256,
        "historical_artifact_hashes": history_hashes,
        "original_records": len(original),
        "completed_records": sum(
            row["status"] == "completed"
            for row in current
        ),
        "remaining_records": len(pending),
        "remaining_ids": [
            record[0] for record in pending
        ],
        "planned_initial_calls": len(selected),
        "selected_ids": [
            record[0] for record in selected
        ],
        "approved_payload_hashes": {
            record[0]: record[5]
            for record in selected
        },
        "historical_usage": calculate_usage(
            historical_attempts
        ),
        "estimated_session_tokens": (
            len(selected)
            * ESTIMATED_TOKENS_PER_RECORD
        ),
        "session_token_budget": args.token_budget,
        "delay_seconds": args.delay,
        "live": args.live,
        "external_approval": args.approve_external,
        "prompt_injection_detection_enabled": False,
        "production_approved": False,
    }

    verify_history(history_hashes)

    print("\nRESUMABLE RECOVERY PREFLIGHT")
    print(json.dumps(metadata, indent=2))

    if not args.live:
        print("\nRESUMABLE RECOVERY PREFLIGHT: PASS")
        print("External API calls: 0")
        return

    if not selected:
        print("No rate-limited records remain.")
        return

    from dotenv import load_dotenv

    load_dotenv()

    require(
        bool(os.getenv("GROQ_API_KEY")),
        "Missing GROQ_API_KEY.",
    )

    session_dir.mkdir(
        parents=True,
        exist_ok=False,
        mode=0o700,
    )

    live.write_json(
        session_dir / "run_metadata.json",
        metadata,
    )

    recovered = []
    stop_reason = None
    started = time.perf_counter()

    with (session_dir / "recovery_predictions.jsonl").open(
        "x", encoding="utf-8"
    ) as file:

        for index, record in enumerate(
            selected, start=1
        ):
            verify_history(history_hashes)

            usage = calculate_usage(recovered)

            if (
                usage["total_reported_tokens"]
                + ESTIMATED_TOKENS_PER_RECORD
                > args.token_budget
            ):
                stop_reason = "session_token_budget"
                break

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

    verify_history(history_hashes)

    combined = apply_session(
        current,
        recovered,
        {record[0] for record in selected},
    )

    write_jsonl(
        session_dir / "combined_predictions.jsonl",
        combined,
    )

    report = build_report(
        original,
        current,
        recovered,
        combined,
        historical_attempts,
        zero_shot,
        rule_report,
        stop_reason,
    )

    report["elapsed_seconds"] = (
        time.perf_counter() - started
    )

    live.write_json(
        session_dir / "recovery_report.json",
        report,
    )

    print("\n" + "=" * 65)
    print("EXPERIMENT 9.3C.2 — RESUMABLE RECOVERY")
    print("=" * 65)

    print(json.dumps({
        "session": next_session,
        "session_executed_records": len(recovered),
        "session_successful_recoveries": report[
            "session_successful_recoveries"
        ],
        "remaining_rate_limited_ids": report[
            "remaining_rate_limited_ids"
        ],
        "remaining_unsuccessful_records": report[
            "remaining_unsuccessful_records"
        ],
        "stop_reason": stop_reason,
        "combined_metrics": report[
            "combined_recovery_run"
        ],
        "session_usage": report["session_usage"],
        "cumulative_provider_usage": report[
            "cumulative_provider_usage"
        ],
        "quality_gates": report["quality_gates"],
        "all_quality_gates_passed": report[
            "all_quality_gates_passed"
        ],
    }, indent=2))

    print(f"\nResults saved to: {session_dir}")


if __name__ == "__main__":
    main()