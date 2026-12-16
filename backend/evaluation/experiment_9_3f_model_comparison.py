"""Experiment 9.3F: paired GPT-OSS model comparison."""

import argparse
import json
import logging
import math
import os
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from backend.app.guardrails.reference_payload_guardrail import (
    prepare_reference_payload,
)
from backend.app.services.reference_classification_service import (
    MODEL,
    SUPPORTED_MODELS,
    classify_reference_message,
)
from backend.evaluation import (
    experiment_9_3c_few_shot_live as live,
)
from backend.evaluation import (
    experiment_9_3c_resumable_recovery as history,
)

OUT = Path(
    "backend/evaluation/results/real_world/"
    "experiment_9_3f_model_comparison"
)

MODEL_120B = "openai/gpt-oss-120b"
MODEL_20B = "openai/gpt-oss-20b"

VERSION = live.VERSION

ESTIMATED_TOKENS_PER_RECORD = 5000

require = live.require


def verify_integrity(history_hashes):
    live.verify_integrity()
    history.verify_history(history_hashes)

    require(
        MODEL == MODEL_120B,
        "Default model changed.",
    )

    require(
        MODEL_20B in SUPPORTED_MODELS,
        "GPT-OSS-20B is not supported.",
    )


def offline_preflight():
    from hashlib import sha256

    network_attempts = 0

    def deny_network(*args, **kwargs):
        nonlocal network_attempts
        network_attempts += 1
        raise RuntimeError("Network access denied.")

    with (
        patch("socket.socket.connect", deny_network),
        patch("socket.socket.connect_ex", deny_network),
        patch("socket.socket.sendto", deny_network),
        patch("socket.getaddrinfo", deny_network),
        patch("httpx.post", deny_network),
    ):
        records = live.baseline.preflight()

        require(
            len(records) == 28,
            "Evaluation sample size changed.",
        )

        (
            original_120b,
            final_120b,
            attempts_120b,
            history_hashes,
        ) = history.load_history(records)

        verify_integrity(history_hashes)

        require(
            len(final_120b) == 28,
            "Incomplete GPT-OSS-120B baseline.",
        )

        require(
            all(
                row["status"] == "completed"
                for row in final_120b
            ),
            "GPT-OSS-120B baseline is incomplete.",
        )

        for record in records:
            (
                rid,
                _,
                _,
                message,
                _,
                approved_hash,
                reasons,
            ) = record

            require(
                not reasons,
                f"{rid}: excluded record.",
            )

            _, payload = prepare_reference_payload(message)

            require(
                sha256(payload.encode("utf-8")).hexdigest()
                == approved_hash,
                f"{rid}: approved payload changed.",
            )

            result = classify_reference_message(
                message,
                detector=None,
                allow_external=False,
                prompt_version=VERSION,
                approved_payload_sha256=approved_hash,
                enable_prompt_injection_detection=False,
                model=MODEL_20B,
            )

            require(
                result.status == "external_disabled",
                f"{rid}: offline verification failed.",
            )

            require(
                result.attempts == 0,
                f"{rid}: unexpected provider attempt.",
            )

            require(
                result.injection_status == "SKIPPED",
                f"{rid}: injection configuration changed.",
            )

    require(
        network_attempts == 0,
        "Unexpected network attempts.",
    )

    distribution = Counter(
        record[4]["reference_label"]
        for record in records
    )

    require(
        distribution == {
            "FLAGGED": 5,
            "NOT_FLAGGED": 21,
            "UNCERTAIN": 2,
        },
        "Reference distribution changed.",
    )

    print("\nOFFLINE VERIFICATION: PASS")
    print("Approved records: 28")
    print("GPT-OSS-120B baseline: VERIFIED")
    print("GPT-OSS-20B payload verification: PASS")
    print("External API calls: 0")
    print("Network attempts: 0")

    return (
        records,
        original_120b,
        final_120b,
        attempts_120b,
        history_hashes,
    )


def predict(record):
    (
        rid,
        source,
        publisher,
        message,
        review,
        approved_hash,
        reasons,
    ) = record

    require(
        not reasons,
        f"{rid}: excluded record.",
    )

    result = classify_reference_message(
        message,
        detector=None,
        allow_external=True,
        prompt_version=VERSION,
        approved_payload_sha256=approved_hash,
        enable_prompt_injection_detection=False,
        model=MODEL_20B,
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
        "model": MODEL_20B,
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
        "Invalid session sequence.",
    )

    return directories


def capture_session_hashes(directories):
    hashes = {}

    for directory in directories:
        for filename in (
            "run_metadata.json",
            "predictions.jsonl",
            "session_report.json",
        ):
            path = directory / filename

            require(
                path.is_file(),
                f"Incomplete historical session: {path}",
            )

            hashes[str(path)] = live.file_hash(path)

    return hashes


def verify_session_hashes(hashes):
    for path, expected in hashes.items():
        require(
            live.file_hash(Path(path)) == expected,
            f"Historical GPT-OSS-20B artifact changed: {path}",
        )


def is_recoverable(row):
    return (
        row["status"] == "provider_failure"
        and row["failure_reason"] == "rate_limit_exceeded"
    )


def load_20b_history(records, history_hashes):
    record_index = {
        record[0]: record
        for record in records
    }

    current = {}
    all_attempts = []
    first_attempts = {}

    directories = session_directories()

    hashes = capture_session_hashes(directories)

    prior_hashes = {}

    for directory in directories:
        metadata = json.loads(
            (directory / "run_metadata.json").read_text(
                encoding="utf-8"
            )
        )

        require(
            metadata["model"] == MODEL_20B,
            "Historical model mismatch.",
        )

        require(
            metadata["prompt_version"] == VERSION
            and metadata["prompt_sha256"]
            == live.EXPECTED_PROMPT_SHA256,
            "Historical prompt mismatch.",
        )

        require(
            metadata["external_approval"] is True,
            "Historical approval missing.",
        )

        require(
            metadata["prompt_injection_detection_enabled"]
            is False,
            "Historical injection configuration mismatch.",
        )

        require(
            metadata["baseline_history_hashes"]
            == history_hashes,
            "GPT-OSS-120B history changed.",
        )

        require(
            metadata["previous_session_hashes"]
            == prior_hashes,
            "GPT-OSS-20B session hash chain mismatch.",
        )

        approved = metadata["approved_payload_hashes"]

        for rid, payload_hash in approved.items():
            require(
                rid in record_index
                and record_index[rid][5] == payload_hash,
                f"{rid}: historical payload mismatch.",
            )

        rows = live.read_jsonl(
            directory / "predictions.jsonl"
        )

        seen = set()

        for row in rows:
            rid = row["id"]

            require(
                rid not in seen and rid in approved,
                f"{rid}: invalid session prediction.",
            )

            record = record_index[rid]

            require(
                row["model"] == MODEL_20B
                and row["version"] == VERSION
                and row["injection_status"] == "SKIPPED",
                f"{rid}: prediction configuration mismatch.",
            )

            require(
                row["source"] == record[1]
                and row["publisher_label"] == record[2]
                and row["reference_label"]
                == record[4]["reference_label"],
                f"{rid}: prediction metadata mismatch.",
            )

            expected_flagged = {
                "FLAGGED": True,
                "NOT_FLAGGED": False,
                "UNCERTAIN": None,
            }[record[4]["reference_label"]]

            require(
                row["expected_flagged"] is expected_flagged,
                f"{rid}: expected label mismatch.",
            )

            if rid in current:
                require(
                    is_recoverable(current[rid]),
                    f"{rid}: non-recoverable result repeated.",
                )

            first_attempts.setdefault(rid, row)

            current[rid] = row
            all_attempts.append(row)
            seen.add(rid)

        prior_hashes.update(
            capture_session_hashes([directory])
        )

    verify_session_hashes(hashes)

    return (
        current,
        all_attempts,
        first_attempts,
        hashes,
    )


def select_pending(records, current):
    return [
        record
        for record in records
        if record[0] not in current
        or is_recoverable(current[record[0]])
    ]


def ordered_predictions(records, indexed):
    return [
        indexed[record[0]]
        for record in records
        if record[0] in indexed
    ]


def build_comparison(
    original_120b,
    final_120b,
    attempts_120b,
    final_20b,
    attempts_20b,
    first_20b,
):
    index_120b = {
        row["id"]: row
        for row in final_120b
    }

    index_20b = {
        row["id"]: row
        for row in final_20b
    }

    require(
        len(final_20b) == len(index_20b) == 28,
        "Incomplete GPT-OSS-20B evaluation.",
    )

    require(
        set(index_120b) == set(index_20b),
        "Paired record IDs differ.",
    )

    paired = []

    for rid, row_120b in index_120b.items():
        row_20b = index_20b[rid]

        require(
            row_120b["reference_label"]
            == row_20b["reference_label"],
            f"{rid}: reference label mismatch.",
        )

        paired.append({
            "id": rid,
            "reference_label": row_120b["reference_label"],
            "outcome_120b": live.outcome(row_120b),
            "outcome_20b": live.outcome(row_20b),
            "classification_120b": row_120b["classification"],
            "classification_20b": row_20b["classification"],
            "risk_120b": row_120b["risk"],
            "risk_20b": row_20b["risk"],
            "indicators_120b": row_120b["indicator_categories"],
            "indicators_20b": row_20b["indicator_categories"],
            "latency_120b_ms": row_120b["latency_ms"],
            "latency_20b_ms": row_20b["latency_ms"],
            "outcome_changed": (
                live.outcome(row_120b)
                != live.outcome(row_20b)
            ),
        })

    metrics_120b = live.metrics(final_120b)
    metrics_20b = live.metrics(final_20b)

    gates_120b = live.evaluate_gates(metrics_120b)
    gates_20b = live.evaluate_gates(metrics_20b)

    usage_120b = history.calculate_usage(attempts_120b)
    usage_20b = history.calculate_usage(attempts_20b)

    matched_completed = [
        rid
        for rid in index_120b
        if index_120b[rid]["status"] == "completed"
        and index_20b[rid]["status"] == "completed"
    ]

    latency_comparison = {
        "matched_completed_records": len(matched_completed),
    }

    if matched_completed:
        mean_120b = sum(
            index_120b[rid]["latency_ms"]
            for rid in matched_completed
        ) / len(matched_completed)

        mean_20b = sum(
            index_20b[rid]["latency_ms"]
            for rid in matched_completed
        ) / len(matched_completed)

        latency_comparison.update({
            "mean_120b_ms": mean_120b,
            "mean_20b_ms": mean_20b,
            "latency_reduction_percent": (
                (mean_120b - mean_20b) / mean_120b * 100
                if mean_120b > 0 else None
            ),
            "speedup": (
                mean_120b / mean_20b
                if mean_20b > 0 else None
            ),
        })

    return {
        "experiment": "9.3F",
        "records": 28,
        "binary_reference_records": 26,
        "uncertain_reference_records": 2,
        "prompt_version": VERSION,
        "prompt_sha256": live.EXPECTED_PROMPT_SHA256,
        "classification_results": {
            MODEL_120B: {
                "overall": metrics_120b,
                "quality_gates": gates_120b,
                "all_quality_gates_passed": all(
                    gates_120b.values()
                ),
                "first_attempt_metrics": live.metrics(
                    original_120b
                ),
                "cumulative_provider_usage": usage_120b,
            },
            MODEL_20B: {
                "overall": metrics_20b,
                "quality_gates": gates_20b,
                "all_quality_gates_passed": all(
                    gates_20b.values()
                ),
                "first_attempt_metrics": live.metrics(
                    first_20b
                ),
                "cumulative_provider_usage": usage_20b,
            },
        },
        "latency_comparison": latency_comparison,
        "paired_results": paired,
        "changed_outcomes": [
            row
            for row in paired
            if row["outcome_changed"]
        ],
        "cost_comparison": "PENDING_VERIFIED_PRICING",
        "model_selection": "PENDING_REVIEW",
        "semantic_grounding_review": "PENDING",
        "independent_evaluation": False,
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
        "Live execution requires explicit approval.",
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
        args.token_budget >= ESTIMATED_TOKENS_PER_RECORD,
        "Session token budget is too small.",
    )

    require(
        os.getenv("HF_HUB_OFFLINE")
        == os.getenv("TRANSFORMERS_OFFLINE")
        == "1",
        "Model offline variables required.",
    )

    logging.disable(logging.CRITICAL)

    (
        records,
        original_120b,
        final_120b,
        attempts_120b,
        history_hashes,
    ) = offline_preflight()

    (
        current,
        attempts_20b,
        first_attempts,
        session_hashes,
    ) = load_20b_history(
        records,
        history_hashes,
    )

    pending = select_pending(records, current)

    selected = pending[
        :min(
            args.max_records,
            args.token_budget
            // ESTIMATED_TOKENS_PER_RECORD,
        )
    ]

    metadata = {
        "experiment": "9.3F",
        "model": MODEL_20B,
        "baseline_model": MODEL_120B,
        "prompt_version": VERSION,
        "prompt_sha256": live.EXPECTED_PROMPT_SHA256,
        "baseline_history_hashes": history_hashes,
        "previous_session_hashes": session_hashes,
        "approved_payload_hashes": {
            record[0]: record[5]
            for record in selected
        },
        "records": len(records),
        "completed_records": sum(
            row["status"] == "completed"
            for row in current.values()
        ),
        "remaining_records": len(pending),
        "planned_initial_calls": len(selected),
        "selected_ids": [
            record[0]
            for record in selected
        ],
        "estimated_session_tokens": (
            len(selected)
            * ESTIMATED_TOKENS_PER_RECORD
        ),
        "session_token_budget": args.token_budget,
        "delay_seconds": args.delay,
        "external_approval": args.approve_external,
        "prompt_injection_detection_enabled": False,
        "production_approved": False,
    }

    print("\nMODEL COMPARISON PREFLIGHT")
    print(json.dumps(metadata, indent=2))

    if not args.live:
        print("\nGPT-OSS-20B PREFLIGHT: PASS")
        print("External API calls: 0")
        return

    if selected:
        from dotenv import load_dotenv

        load_dotenv()

        require(
            bool(os.getenv("GROQ_API_KEY")),
            "Missing GROQ_API_KEY.",
        )

        session_number = len(session_directories()) + 1

        session_dir = (
            OUT / f"session_{session_number:04d}"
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

        session_rows = []
        stop_reason = None
        started = time.perf_counter()

        with (
            session_dir / "predictions.jsonl"
        ).open("x", encoding="utf-8") as file:

            for index, record in enumerate(
                selected,
                start=1,
            ):
                verify_integrity(history_hashes)
                verify_session_hashes(session_hashes)

                usage = history.calculate_usage(
                    session_rows
                )

                if (
                    usage["total_reported_tokens"]
                    + ESTIMATED_TOKENS_PER_RECORD
                    > args.token_budget
                ):
                    stop_reason = "session_token_budget"
                    break

                row = predict(record)

                file.write(
                    json.dumps(row, allow_nan=False)
                    + "\n"
                )

                file.flush()
                os.fsync(file.fileno())

                session_rows.append(row)
                attempts_20b.append(row)

                current[row["id"]] = row

                first_attempts.setdefault(
                    row["id"],
                    row,
                )

                print(
                    f"[{index}/{len(selected)}] "
                    f"{row['id']} | "
                    f"{row['status']} | "
                    f"{row['classification']} | "
                    f"{row['latency_ms']:.2f} ms",
                    flush=True,
                )

                if row["http_status"] in {401, 403}:
                    stop_reason = (
                        "provider_authentication_failure"
                    )

                elif (
                    row["failure_reason"]
                    == "rate_limit_exceeded"
                    or row["http_status"] == 429
                ):
                    stop_reason = "provider_rate_limit"

                elif row["status"] in {
                    "approval_mismatch",
                    "screening_failure",
                    "invalid_input",
                    "missing_api_key",
                    "blocked_injection",
                    "guardrail_failure",
                }:
                    stop_reason = "safety_failure"

                elif row["status"] == "provider_failure":
                    stop_reason = "provider_failure"

                if stop_reason:
                    print(
                        f"Session stopped: {stop_reason}"
                    )
                    break

                if index < len(selected):
                    time.sleep(args.delay)

        verify_integrity(history_hashes)
        verify_session_hashes(session_hashes)

        remaining = select_pending(records, current)

        session_report = {
            "session": session_number,
            "model": MODEL_20B,
            "executed_records": len(session_rows),
            "successful_records": sum(
                row["status"] == "completed"
                for row in session_rows
            ),
            "total_completed_records": sum(
                row["status"] == "completed"
                for row in current.values()
            ),
            "remaining_records": len(remaining),
            "remaining_ids": [
                record[0]
                for record in remaining
            ],
            "stop_reason": stop_reason,
            "session_usage": history.calculate_usage(
                session_rows
            ),
            "cumulative_usage": history.calculate_usage(
                attempts_20b
            ),
            "elapsed_seconds": (
                time.perf_counter() - started
            ),
        }

        live.write_json(
            session_dir / "session_report.json",
            session_report,
        )

        print("\nSESSION REPORT")
        print(json.dumps(session_report, indent=2))

        if stop_reason in {
            "safety_failure",
            "provider_authentication_failure",
        }:
            raise SystemExit(
                "Resolve the safety or authentication "
                "failure before continuing."
            )

    remaining = select_pending(records, current)

    if remaining:
        print(
            f"\nRemaining evaluation records: "
            f"{len(remaining)}"
        )
        print(
            "Run the same live command again "
            "to continue evaluation."
        )
        return

    final_20b = ordered_predictions(
        records,
        current,
    )

    first_20b = ordered_predictions(
        records,
        first_attempts,
    )

    verify_integrity(history_hashes)

    report = build_comparison(
        original_120b,
        final_120b,
        attempts_120b,
        final_20b,
        attempts_20b,
        first_20b,
    )

    report_path = OUT / "comparative_report.json"

    if report_path.exists():
        existing = json.loads(
            report_path.read_text(encoding="utf-8")
        )

        require(
            existing == report,
            "Existing comparative report differs.",
        )

    else:
        live.write_json(report_path, report)

    print("\n" + "=" * 65)
    print("EXPERIMENT 9.3F — MODEL COMPARISON")
    print("=" * 65)

    print(json.dumps(
        report["classification_results"],
        indent=2,
    ))

    print("\nLATENCY COMPARISON")

    print(json.dumps(
        report["latency_comparison"],
        indent=2,
    ))

    print(f"\nResults saved to: {report_path}")


if __name__ == "__main__":
    main()