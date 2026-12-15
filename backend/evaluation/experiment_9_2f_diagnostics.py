
import argparse
import json
import logging
import os
import time
from pathlib import Path

from dotenv import load_dotenv

from backend.evaluation import (
    experiment_9_2e_live_comparison as baseline,
)

OUT = Path(
    "backend/evaluation/results/real_world/"
    "experiment_9_2f_diagnostics"
)

TARGET_IDS = {
    "SS-REVIEW-003",
    "SS-REVIEW-030",
}


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--live",
        action="store_true",
    )
    parser.add_argument(
        "--approve-external",
        action="store_true",
    )

    args = parser.parse_args()

    baseline.require(
        args.live == args.approve_external,
        "Live execution requires explicit approval.",
    )

    baseline.require(
        os.getenv("HF_HUB_OFFLINE") == "1"
        and os.getenv("TRANSFORMERS_OFFLINE") == "1",
        "Offline model configuration required.",
    )

    if args.live:
        baseline.require(
            not OUT.exists(),
            "Diagnostic output already exists.",
        )

    logging.disable(logging.CRITICAL)

    records = baseline.preflight()

    selected = [
        record
        for record in records
        if record[0] in TARGET_IDS
    ]

    baseline.require(
        len(selected) == 2
        and {record[0] for record in selected} == TARGET_IDS,
        "Diagnostic record selection mismatch.",
    )

    summary = {
        "experiment": "9.2F.2",
        "offline_verification": "PASS",
        "selected_records": sorted(TARGET_IDS),
        "planned_initial_api_calls": len(selected),
        "prompt_version": "v2_reference",
        "prompt_injection_detection_enabled": False,
        "live_requested": args.live,
        "production_approved": False,
    }

    print(json.dumps(summary, indent=2))

    if not args.live:
        return

    load_dotenv()

    baseline.require(
        bool(os.getenv("GROQ_API_KEY")),
        "Missing API key.",
    )

    OUT.mkdir(
        parents=True,
        exist_ok=False,
        mode=0o700,
    )

    results = []

    with (OUT / "predictions.jsonl").open(
        "x", encoding="utf-8"
    ) as output:

        for index, record in enumerate(selected):
            baseline.verify_hashes()
            baseline.verify_prompt()

            result = baseline.predict(record)

            output.write(
                json.dumps(
                    result,
                    ensure_ascii=True,
                    allow_nan=False,
                ) + "\n"
            )

            output.flush()
            os.fsync(output.fileno())

            results.append(result)

            print(json.dumps(result, indent=2))

            baseline.require(
                result["failure_reason"] not in {
                    "approval_mismatch",
                    "screening_failure",
                    "invalid_input",
                    "missing_api_key",
                },
                "Execution safety check failed.",
            )

            baseline.require(
                result["http_status"] not in {401, 403},
                "Provider authorization failed.",
            )

            if index < len(selected) - 1:
                time.sleep(20)

    baseline.verify_hashes()
    baseline.verify_prompt()

    report = {
        **summary,
        "completed": sum(
            row["status"] == "completed"
            for row in results
        ),
        "provider_attempts": sum(
            row["attempts"]
            for row in results
        ),
        "results": results,
        "independent_evaluation": False,
        "original_results_modified": False,
    }

    with (OUT / "diagnostic_report.json").open(
        "x", encoding="utf-8"
    ) as output:
        json.dump(
            report,
            output,
            indent=2,
            allow_nan=False,
        )

    print("\nDIAGNOSTIC REPORT")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
