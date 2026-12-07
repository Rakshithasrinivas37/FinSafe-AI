import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from backend.app.schemas.privacy_evaluation import (
    PrivacyEvaluationRecord,
)
from backend.app.services.privacy.redaction_service import (
    apply_redaction,
    collect_redaction_spans,
)
from backend.app.services.url_analysis.url_context_service import (
    prepare_url_contexts,
)
from backend.app.services.url_analysis.url_detection_service import (
    detect_message_urls,
)
from backend.evaluation.privacy_metrics import (
    DatasetPrivacyMetrics,
    MessagePrivacyMetrics,
    aggregate_privacy_metrics,
    evaluate_message_privacy,
)


@dataclass(frozen=True)
class RecordEvaluationResult:
    record_id: str
    category: str
    metrics: MessagePrivacyMetrics


def load_dataset(
    dataset_path: Path,
) -> list[PrivacyEvaluationRecord]:
    """Load and validate privacy evaluation records."""

    records: list[PrivacyEvaluationRecord] = []
    seen_ids: set[str] = set()

    with dataset_path.open(
        mode="r",
        encoding="utf-8",
    ) as dataset_file:

        for line_number, line in enumerate(
            dataset_file,
            start=1,
        ):
            if not line.strip():
                continue

            try:
                record = (
                    PrivacyEvaluationRecord.model_validate_json(
                        line
                    )
                )
            except ValueError:
                raise ValueError(
                    f"Invalid evaluation record at "
                    f"line {line_number}"
                ) from None

            if record.id in seen_ids:
                raise ValueError(
                    f"Duplicate record ID: {record.id}"
                )

            seen_ids.add(record.id)
            records.append(record)

    if not records:
        raise ValueError("Evaluation dataset is empty")

    return records


def evaluate_record(
    record: PrivacyEvaluationRecord,
) -> MessagePrivacyMetrics:
    """Execute privacy evaluation for one record."""

    spans = collect_redaction_spans(
        record.message
    )

    redacted_message = apply_redaction(
        record.message,
        spans,
    )

    url_results = detect_message_urls(
        record.message
    )

    actual_url_contexts = prepare_url_contexts(
        url_results
    )

    return evaluate_message_privacy(
        record=record,
        spans=spans,
        redacted_message=redacted_message,
        actual_url_contexts=actual_url_contexts,
    )


def evaluate_dataset(
    records: list[PrivacyEvaluationRecord],
) -> list[RecordEvaluationResult]:
    """Evaluate all records in the dataset."""

    results: list[RecordEvaluationResult] = []

    for record in records:
        metrics = evaluate_record(record)

        results.append(
            RecordEvaluationResult(
                record_id=record.id,
                category=record.category,
                metrics=metrics,
            )
        )

    return results


def aggregate_by_category(
    results: list[RecordEvaluationResult],
) -> dict[str, DatasetPrivacyMetrics]:
    """Aggregate privacy metrics by category."""

    grouped_results: dict[
        str, list[MessagePrivacyMetrics]
    ] = defaultdict(list)

    for result in results:
        grouped_results[result.category].append(
            result.metrics
        )

    return {
        category: aggregate_privacy_metrics(metrics)
        for category, metrics in grouped_results.items()
    }


def format_percentage(value: float | None) -> str:
    """Format a metric or indicate that it is undefined."""

    if value is None:
        return "N/A"

    return f"{value:.2%}"


def print_metrics(
    title: str,
    metrics: DatasetPrivacyMetrics,
) -> None:
    """Print aggregated privacy evaluation metrics."""

    print(f"\n{title}")
    print("=" * 60)

    print("Total messages:", metrics.total_messages)
    print("Sensitive messages:", metrics.sensitive_messages)
    print("Leaked messages:", metrics.leaked_messages)

    print(
        "Sensitive characters:",
        metrics.total_sensitive_characters,
    )
    print(
        "Redacted sensitive characters:",
        metrics.redacted_sensitive_characters,
    )
    print(
        "Leaked sensitive characters:",
        metrics.leaked_sensitive_characters,
    )

    print("-" * 60)

    metric_values = {
        "Sensitive character recall":
            metrics.sensitive_character_recall,
        "Complete entity recall":
            metrics.complete_entity_recall,
        "Message leakage rate":
            metrics.message_leakage_rate,
        "Context preservation rate":
            metrics.context_preservation_rate,
        "Over-redaction rate":
            metrics.over_redaction_rate,
        "Exact match accuracy":
            metrics.exact_match_accuracy,
        "URL context recall":
            metrics.url_context_recall,
        "URL context precision":
            metrics.url_context_precision,
        "URL context exact match accuracy":
            metrics.url_context_exact_match_accuracy,
    }

    for name, value in metric_values.items():
        print(f"{name}: {format_percentage(value)}")


def get_failure_reasons(
    metrics: MessagePrivacyMetrics,
) -> list[str]:
    """Identify evaluation failures for a message."""

    reasons: list[str] = []

    if metrics.has_leakage:
        reasons.append("sensitive_information_leakage")

    if metrics.over_redacted_characters > 0:
        reasons.append("over_redaction")

    if (
        metrics.preserved_context_phrases
        < metrics.total_context_phrases
    ):
        reasons.append("context_loss")

    if not metrics.exact_match:
        reasons.append("redaction_output_mismatch")

    if (
        metrics.has_url_contexts
        and not metrics.url_context_exact_match
    ):
        reasons.append("url_context_mismatch")

    return reasons


def print_failures(
    results: list[RecordEvaluationResult],
) -> None:
    """Print failed record IDs and failure reasons."""

    print("\nFAILED RECORDS")
    print("=" * 60)

    failed_count = 0

    for result in results:
        reasons = get_failure_reasons(result.metrics)

        if not reasons:
            continue

        failed_count += 1

        print(
            f"{result.record_id} | "
            f"{result.category} | "
            f"{', '.join(reasons)}"
        )

    print("-" * 60)
    print("Total failed records:", failed_count)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate FinSafe AI privacy protection"
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(
            "backend/data/evaluation/privacy_messages.jsonl"
        ),
        help="Path to the privacy evaluation dataset",
    )

    args = parser.parse_args()

    records = load_dataset(args.dataset)

    results = evaluate_dataset(records)

    overall_metrics = aggregate_privacy_metrics(
        [result.metrics for result in results]
    )

    print_metrics(
        title="OVERALL PRIVACY METRICS",
        metrics=overall_metrics,
    )

    category_metrics = aggregate_by_category(results)

    for category, metrics in sorted(
        category_metrics.items()
    ):
        print_metrics(
            title=f"CATEGORY: {category.upper()}",
            metrics=metrics,
        )

    print_failures(results)


if __name__ == "__main__":
    main()