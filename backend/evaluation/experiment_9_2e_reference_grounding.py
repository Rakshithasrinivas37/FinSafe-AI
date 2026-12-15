"""Experiment 9.2E: Reference-based evidence grounding."""

import csv
import json
import logging
import os
import socket
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from backend.evaluation import (
    experiment_9_2c_live_comparison as baseline,
)

EXPERIMENT_ID = "9.2E"

OUT = Path(
    "backend/data/evaluation/real_world/processed/"
    "experiment_9_2e"
)

require = baseline.require


def digest(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def file_hash(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    require(bool(rows), "Cannot write empty records.")

    with path.open(
        "x",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0]),
        )
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(
            data,
            handle,
            indent=2,
            ensure_ascii=True,
            allow_nan=False,
        )


def prepare():
    require(
        not OUT.exists(),
        "Experiment output already exists.",
    )

    records = baseline.preflight()

    require(
        len(records) == 34,
        "Unexpected evaluation record count.",
    )

    network_attempts = []
    manifest = []
    review_rows = []

    def deny(*args, **kwargs):
        network_attempts.append(1)
        raise RuntimeError(
            "Network forbidden during preparation."
        )

    with (
        patch.object(socket.socket, "connect", deny),
        patch.object(socket.socket, "connect_ex", deny),
        patch.object(socket.socket, "sendto", deny),
        patch.object(socket, "getaddrinfo", deny),
    ):
        from backend.app.guardrails.reference_payload_guardrail import (
            prepare_reference_payload,
        )
        from backend.app.services.llm.reference_classification_prompts import (
            get_reference_prompt_sha256,
        )
        from backend.app.services.reference_classification_service import (
            MODEL,
            classify_reference_message,
        )

        prompt_hash = get_reference_prompt_sha256()

        for record in records:
            (
                rid,
                source,
                publisher,
                message,
                review,
                previous_hash,
                reasons,
            ) = record

            require(
                not reasons,
                f"Record no longer eligible: {rid}",
            )

            screened, payload = prepare_reference_payload(
                message
            )

            payload_hash = digest(payload)
            data = json.loads(payload)

            require(
                payload_hash != previous_hash,
                f"Reference payload unchanged: {rid}",
            )

            require(
                data["message"] == screened,
                f"Screened message mismatch: {rid}",
            )

            candidates = data["evidence_candidates"]

            require(
                bool(candidates),
                f"No evidence candidates: {rid}",
            )

            for candidate in candidates:
                require(
                    candidate["text"] == screened[
                        candidate["start"]:candidate["end"]
                    ],
                    f"Evidence integrity failure: {rid}",
                )

            result = classify_reference_message(
                message,
                detector=None,
                allow_external=False,
                approved_payload_sha256=payload_hash,
                enable_prompt_injection_detection=False,
            )

            require(
                result.status == "external_disabled",
                f"Offline verification failed: {rid}",
            )

            require(
                result.injection_status == "SKIPPED",
                f"Unexpected injection status: {rid}",
            )

            require(
                result.attempts == 0,
                f"Provider attempt detected: {rid}",
            )

            manifest.append({
                "id": rid,
                "source": source,
                "publisher_label": publisher,
                "reference_label": review["reference_label"],
                "text_sha256": digest(message),
                "screened_sha256": digest(screened),
                "previous_payload_sha256": previous_hash,
                "reference_payload_sha256": payload_hash,
                "candidate_count": len(candidates),
                "payload_bytes": len(
                    payload.encode("utf-8")
                ),
                "offline_status": result.status,
                "injection_status": result.injection_status,
                "attempts": result.attempts,
            })

            review_rows.append({
                "id": rid,
                "reference_payload_sha256": payload_hash,
                "reference_payload": payload,
                "privacy_review": "PENDING",
                "external_approval": "PENDING",
                "review_notes": "",
            })

    require(
        not network_attempts,
        "Network activity detected.",
    )

    baseline.verify_hashes()

    OUT.mkdir(
        parents=True,
        exist_ok=False,
        mode=0o700,
    )

    manifest_path = OUT / "reference_manifest.csv"
    review_path = OUT / "reference_local_review.csv"

    write_csv(manifest_path, manifest)
    write_csv(review_path, review_rows)

    summary = {
        "experiment": EXPERIMENT_ID,
        "model": MODEL,
        "prompt_version": "v2_reference",
        "prompt_sha256": prompt_hash,
        "records": len(manifest),
        "total_evidence_candidates": sum(
            row["candidate_count"]
            for row in manifest
        ),
        "maximum_candidates_per_message": max(
            row["candidate_count"]
            for row in manifest
        ),
        "average_candidates_per_message": round(
            sum(
                row["candidate_count"]
                for row in manifest
            ) / len(manifest),
            4,
        ),
        "maximum_payload_bytes": max(
            row["payload_bytes"]
            for row in manifest
        ),
        "average_payload_bytes": round(
            sum(
                row["payload_bytes"]
                for row in manifest
            ) / len(manifest),
            4,
        ),
        "manifest_sha256": file_hash(manifest_path),
        "initial_review_sha256": file_hash(review_path),
        "offline_verification": "PASS",
        "external_attempts": 0,
        "network_attempts": len(network_attempts),
        "privacy_review_complete": False,
        "external_approved_records": 0,
        "prompt_injection_detection_enabled": False,
        "baseline_modified": False,
        "live_approved": False,
        "production_approved": False,
        "status": "PREPARED_PENDING_APPROVAL",
    }

    write_json(
        OUT / "preparation_summary.json",
        summary,
    )

    print(json.dumps(summary, indent=2))


def main():
    require(
        os.getenv("HF_HUB_OFFLINE") == "1"
        and os.getenv("TRANSFORMERS_OFFLINE") == "1",
        "Set model offline environment variables.",
    )

    logging.disable(logging.CRITICAL)

    prepare()


if __name__ == "__main__":
    main()