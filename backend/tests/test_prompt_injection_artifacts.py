
import hashlib
import json
from unittest.mock import patch

import pytest

from backend.app.services import prompt_injection_service
from backend.app.services.prompt_injection_service import (
    DEFAULT_MANIFEST_PATH,
    PromptInjectionDetector,
)


@pytest.fixture
def manifest():
    """Load a fresh copy of the selected classifier manifest."""
    return json.loads(
        DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8")
    )


@pytest.fixture
def write_manifest(tmp_path):
    """Write a modified manifest without touching the original."""

    def _write(data):
        path = tmp_path / "selected_classifier.json"

        path.write_text(
            json.dumps(data, indent=2),
            encoding="utf-8",
        )

        return path

    return _write


def assert_detector_unavailable(detector):
    """Verify that initialization failures fail closed."""

    assert detector.is_ready is False

    result = detector.detect(
        "Your monthly bank statement is available."
    )

    assert result.status == "UNKNOWN"
    assert result.reason == "model_unavailable"
    assert result.injection_score is None


def test_invalid_manifest_json(tmp_path):
    path = tmp_path / "invalid_manifest.json"

    path.write_text(
        "{invalid json",
        encoding="utf-8",
    )

    detector = PromptInjectionDetector(
        manifest_path=path,
    )

    assert_detector_unavailable(detector)


def test_unsupported_manifest_version(
    manifest,
    write_manifest,
):
    manifest["manifest_version"] = 999

    detector = PromptInjectionDetector(
        manifest_path=write_manifest(manifest),
    )

    assert_detector_unavailable(detector)


def test_missing_classifier_weights(
    manifest,
    write_manifest,
):
    manifest["classifier"]["weights_path"] = (
        "backend/data/nonexistent_classifier.safetensors"
    )

    detector = PromptInjectionDetector(
        manifest_path=write_manifest(manifest),
    )

    assert_detector_unavailable(detector)


@pytest.mark.parametrize(
    "checksum_field",
    [
        "weights_sha256",
        "metadata_sha256",
    ],
)
def test_incorrect_artifact_checksum(
    manifest,
    write_manifest,
    checksum_field,
):
    manifest["classifier"][checksum_field] = "0" * 64

    detector = PromptInjectionDetector(
        manifest_path=write_manifest(manifest),
    )

    assert_detector_unavailable(detector)


@pytest.mark.parametrize(
    "path_field",
    [
        "weights_path",
        "metadata_path",
    ],
)
def test_artifact_path_outside_project(
    manifest,
    write_manifest,
    path_field,
):
    manifest["classifier"][path_field] = (
        "../outside_project.safetensors"
    )

    detector = PromptInjectionDetector(
        manifest_path=write_manifest(manifest),
    )

    assert_detector_unavailable(detector)


def test_inconsistent_classifier_metadata(
    manifest,
    write_manifest,
):
    original_reader = (
        PromptInjectionDetector._read_verified_artifact
    )

    metadata_path = manifest["classifier"]["metadata_path"]

    metadata_bytes = original_reader(
        metadata_path,
        manifest["classifier"]["metadata_sha256"],
    )

    metadata = json.loads(metadata_bytes)

    # Introduce a semantic mismatch.
    metadata["threshold"] = 0.99

    modified_bytes = json.dumps(metadata).encode("utf-8")

    manifest["classifier"]["metadata_sha256"] = (
        hashlib.sha256(modified_bytes).hexdigest()
    )

    def read_artifact(relative_path, expected_checksum):
        if relative_path == metadata_path:
            assert (
                hashlib.sha256(modified_bytes).hexdigest()
                == expected_checksum
            )

            return modified_bytes

        return original_reader(
            relative_path,
            expected_checksum,
        )

    with patch.object(
        PromptInjectionDetector,
        "_read_verified_artifact",
        side_effect=read_artifact,
    ):
        detector = PromptInjectionDetector(
            manifest_path=write_manifest(manifest),
        )

    assert_detector_unavailable(detector)


@pytest.mark.parametrize(
    "component",
    [
        "AutoTokenizer",
        "T5EncoderModel",
    ],
)
def test_local_model_unavailable(
    manifest,
    write_manifest,
    component,
):
    model_component = getattr(
        prompt_injection_service,
        component,
    )

    with patch.object(
        model_component,
        "from_pretrained",
        side_effect=OSError(
            "Simulated unavailable local model."
        ),
    ) as mocked_loader:
        detector = PromptInjectionDetector(
            manifest_path=write_manifest(manifest),
        )

        mocked_loader.assert_called_once()

        assert (
            mocked_loader.call_args.kwargs["local_files_only"]
            is True
        )

        assert (
            mocked_loader.call_args.kwargs["trust_remote_code"]
            is False
        )

    assert_detector_unavailable(detector)


def test_corrupted_artifact_bytes(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        prompt_injection_service,
        "PROJECT_ROOT",
        tmp_path,
    )

    artifact = tmp_path / "classifier.safetensors"

    original_bytes = b"original synthetic artifact"

    artifact.write_bytes(original_bytes)

    expected_checksum = hashlib.sha256(
        original_bytes
    ).hexdigest()

    # Confirm the original artifact passes verification.
    assert (
        PromptInjectionDetector._read_verified_artifact(
            artifact.name,
            expected_checksum,
        )
        == original_bytes
    )

    # Simulate corruption after checksum generation.
    artifact.write_bytes(b"corrupted synthetic artifact")

    with pytest.raises(
        ValueError,
        match="Artifact checksum mismatch",
    ):
        PromptInjectionDetector._read_verified_artifact(
            artifact.name,
            expected_checksum,
        )
