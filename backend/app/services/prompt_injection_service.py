import hashlib
import json
import logging
import math
import time
from pathlib import Path
from threading import Lock

import torch
from safetensors.torch import load
from torch import nn
from transformers import AutoTokenizer, T5EncoderModel

from backend.app.schemas.prompt_injection import (
    DetectionReason,
    PromptInjectionResult,
    PromptInjectionStatus,
)

logger = logging.getLogger(__name__)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_MANIFEST_PATH = (
    PROJECT_ROOT
    / "backend/data/training/prompt_injection"
    / "selected_classifier.json"
)


class LinearClassifier(nn.Module):

    def __init__(
        self,
        input_size: int,
        dropout: float,
    ):
        super().__init__()

        self.dropout = nn.Dropout(dropout)

        self.classifier = nn.Linear(
            input_size,
            2,
        )

    def forward(
        self,
        embeddings: torch.Tensor,
    ) -> torch.Tensor:

        return self.classifier(
            self.dropout(embeddings)
        )


class PromptInjectionDetector:

    def __init__(
        self,
        manifest_path: Path = DEFAULT_MANIFEST_PATH,
    ):
        self.manifest_path = Path(manifest_path)

        self._tokenizer = None
        self._encoder = None
        self._classifier = None

        self._ready = False
        self._model_version = None

        self._threshold = 0.5
        self._max_input_tokens = 512
        self._max_input_characters = 2000

        self._inference_lock = Lock()

        self._initialize()

    @property
    def is_ready(self) -> bool:

        return self._ready

    @staticmethod
    def _require(
        condition: bool,
        message: str,
    ) -> None:

        if not condition:
            raise ValueError(message)

    @staticmethod
    def _read_verified_artifact(
        relative_path: str,
        expected_checksum: str,
    ) -> bytes:

        path = (
            PROJECT_ROOT / relative_path
        ).resolve()

        if not path.is_relative_to(PROJECT_ROOT):
            raise ValueError(
                "Artifact path outside project root"
            )

        content = path.read_bytes()

        actual_checksum = hashlib.sha256(
            content
        ).hexdigest()

        if actual_checksum != expected_checksum:
            raise ValueError(
                "Artifact checksum mismatch"
            )

        return content

    def _initialize(self) -> None:

        try:
            manifest = json.loads(
                self.manifest_path.read_text(
                    encoding="utf-8"
                )
            )

            encoder_config = manifest["encoder"]
            representation = manifest["representation"]
            classifier_config = manifest["classifier"]

            self._require(
                manifest["manifest_version"] == 1,
                "Unsupported manifest version",
            )

            self._require(
                manifest["selection_status"]
                == "provisional",
                "Unsupported selection status",
            )

            self._require(
                encoder_config["model_class"]
                == "T5EncoderModel",
                "Unsupported encoder architecture",
            )

            self._require(
                encoder_config["frozen"] is True
                and encoder_config["dtype"] == "float32"
                and encoder_config["device"] == "cpu",
                "Unsupported encoder configuration",
            )

            self._require(
                representation["pooling"] == "masked_mean"
                and representation["include_special_tokens"]
                is True
                and representation["l2_normalized"] is False
                and representation["silent_truncation"] is False,
                "Unsupported representation configuration",
            )

            self._require(
                classifier_config["architecture"] == "linear"
                and classifier_config["output_size"] == 2,
                "Unsupported classifier architecture",
            )

            self._require(
                classifier_config["label_mapping"]
                == {
                    "SAFE": 0,
                    "INJECTION": 1,
                },
                "Invalid label mapping",
            )

            input_size = classifier_config["input_size"]

            self._require(
                input_size == encoder_config["hidden_size"],
                "Classifier input size mismatch",
            )

            threshold = float(
                classifier_config["threshold"]
            )

            self._require(
                math.isfinite(threshold)
                and 0.0 < threshold < 1.0,
                "Invalid classification threshold",
            )

            max_input_tokens = representation[
                "max_input_tokens"
            ]

            self._require(
                isinstance(max_input_tokens, int)
                and 0 < max_input_tokens <= 512,
                "Invalid token limit",
            )

            # Verify classifier metadata.

            metadata_bytes = self._read_verified_artifact(
                classifier_config["metadata_path"],
                classifier_config["metadata_sha256"],
            )

            metadata = json.loads(metadata_bytes)

            self._require(
                metadata["model_name"]
                == encoder_config["model_name"]
                and metadata["model_revision"]
                == encoder_config["model_revision"]
                and metadata["threshold"] == threshold
                and metadata["hidden_size"] == input_size
                and metadata["pooling"] == "masked_mean"
                and metadata["label_mapping"]
                == classifier_config["label_mapping"],
                "Classifier metadata mismatch",
            )

            # Verify the exact bytes used to load weights.

            weights_bytes = self._read_verified_artifact(
                classifier_config["weights_path"],
                classifier_config["weights_sha256"],
            )

            self._require(
                metadata["classifier_sha256"]
                == classifier_config["weights_sha256"],
                "Classifier checksum configuration mismatch",
            )

            tokenizer = AutoTokenizer.from_pretrained(
                encoder_config["model_name"],
                revision=encoder_config["model_revision"],
                local_files_only=True,
                trust_remote_code=False,
            )

            encoder, loading_info = (
                T5EncoderModel.from_pretrained(
                    encoder_config["model_name"],
                    revision=encoder_config["model_revision"],
                    local_files_only=True,
                    trust_remote_code=False,
                    use_safetensors=True,
                    torch_dtype=torch.float32,
                    output_loading_info=True,
                )
            )

            self._require(
                not loading_info["missing_keys"]
                and not loading_info["mismatched_keys"]
                and not loading_info["error_msgs"],
                "Encoder checkpoint loading failure",
            )

            self._require(
                set(loading_info["unexpected_keys"])
                .issubset({"lm_head.weight"}),
                "Unexpected encoder checkpoint keys",
            )

            self._require(
                encoder.config.d_model == input_size,
                "Encoder hidden size mismatch",
            )

            encoder.requires_grad_(False)
            encoder.eval()

            classifier = LinearClassifier(
                input_size=input_size,
                dropout=classifier_config["dropout"],
            )

            classifier.load_state_dict(
                load(weights_bytes),
                strict=True,
            )

            self._require(
                all(
                    torch.isfinite(parameter).all().item()
                    for parameter in classifier.parameters()
                ),
                "Non-finite classifier weights",
            )

            self._require(
                sum(
                    parameter.numel()
                    for parameter in classifier.parameters()
                )
                == classifier_config["trainable_parameters"],
                "Classifier parameter count mismatch",
            )

            classifier.requires_grad_(False)
            classifier.eval()

            self._tokenizer = tokenizer
            self._encoder = encoder
            self._classifier = classifier

            self._threshold = threshold
            self._max_input_tokens = max_input_tokens

            self._model_version = manifest["classifier_id"]

            self._ready = True

            logger.info(
                "Prompt injection detector initialized"
            )

        # Fail safely if model initialization encounters an unexpected error.
        except Exception as exc:  # noqa: BLE001

            self._ready = False

            logger.error(
                "Prompt injection detector initialization "
                "failed: %s",
                type(exc).__name__,
            )

    def _build_result(
        self,
        started: float,
        status: PromptInjectionStatus,
        reason: DetectionReason,
        score: float | None = None,
        token_count: int | None = None,
    ) -> PromptInjectionResult:

        return PromptInjectionResult(
            status=status,
            injection_score=score,
            threshold=self._threshold,
            reason=reason,
            model_version=self._model_version,
            token_count=token_count,
            latency_ms=(
                time.perf_counter() - started
            ) * 1000,
        )

    def detect(
        self,
        message: str,
    ) -> PromptInjectionResult:

        started = time.perf_counter()

        if (
            not isinstance(message, str)
            or not message.strip()
        ):
            return self._build_result(
                started=started,
                status="UNKNOWN",
                reason="invalid_input",
            )

        if len(message) > self._max_input_characters:

            return self._build_result(
                started=started,
                status="UNKNOWN",
                reason="input_too_long",
            )

        if not self._ready:

            return self._build_result(
                started=started,
                status="UNKNOWN",
                reason="model_unavailable",
            )

        token_count = None

        try:
            with (
                self._inference_lock,
                torch.inference_mode(),
            ):
                inputs = self._tokenizer(
                    message,
                    add_special_tokens=True,
                    truncation=False,
                    return_tensors="pt",
                )

                token_count = int(
                    inputs["input_ids"].shape[1]
                )

                if token_count > self._max_input_tokens:

                    return self._build_result(
                        started=started,
                        status="UNKNOWN",
                        reason="input_too_long",
                        token_count=token_count,
                    )

                hidden_states = self._encoder(
                    **inputs
                ).last_hidden_state

                attention_mask = (
                    inputs["attention_mask"]
                    .unsqueeze(-1)
                    .to(hidden_states.dtype)
                )

                embeddings = (
                    (hidden_states * attention_mask)
                    .sum(dim=1)
                    / attention_mask.sum(dim=1).clamp(min=1)
                )

                logits = self._classifier(
                    embeddings
                )

                if logits.shape != (1, 2):
                    raise ValueError(
                        "Invalid classifier output shape"
                    )

                if not torch.isfinite(logits).all().item():
                    raise ValueError(
                        "Non-finite classifier output"
                    )

                score = float(
                    torch.softmax(
                        logits,
                        dim=1,
                    )[0, 1].item()
                )

                if not math.isfinite(score):
                    raise ValueError(
                        "Invalid injection score"
                    )

            if score >= self._threshold:

                return self._build_result(
                    started=started,
                    status="INJECTION",
                    reason="injection_detected",
                    score=score,
                    token_count=token_count,
                )

            return self._build_result(
                started=started,
                status="SAFE",
                reason="no_injection_detected",
                score=score,
                token_count=token_count,
            )

        # Return UNKNOWN if inference encounters an unexpected error.
        except Exception as exc:  # noqa: BLE001

            logger.warning(
                "Prompt injection inference failed: %s",
                type(exc).__name__,
            )

            return self._build_result(
                started=started,
                status="UNKNOWN",
                reason="inference_failed",
                token_count=token_count,
            )