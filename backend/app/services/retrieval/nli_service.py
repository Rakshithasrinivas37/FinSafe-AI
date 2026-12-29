"""Local experimental sentence-pair NLI. No provider API or generation."""
import json
import math
import os
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from backend.app.services.retrieval.document_loader import require, unique_object
from backend.app.services.retrieval.embedding_service import file_sha256

MODEL_ID = "cross-encoder/nli-MiniLM2-L6-H768"
MODEL_REVISION = "f3b1e8aac2451320dfe2ce56673b3f2ec63e6f03"
WEIGHTS_SHA256 = "ec9c5b6a08b60d7a01b465c7ed44b496244dfd1bed3274c95875a74cea89ab35"
# Slow RoBERTa tokenizer loads pinned vocab and merges rather than the
# newer fast tokenizer serialization, for the existing Transformers environment.
MODEL_FILES = (
    "config.json",
    "model.safetensors",
    "merges.txt",
    "vocab.json",
    "special_tokens_map.json",
    "tokenizer_config.json",
)
LABELS = ("contradiction", "entailment", "neutral")
MAX_TOKENS = 512


def validate_model_config(config: dict) -> None:
    require(config.get("model_type") == "roberta", "Unexpected NLI model architecture.")
    require(config.get("architectures") == ["RobertaForSequenceClassification"], "Unexpected NLI head.")
    require(
        config.get("id2label") == {str(i): label for i, label in enumerate(LABELS)}
        and config.get("label2id") == {label: i for i, label in enumerate(LABELS)},
        "Unexpected NLI label mapping.",
    )
    require(
        config.get("max_position_embeddings") == 514 and config.get("pad_token_id") == 1,
        "Unexpected NLI position limit.",
    )
    require(config.get("num_hidden_layers") == 6, "Unexpected layer count.")


def resolve_nli_model(*, download: bool = False) -> tuple[Path, dict]:
    """Download only explicitly; local inference resolves a cached pinned revision."""
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if not download:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    from huggingface_hub import snapshot_download

    snapshot = Path(snapshot_download(
        repo_id=MODEL_ID,
        revision=MODEL_REVISION,
        allow_patterns=list(MODEL_FILES),
        local_files_only=not download,
        token=False,
    ))
    require(snapshot.name == MODEL_REVISION, "Unexpected NLI snapshot revision.")
    require(all((snapshot / name).is_file() for name in MODEL_FILES), "Incomplete NLI snapshot.")
    hashes = {name: file_sha256(snapshot / name) for name in MODEL_FILES}
    require(hashes["model.safetensors"] == WEIGHTS_SHA256, "NLI weight SHA-256 mismatch.")
    validate_model_config(json.loads(
        (snapshot / "config.json").read_text(encoding="utf-8"), object_pairs_hook=unique_object,
    ))
    return snapshot, {
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "file_sha256": hashes,
        "weight_hash_verified": True,
        "labels": list(LABELS),
        "max_tokens": MAX_TOKENS,
        "device": "cpu",
        "tokenizer": "slow_roberta",
    }


def validate_probabilities(values: list[float]) -> dict[str, float]:
    """Check the classifier supplied a valid three-class distribution."""
    require(len(values) == len(LABELS), "Unexpected NLI logits count.")
    require(
        all(math.isfinite(value) and 0 <= value <= 1 for value in values),
        "Invalid NLI probability.",
    )
    require(math.isclose(sum(values), 1.0, abs_tol=1e-5), "Invalid NLI probability sum.")
    return dict(zip(LABELS, values, strict=True))


class LocalNLIModel:
    """One local CPU encoder with an explicit premise/hypothesis input order."""

    def __init__(self, snapshot: Path, *, threads: int = 2):
        require(type(threads) is int and threads > 0, "Thread count must be positive.")
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.set_num_threads(threads)
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(snapshot), use_fast=False, local_files_only=True, trust_remote_code=False,
        )
        model, load_info = AutoModelForSequenceClassification.from_pretrained(
            str(snapshot),
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            output_loading_info=True,
        )
        require(
            not load_info.get("missing_keys") and not load_info.get("mismatched_keys")
            and not load_info.get("error_msgs"),
            "NLI model has incomplete or mismatched weights.",
        )
        require(
            not set(load_info.get("unexpected_keys", ())) - {
                "roberta.embeddings.position_ids", "roberta.embeddings.token_type_ids"
            },
            "Unexpected NLI checkpoint weights.",
        )
        require(model.config.id2label == dict(enumerate(LABELS)), "Loaded NLI labels mismatch.")
        require(model.config.num_labels == len(LABELS), "Loaded NLI head size mismatch.")
        self.model = model.to("cpu").eval()
        self.metadata = {
            "torch_version": version("torch"),
            "transformers_version": version("transformers"),
            "threads": threads,
        }

    def predict(self, premise: str, hypothesis: str) -> dict:
        """Score the entire pair with no truncation. Scores are not confidence guarantees."""
        require(
            all(isinstance(text, str) and text.strip() for text in (premise, hypothesis)),
            "NLI requires nonempty premise and hypothesis.",
        )
        started = perf_counter()
        inputs = self.tokenizer(
            premise,
            hypothesis,
            add_special_tokens=True,
            truncation=False,
            return_tensors="pt",
            return_token_type_ids=False,
            verbose=False,
        )
        count = int(inputs["input_ids"].shape[-1])
        require(0 < count <= MAX_TOKENS, "NLI sentence pair exceeds token limit.")
        with self.torch.inference_mode():
            logits = self.model(**inputs).logits
            require(tuple(logits.shape) == (1, len(LABELS)), "Unexpected NLI output shape.")
            probabilities = self.torch.softmax(logits, dim=-1)[0].tolist()

        scores = validate_probabilities(probabilities)
        return {
            "label": max(scores, key=scores.__getitem__),
            "scores": scores,
            "token_count": count,
            "latency_ms": (perf_counter() - started) * 1000,
        }
