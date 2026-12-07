from dataclasses import dataclass

from backend.app.schemas.privacy_evaluation import (
    PrivacyEvaluationRecord,
)
from backend.app.schemas.redaction import DetectedSpan
from backend.app.schemas.sanitized_url_context import (
    SanitizedURLContext,
)


@dataclass(frozen=True)
class MessagePrivacyMetrics:
    """Privacy evaluation results for a single message."""

    total_sensitive_characters: int
    redacted_sensitive_characters: int
    total_sensitive_entities: int
    fully_redacted_entities: int
    total_context_phrases: int = 0
    preserved_context_phrases: int = 0

    total_protected_characters: int = 0
    over_redacted_characters: int = 0

    exact_match: bool = False

    total_expected_url_contexts: int = 0
    total_actual_url_contexts: int = 0
    matched_url_contexts: int = 0

    url_context_exact_match: bool = False
    has_url_contexts: bool = False
    

    @property
    def has_sensitive_information(self) -> bool:
        return self.total_sensitive_characters > 0

    @property
    def leaked_sensitive_characters(self) -> int:
        return (
            self.total_sensitive_characters
            - self.redacted_sensitive_characters
        )

    @property
    def has_leakage(self) -> bool:
        return self.leaked_sensitive_characters > 0


@dataclass(frozen=True)
class DatasetPrivacyMetrics:
    """Aggregated privacy evaluation results."""

    total_messages: int
    sensitive_messages: int
    leaked_messages: int

    total_sensitive_characters: int
    redacted_sensitive_characters: int

    total_sensitive_entities: int
    fully_redacted_entities: int
    total_context_phrases: int
    preserved_context_phrases: int

    total_protected_characters: int
    over_redacted_characters: int

    exact_match_messages: int

    total_expected_url_contexts: int
    total_actual_url_contexts: int
    matched_url_contexts: int

    messages_with_url_contexts: int
    url_context_exact_match_messages: int
    

    @property
    def sensitive_character_recall(self) -> float | None:
        if not self.total_sensitive_characters:
            return None

        return (
            self.redacted_sensitive_characters
            / self.total_sensitive_characters
        )

    @property
    def complete_entity_recall(self) -> float | None:
        if not self.total_sensitive_entities:
            return None

        return (
            self.fully_redacted_entities
            / self.total_sensitive_entities
        )

    @property
    def message_leakage_rate(self) -> float | None:
        if not self.sensitive_messages:
            return None

        return (
            self.leaked_messages
            / self.sensitive_messages
        )

    @property
    def leaked_sensitive_characters(self) -> int:
        return (
            self.total_sensitive_characters
            - self.redacted_sensitive_characters
        )

    @property
    def context_preservation_rate(self) -> float | None:
        if not self.total_context_phrases:
            return None

        return (
            self.preserved_context_phrases
            / self.total_context_phrases
        )

    @property
    def over_redaction_rate(self) -> float | None:
        if not self.total_protected_characters:
            return None

        return (
            self.over_redacted_characters
            / self.total_protected_characters
        )

    @property
    def exact_match_accuracy(self) -> float | None:
        if not self.total_messages:
            return None

        return (
            self.exact_match_messages
            / self.total_messages
        )

    @property
    def url_context_recall(self) -> float | None:
        if not self.total_expected_url_contexts:
            return None

        return (
            self.matched_url_contexts
            / self.total_expected_url_contexts
        )

    @property
    def url_context_precision(self) -> float | None:
        if not self.total_actual_url_contexts:
            return None

        return (
            self.matched_url_contexts
            / self.total_actual_url_contexts
        )

    @property
    def url_context_exact_match_accuracy(self) -> float | None:
        if not self.messages_with_url_contexts:
            return None

        return (
            self.url_context_exact_match_messages
            / self.messages_with_url_contexts
        )
    

def get_sensitive_positions(
    record: PrivacyEvaluationRecord,
) -> set[int]:
    """Return all annotated sensitive character positions."""

    return {
        position
        for entity in record.sensitive_entities
        for position in range(entity.start, entity.end)
    }


def get_redacted_positions(
    spans: list[DetectedSpan],
) -> set[int]:
    """Return all character positions covered by redaction."""

    return {
        position
        for span in spans
        for position in range(span.start, span.end)
    }


def evaluate_message_privacy(
    record: PrivacyEvaluationRecord,
    spans: list[DetectedSpan],
    redacted_message: str,
    actual_url_contexts: list[SanitizedURLContext],
) -> MessagePrivacyMetrics:
    """Evaluate privacy protection and context preservation."""

    for span in spans:
        if span.start < 0 or span.end > len(record.message):
            raise ValueError(
                "Redaction span exceeds message boundaries"
            )

    sensitive_positions = get_sensitive_positions(record)
    redacted_positions = get_redacted_positions(spans)
    protected_positions = get_protected_positions(record)

    redacted_sensitive_positions = (
        sensitive_positions & redacted_positions
    )

    over_redacted_positions = (
        protected_positions & redacted_positions
    )

    fully_redacted_entities = sum(
        set(range(entity.start, entity.end)).issubset(
            redacted_positions
        )
        for entity in record.sensitive_entities
    )

    preserved_context_phrases = sum(
        context in redacted_message
        for context in record.preserved_context
    )

    expected_url_contexts = record.expected_url_contexts

    matched_url_contexts = count_matching_url_contexts(
        expected_contexts=expected_url_contexts,
        actual_contexts=actual_url_contexts,
    )

    return MessagePrivacyMetrics(
        total_sensitive_characters=len(sensitive_positions),
        redacted_sensitive_characters=len(
            redacted_sensitive_positions
        ),
        total_sensitive_entities=len(
            record.sensitive_entities
        ),
        fully_redacted_entities=fully_redacted_entities,
        total_context_phrases=len(record.preserved_context),
        preserved_context_phrases=preserved_context_phrases,
        total_protected_characters=len(protected_positions),
        over_redacted_characters=len(over_redacted_positions),
        exact_match=(
            redacted_message
            == record.expected_redacted_message
        ),
                total_expected_url_contexts=len(
            expected_url_contexts
        ),
        total_actual_url_contexts=len(
            actual_url_contexts
        ),
        matched_url_contexts=matched_url_contexts,
        url_context_exact_match=(
            expected_url_contexts == actual_url_contexts
        ),
        has_url_contexts=bool(
            expected_url_contexts or actual_url_contexts
        ),
    )


def aggregate_privacy_metrics(
    results: list[MessagePrivacyMetrics],
) -> DatasetPrivacyMetrics:
    """Aggregate message-level privacy evaluation results."""

    return DatasetPrivacyMetrics(
        total_messages=len(results),

        sensitive_messages=sum(
            result.has_sensitive_information
            for result in results
        ),

        leaked_messages=sum(
            result.has_leakage
            for result in results
        ),

        total_sensitive_characters=sum(
            result.total_sensitive_characters
            for result in results
        ),

        redacted_sensitive_characters=sum(
            result.redacted_sensitive_characters
            for result in results
        ),

        total_sensitive_entities=sum(
            result.total_sensitive_entities
            for result in results
        ),

        fully_redacted_entities=sum(
            result.fully_redacted_entities
            for result in results
        ),

        total_context_phrases=sum(
            result.total_context_phrases
            for result in results
        ),

        preserved_context_phrases=sum(
            result.preserved_context_phrases
            for result in results
        ),

        total_protected_characters=sum(
            result.total_protected_characters
            for result in results
        ),

        over_redacted_characters=sum(
            result.over_redacted_characters
            for result in results
        ),

        exact_match_messages=sum(
            result.exact_match
            for result in results
        ),

                total_expected_url_contexts=sum(
            result.total_expected_url_contexts
            for result in results
        ),

        total_actual_url_contexts=sum(
            result.total_actual_url_contexts
            for result in results
        ),

        matched_url_contexts=sum(
            result.matched_url_contexts
            for result in results
        ),

        messages_with_url_contexts=sum(
            result.has_url_contexts
            for result in results
        ),

        url_context_exact_match_messages=sum(
            result.has_url_contexts
            and result.url_context_exact_match
            for result in results
        ),
    )


def get_protected_positions(
    record: PrivacyEvaluationRecord,
) -> set[int]:
    """Return character positions of protected context."""

    positions: set[int] = set()

    for context in record.preserved_context:
        search_start = 0

        while True:
            start = record.message.find(
                context,
                search_start,
            )

            if start == -1:
                break

            end = start + len(context)

            positions.update(range(start, end))

            search_start = start + 1

    return positions - get_sensitive_positions(record)


def count_matching_url_contexts(
    expected_contexts: list[SanitizedURLContext],
    actual_contexts: list[SanitizedURLContext],
) -> int:
    """Count exactly matching URL contexts."""

    actual_by_index = {
        context.url_index: context
        for context in actual_contexts
    }

    if len(actual_by_index) != len(actual_contexts):
        raise ValueError(
            "Duplicate actual URL context indices"
        )

    return sum(
        actual_by_index.get(expected.url_index) == expected
        for expected in expected_contexts
    )