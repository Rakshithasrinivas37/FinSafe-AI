from dataclasses import dataclass


@dataclass(frozen=True)
class DetectedSpan:
    """Represents a detected span in the original message."""

    start: int
    end: int
    category: str
    url_indices: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.start < 0:
            raise ValueError(
                "Start position cannot be negative"
            )

        if self.end <= self.start:
            raise ValueError(
                "End position must be greater than start position"
            )

        if not self.category.strip():
            raise ValueError(
                "Category cannot be empty"
            )

        if any(index < 1 for index in self.url_indices):
            raise ValueError(
                "URL indices must be positive"
            )

        if self.url_indices and self.category != "URL":
            raise ValueError(
                "Only URL spans can contain URL indices"
            )