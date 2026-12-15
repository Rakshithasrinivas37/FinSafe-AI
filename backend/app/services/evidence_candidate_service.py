import re
from dataclasses import dataclass

MAX_EVIDENCE_LENGTH = 512
MAX_MESSAGE_LENGTH = 8192

BOUNDARY_PATTERN = re.compile(
    r"(?<=[.!?。！？])\s+|\n+"
)


@dataclass(frozen=True)
class EvidenceCandidate:
    id: str
    text: str
    start: int
    end: int


def generate_evidence_candidates(
    message: str,
) -> tuple[EvidenceCandidate, ...]:

    if (
        not isinstance(message, str)
        or not message.strip()
        or len(message) > MAX_MESSAGE_LENGTH
    ):
        raise ValueError("Invalid screened message.")

    candidates = []

    def add_span(start: int, end: int) -> None:
        while start < end and message[start].isspace():
            start += 1

        while end > start and message[end - 1].isspace():
            end -= 1

        if start == end:
            return

        while start < end:
            stop = min(
                start + MAX_EVIDENCE_LENGTH,
                end,
            )

            if stop < end:
                boundary = message.rfind(
                    " ", start, stop
                )

                if boundary > start:
                    stop = boundary

            text = message[start:stop]

            if text.strip():
                candidates.append(
                    EvidenceCandidate(
                        id=f"E{len(candidates) + 1:03d}",
                        text=text,
                        start=start,
                        end=stop,
                    )
                )

            start = stop

            while start < end and message[start].isspace():
                start += 1

    start = 0

    for match in BOUNDARY_PATTERN.finditer(message):
        add_span(start, match.start())
        start = match.end()

    add_span(start, len(message))

    return tuple(candidates)