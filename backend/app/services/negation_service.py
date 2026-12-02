
import spacy
from spacy.tokens import Doc, Token

nlp = spacy.load("en_core_web_sm")


SENSITIVE_ACTIONS = {
    "send", "share", "provide", "reveal", "disclose",
    "enter", "submit",
    "sharing", "providing", "revealing", "disclosing",
    "entering", "submitting",
    "need", "needs", "require", "requires", "want", "wants",
}

NEGATED_REQUEST_VERBS = {
    "ask", "request", "require", "instruct", "tell",
}


def parse_text(text: str) -> Doc:
    """Parse text once and return its spaCy document."""
    return nlp(text)


def find_action_token(
    doc: Doc,
    match_start: int,
    match_end: int,
) -> Token | None:
    """Find the sensitive action token within a regex match."""
    for token in doc:
        if (
            token.idx >= match_start
            and token.idx < match_end
            and token.text.lower() in SENSITIVE_ACTIONS
        ):
            return token

    return None


def has_direct_negation(token: Token) -> bool:
    return any(child.dep_ == "neg" for child in token.children)


def has_or_coordination(token: Token) -> bool:
    return any(
        child.dep_ == "cc"
        and child.text.lower() == "or"
        and child.i < token.i
        for child in token.head.children
    )


def has_negated_request_ancestor(token: Token) -> bool:
    current = token.head

    while current != token:
        if (
            current.pos_ == "VERB"
            and current.lemma_.lower() in NEGATED_REQUEST_VERBS
            and has_direct_negation(current)
        ):
            return True

        if current.head == current:
            break

        current = current.head

    return False


def is_action_token_negated(target: Token) -> bool:
    """Check negation using an already parsed spaCy token."""

    if has_direct_negation(target):
        return True

    if has_negated_request_ancestor(target):
        return True

    current = target

    while current.dep_ == "conj":
        parent = current.head

        if (
            has_or_coordination(current)
            and has_direct_negation(parent)
        ):
            return True

        current = parent

    return False


# Backwards-compatible helpers for existing tests and callers.

def find_action_start(
    text: str,
    match_start: int,
    match_end: int,
) -> int | None:
    doc = parse_text(text)
    token = find_action_token(doc, match_start, match_end)

    return token.idx if token is not None else None


def is_action_negated(
    text: str,
    target_start: int,
) -> bool:
    doc = parse_text(text)

    target = next(
        (
            token
            for token in doc
            if token.idx <= target_start < token.idx + len(token)
        ),
        None,
    )

    if target is None:
        return False

    return is_action_token_negated(target)


def is_matched_action_negated(
    text: str,
    match_start: int,
    match_end: int,
) -> bool:
    doc = parse_text(text)
    target = find_action_token(doc, match_start, match_end)

    if target is None:
        return False

    return is_action_token_negated(target)
