"""Small OCR evaluation helpers for model bake-offs."""

import re


def normalise_for_metric(text: str) -> str:
    """Normalise whitespace only, preserving spelling and accents."""
    return re.sub(r"\s+", " ", text or "").strip()


def levenshtein_distance(left: str, right: str) -> int:
    """Compute edit distance without external dependencies."""
    return sequence_distance(list(left), list(right))


def sequence_distance(left: list[str], right: list[str]) -> int:
    """Compute edit distance over a sequence of tokens."""
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)

    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, start=1):
        current = [i]
        for j, right_char in enumerate(right, start=1):
            insert_cost = current[j - 1] + 1
            delete_cost = previous[j] + 1
            replace_cost = previous[j - 1] + (left_char != right_char)
            current.append(min(insert_cost, delete_cost, replace_cost))
        previous = current
    return previous[-1]


def character_error_rate(reference: str, hypothesis: str) -> float:
    """Return CER in the [0, 1+] range."""
    reference_norm = normalise_for_metric(reference)
    hypothesis_norm = normalise_for_metric(hypothesis)
    if not reference_norm:
        return 0.0 if not hypothesis_norm else 1.0
    return levenshtein_distance(reference_norm, hypothesis_norm) / len(reference_norm)


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Return WER in the [0, 1+] range."""
    reference_words = normalise_for_metric(reference).split()
    hypothesis_words = normalise_for_metric(hypothesis).split()
    if not reference_words:
        return 0.0 if not hypothesis_words else 1.0
    return sequence_distance(reference_words, hypothesis_words) / len(reference_words)
