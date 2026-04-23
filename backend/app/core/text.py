from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Iterable


TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#.\-]*", re.IGNORECASE)

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "in",
    "into",
    "is",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "with",
}


def tokenize(text: str, *, keep_stopwords: bool = False) -> list[str]:
    tokens = [token.lower().strip("-") for token in TOKEN_RE.findall(text)]
    tokens = [token for token in tokens if token]
    if keep_stopwords:
        return tokens
    return [token for token in tokens if token not in STOPWORDS]


def token_counts(text: str) -> Counter[str]:
    return Counter(tokenize(text))


def unique_terms(text: str) -> set[str]:
    return set(tokenize(text))


def query_ngrams(tokens: Iterable[str], n: int = 2) -> set[str]:
    token_list = list(tokens)
    return {" ".join(token_list[index : index + n]) for index in range(max(0, len(token_list) - n + 1))}


def hashed_embedding(text: str, *, dimensions: int = 256) -> tuple[float, ...]:
    vector = [0.0] * dimensions
    tokens = tokenize(text, keep_stopwords=False)
    features: list[str] = []

    for token in tokens:
        features.append(f"tok:{token}")
        if len(token) > 4:
            features.append(f"prefix:{token[:4]}")
            features.append(f"suffix:{token[-4:]}")

    joined = " ".join(tokens)
    for index in range(max(0, len(joined) - 2)):
        trigram = joined[index : index + 3]
        if not trigram.isspace():
            features.append(f"char:{trigram}")

    for feature in features:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "big") % dimensions
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[bucket] += sign

    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return tuple(vector)
    return tuple(value / norm for value in vector)


def cosine(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    if not left or not right:
        return 0.0
    return sum(a * b for a, b in zip(left, right))


def min_max_normalize(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    minimum = min(scores.values())
    maximum = max(scores.values())
    if math.isclose(minimum, maximum):
        return {key: 1.0 for key in scores}
    return {key: (value - minimum) / (maximum - minimum) for key, value in scores.items()}
