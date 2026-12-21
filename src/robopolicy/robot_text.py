"""A small ordered vocabulary for learning task language from robot demos."""

from __future__ import annotations

import re
from collections import Counter

SPECIAL = ("<pad>", "<unk>", "<bos>", "<eos>")
MAX_TOKENS = 32


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.casefold())


def build_vocabulary(instructions, limit=2048):
    if limit < len(SPECIAL):
        raise ValueError("Vocabulary must include all special tokens")
    stats = Counter(token for line in instructions for token in words(line))
    return (
        list(SPECIAL)
        + sorted(stats, key=lambda token: (-stats[token], token))[: limit - len(SPECIAL)]
    )


def encode(text: str, vocabulary: dict[str, int]) -> list[int]:
    content = [vocabulary.get(token, 1) for token in words(text)[: MAX_TOKENS - 2]]
    ids = [2, *content, 3]
    return ids + [0] * (MAX_TOKENS - len(ids))
