"""Shared deterministic utilities used by generation and evaluation."""

from __future__ import annotations

import re

WORD_PATTERN = re.compile(r"(?u)\b\w+(?:[-']\w+)?\b")


def count_words(text: str) -> int:
    """Count alphanumeric word-token spans using the paper's budget rule.

    Hyphenated and apostrophe-connected terms count as one token. Symbols and
    punctuation that are not part of such a span do not contribute to the
    attacker-controlled injection budget.
    """

    return len(WORD_PATTERN.findall(str(text)))
