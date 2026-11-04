"""Shared deterministic tokenization for lexical reference methods."""

from __future__ import annotations

import re


TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def lexical_tokens(text: str) -> tuple[str, ...]:
    """Return lowercase alphanumeric tokens while preserving frequency."""

    return tuple(TOKEN_PATTERN.findall(text.lower()))
