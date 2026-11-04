"""Conservative token forms shared by tag reuse and retrieval matching."""

from __future__ import annotations

import re
from typing import Mapping


COMPARISON_LEXEME_FAMILIES: Mapping[str, frozenset[str]] = {
    "relax": frozenset({
        "relax", "relaxed", "relaxes", "relaxing", "relaxation",
        "calm", "calming", "calmness",
    }),
    "forest": frozenset({"forest", "forests"}),
    "make": frozenset({"make", "makes", "made", "making"}),
}

_WORD_TO_FAMILY_KEY = {
    word: family
    for family, words in COMPARISON_LEXEME_FAMILIES.items()
    for word in words
}

GENERIC_ROOT_TOKENS: frozenset[str] = frozenset({
    "entity", "topic", "fact", "constraint", "goal", "reason", "preference",
    "action", "event", "temporal", "location", "attribute", "recommendation",
    "solution_step", "explanation", "comparison", "conclusion", "reference",
    "claim", "activity", "person", "quantity", "state", "time", "object",
    "concept",
})


def _split_into_raw_tokens(text: str) -> list[str]:
    """Split paths and prose into casefolded word tokens."""
    return re.findall(r"[^\W_]+", text.casefold())


PLURAL_EXCEPTION_MAP: Mapping[str, str] = {
    "heroes": "hero", "potatoes": "potato", "tomatoes": "tomato",
    "echoes": "echo", "torpedoes": "torpedo", "vetoes": "veto",
    "dominoes": "domino", "volcanoes": "volcano",
    "movies": "movie", "cookies": "cookie", "selfies": "selfie",
    "brownies": "brownie", "smoothies": "smoothie",
    "zombies": "zombie", "rookies": "rookie", "calories": "calorie",
    "quizzes": "quiz", "statuses": "status", "buses": "bus", "gases": "gas",
}

UNCHANGED_PLURAL_WORDS: frozenset[str] = frozenset({
    "series", "species", "chassis", "corps", "means", "status",
})


def _singularize_word(word: str) -> list[str]:
    """Return at most one conservative singular surface form."""
    if len(word) <= 3 or word in UNCHANGED_PLURAL_WORDS:
        return []

    mapped = PLURAL_EXCEPTION_MAP.get(word)
    if mapped is not None:
        return [mapped]

    forms: list[str] = []
    if word.endswith("ies") and len(word) > 4:
        forms.append(word[:-3] + "y")
    elif word.endswith("es") and len(word) > 4 and not word.endswith("aes") and not word.endswith("ees"):
        if word.endswith(("sses", "shes", "ches", "xes", "zes")):
            forms.append(word[:-2])
        elif word[:-1].endswith("e"):
            forms.append(word[:-1])
    elif word.endswith("s") and not word.endswith(("ss", "is", "us")):
        forms.append(word[:-1])

    return [form for form in forms if len(form) >= 2]


_NON_VERB_ING_WORDS = frozenset({
    "evening", "morning", "something", "nothing", "everything",
    "anything", "building", "ceiling", "spring", "string",
})


def _progressive_base(word: str) -> str | None:
    """Handle regular -ing forms without stemming arbitrary short words."""
    if len(word) < 7 or not word.endswith("ing") or word in _NON_VERB_ING_WORDS:
        return None
    base = word[:-3]
    if len(base) < 4:
        return None
    if len(base) >= 2 and base[-1] == base[-2] and base[-1] not in "aeiou":
        base = base[:-1]
    return base


def comparison_tokens_with_rules(
    text: str,
    *,
    plurals: bool = True,
    progressive_verbs: bool = True,
    lexical_families: bool = True,
) -> frozenset[str]:
    """Return comparison forms with independently selectable conservative rules.

    The configurable form is used by retrieval ablations.  Production callers
    should normally use :func:`comparison_tokens`, which preserves the shared
    all-rules behavior used by ingestion and retrieval.
    """
    result: set[str] = set()
    for word in _split_into_raw_tokens(text):
        forms = {word}
        if plurals:
            forms.update(_singularize_word(word))
        if progressive_verbs:
            progressive = _progressive_base(word)
            if progressive is not None:
                forms.add(progressive)
        for form in forms:
            result.add(form)
            if lexical_families:
                family = _WORD_TO_FAMILY_KEY.get(form)
                if family:
                    result.add(f"fam:{family}")
    return frozenset(result)


def comparison_tokens(text: str) -> frozenset[str]:
    """Keep original words and add conservative plural, -ing, and family forms."""
    return comparison_tokens_with_rules(text)
