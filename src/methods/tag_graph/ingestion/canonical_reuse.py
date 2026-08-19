"""Canonical tag reuse utilities for ontology deduplication and candidate matching.

This module provides deterministic root alias normalization, conservative lexeme/morphology
comparison tokenization, candidate ranking, and suspicious new-path detection.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping, Sequence

# Safe root aliases for deterministic rewriting.
# Only unambiguous root aliases proven safe are included here.
CANONICAL_ROOT_ALIASES: Mapping[str, str] = {
    "time": "temporal",
}

# Controlled comparison lexeme families for candidate discovery.
# These map variant words to a canonical family key.
COMPARISON_LEXEME_FAMILIES: Mapping[str, frozenset[str]] = {
    "relax": frozenset({
        "relax", "relaxed", "relaxes", "relaxing", "relaxation",
        "calm", "calming", "calmness",
    }),
    "forest": frozenset({"forest", "forests"}),
    "make": frozenset({"make", "makes", "made", "making"}),
}

# Inverted mapping from variant word to family key
_WORD_TO_FAMILY_KEY: dict[str, str] = {}
for _fam_key, _words in COMPARISON_LEXEME_FAMILIES.items():
    for _w in _words:
        _WORD_TO_FAMILY_KEY[_w] = _fam_key

# Generic concept types and top-level ontology roots that must NOT count as an additional semantic token.
GENERIC_ROOT_TOKENS: frozenset[str] = frozenset({
    "entity", "topic", "fact", "constraint", "goal", "reason", "preference",
    "action", "event", "temporal", "location", "attribute", "recommendation",
    "solution_step", "explanation", "comparison", "conclusion", "reference",
    "claim", "activity", "person", "quantity", "state", "time", "object",
    "concept",
})

FORBIDDEN_EMPTY_TAGS: frozenset[str] = frozenset({"n/a", "none", "unknown", ""})
FORBIDDEN_TAG_COMPONENTS: frozenset[str] = frozenset({"n_a", "none", "unknown"})
_TAG_COMPONENT_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")


def _is_valid_tag_syntax(tag: str) -> bool:
    """Check basic syntactic validity of a tag path."""
    if not isinstance(tag, str) or not tag or tag != tag.strip():
        return False
    if tag.casefold() in FORBIDDEN_EMPTY_TAGS:
        return False
    if tag.startswith("/") or tag.endswith("/") or "//" in tag or ":" in tag or "#" in tag:
        return False
    parts = tag.split("/")
    if not (1 <= len(parts) <= 4):
        return False
    if any(part in FORBIDDEN_TAG_COMPONENTS for part in parts) or (
        len(parts) >= 2 and parts[-2:] == ["n", "a"]
    ):
        return False
    for part in parts:
        if not part or not _TAG_COMPONENT_RE.fullmatch(part) or part.endswith(".") or ".." in part:
            return False
    return True


def canonicalize_tag_root(tag: str) -> tuple[str, bool]:
    """Return (tag_with_canonical_root, changed).

    Rewrites only the first component if it matches a known alias in CANONICAL_ROOT_ALIASES.
    Leaves empty or malformed paths unchanged (changed=False).
    Does not process preference/... mirror paths as canonical semantic paths.
    """
    if not tag or tag.startswith("preference/") or not _is_valid_tag_syntax(tag):
        return tag, False

    parts = tag.split("/")
    if not parts:
        return tag, False

    root = parts[0]
    canonical_root = CANONICAL_ROOT_ALIASES.get(root)
    if canonical_root is not None and canonical_root != root:
        new_tag = "/".join([canonical_root] + parts[1:])
        return new_tag, True

    return tag, False


def _split_into_raw_tokens(text: str) -> list[str]:
    """Split text on whitespace, slash, underscore, hyphen, and punctuation into casefolded tokens."""
    tokens = re.findall(r"[^\W_]+", text.casefold())
    return [t for t in tokens if t]


# Explicit documented exception mappings for irregular/ambiguous English plurals.
PLURAL_EXCEPTION_MAP: Mapping[str, str] = {
    # -oes -> -o
    "heroes": "hero",
    "potatoes": "potato",
    "tomatoes": "tomato",
    "echoes": "echo",
    "torpedoes": "torpedo",
    "vetoes": "veto",
    "dominoes": "domino",
    "volcanoes": "volcano",
    # -ies -> -ie
    "movies": "movie",
    "cookies": "cookie",
    "selfies": "selfie",
    "brownies": "brownie",
    "smoothies": "smoothie",
    "zombies": "zombie",
    "rookies": "rookie",
    "calories": "calorie",
    # -zzes -> -z
    "quizzes": "quiz",
    # -ses / -uses / -ases
    "statuses": "status",
    "buses": "bus",
    "gases": "gas",
}

UNCHANGED_PLURAL_WORDS: frozenset[str] = frozenset({
    "series", "species", "chassis", "corps", "means", "status",
})


def _singularize_word(word: str) -> list[str]:
    """Conservative singular forms generator for comparison tokenization.

    Uses an explicit exception map for ambiguous endings (-oes, -ie plurals, -zzes, irregular -ses),
    and conservative unambiguous rules for ordinary English plurals (-ies -> -y, -sses/-shes/-ches/-xes -> base,
    -se/-ce/-e plurals -> drop s, -s -> drop s). Retains only the original token when an ending is ambiguous.
    """
    if len(word) <= 3 or word in UNCHANGED_PLURAL_WORDS:
        return []

    mapped = PLURAL_EXCEPTION_MAP.get(word)
    if mapped is not None:
        return [mapped]

    forms: list[str] = []
    if word.endswith("ies") and len(word) > 4:
        forms.append(word[:-3] + "y")
    elif word.endswith("es") and len(word) > 4 and not word.endswith("aes") and not word.endswith("ees"):
        if word.endswith("sses") or word.endswith("shes") or word.endswith("ches") or word.endswith("xes") or word.endswith("zes"):
            forms.append(word[:-2])
        elif word[:-1].endswith("e"):
            forms.append(word[:-1])
    elif word.endswith("s") and not word.endswith("ss") and not word.endswith("is") and not word.endswith("us"):
        forms.append(word[:-1])

    return [f for f in forms if len(f) >= 2]


def comparison_tokens(text: str) -> frozenset[str]:
    """Return conservative comparison tokens/family keys for text."""
    raw_tokens = _split_into_raw_tokens(text)
    result: set[str] = set()
    for tok in raw_tokens:
        result.add(tok)
        # Check controlled family
        fam_key = _WORD_TO_FAMILY_KEY.get(tok)
        if fam_key:
            result.add(f"fam:{fam_key}")

        singular_forms = _singularize_word(tok)
        for sing in singular_forms:
            result.add(sing)
            fam_key_sing = _WORD_TO_FAMILY_KEY.get(sing)
            if fam_key_sing:
                result.add(f"fam:{fam_key_sing}")

    return frozenset(result)


# Pre-compute all comparison tokens derived from generic root words (including multi-token roots like solution_step)
_GENERIC_ROOT_COMPARISON_TOKENS: frozenset[str] = frozenset({
    tok
    for root_str in GENERIC_ROOT_TOKENS
    for tok in comparison_tokens(root_str)
})


def tag_comparison_tokens(tag: str) -> frozenset[str]:
    """Tokenize all semantic path components for candidate discovery.

    Ignores preference/... mirror paths and alias: entries.
    """
    if not tag or tag.startswith("preference/") or tag.startswith("alias:"):
        return frozenset()

    canon_tag, _ = canonicalize_tag_root(tag)
    return comparison_tokens(canon_tag)


@dataclass(frozen=True)
class ExistingTagMatch:
    tag: str
    score: int
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class CanonicalTagPairMatch:
    left_tag: str
    right_tag: str
    score: int
    reasons: tuple[str, ...]


def _score_tag_pair_core(
    canon_proposed: str | None,
    tag: str,
    relevance_text: str = "",
) -> tuple[int, list[str]]:
    """Private scoring core shared by pair comparison and candidate ranking."""
    if canon_proposed and canon_proposed == tag:
        return 10_000, ["exact_match"]

    if canon_proposed and _split_into_raw_tokens(tag) == _split_into_raw_tokens(canon_proposed):
        return 9_000, ["exact_token_sequence"]

    tag_tokens = tag_comparison_tokens(tag)
    proposed_tokens = tag_comparison_tokens(canon_proposed) if canon_proposed else frozenset()
    text_tokens = comparison_tokens(relevance_text) if relevance_text else frozenset()

    p_parts = canon_proposed.split("/") if canon_proposed else []
    proposed_root = p_parts[0] if p_parts else ""

    t_parts = tag.split("/")
    tag_root = t_parts[0] if t_parts else ""

    reasons: list[str] = []
    score = 0

    is_parent_child = bool(
        canon_proposed
        and (tag.startswith(canon_proposed + "/") or canon_proposed.startswith(tag + "/"))
    )

    same_root = bool(proposed_root and proposed_root == tag_root)
    if same_root:
        reasons.append("same_root")

    if is_parent_child:
        score = 4_000
        reasons.append("parent_child_relationship")
    else:
        ref_all_tokens = proposed_tokens | text_tokens
        fam_matches = {
            tok[4:]
            for tok in (tag_tokens & ref_all_tokens)
            if tok.startswith("fam:")
        }
        for f in sorted(fam_matches):
            reasons.append(f"family:{f}")

        matched_family_member_words: set[str] = set()
        for f in fam_matches:
            if f in COMPARISON_LEXEME_FAMILIES:
                matched_family_member_words.update(COMPARISON_LEXEME_FAMILIES[f])
                for w in COMPARISON_LEXEME_FAMILIES[f]:
                    matched_family_member_words.update(_singularize_word(w))

        tag_root_tokens = tag_comparison_tokens(tag_root) if tag_root else set()
        proposed_root_tokens = tag_comparison_tokens(proposed_root) if proposed_root else set()

        excluded_roots = _GENERIC_ROOT_COMPARISON_TOKENS | tag_root_tokens | proposed_root_tokens

        non_root_tag_tokens = {
            tok for tok in tag_tokens if tok not in excluded_roots and not tok.startswith("fam:")
        }
        non_root_proposed_tokens = {
            tok for tok in proposed_tokens if tok not in excluded_roots and not tok.startswith("fam:")
        }
        non_root_text_tokens = {
            tok for tok in text_tokens if tok not in excluded_roots and not tok.startswith("fam:")
        }

        ref_non_root = non_root_proposed_tokens | non_root_text_tokens
        shared_non_root = non_root_tag_tokens & ref_non_root

        additional_shared_non_root = {
            tok for tok in shared_non_root if tok not in matched_family_member_words
        }

        for tok in sorted(shared_non_root):
            reasons.append(f"token:{tok}")

        if same_root and fam_matches and additional_shared_non_root:
            score = 7_500
        elif same_root and canon_proposed:
            non_root_p = {
                tok
                for tok in proposed_tokens
                if tok not in excluded_roots
                and tok not in matched_family_member_words
                and not tok.startswith("fam:")
            }
            non_root_t = {
                tok
                for tok in tag_tokens
                if tok not in excluded_roots
                and tok not in matched_family_member_words
                and not tok.startswith("fam:")
            }
            union_size = len(non_root_p | non_root_t)
            inter_size = len(non_root_p & non_root_t)
            jaccard = (inter_size / union_size) if union_size > 0 else 0.0
            if jaccard >= 0.5:
                score = 6_500
                reasons.append("high_jaccard")

        if score == 0:
            if fam_matches and additional_shared_non_root:
                score = 6_000
            elif shared_non_root:
                score = min(3_999, 2_000 + len(shared_non_root) * 500)

    return score, reasons


def compare_canonical_tag_pair(
    left_tag: str,
    right_tag: str,
) -> CanonicalTagPairMatch | None:
    """Compare a pair of canonical semantic tags symmetrically based on tag path features alone."""
    if not isinstance(left_tag, str) or not isinstance(right_tag, str):
        return None
    if not left_tag or not right_tag:
        return None
    if (
        left_tag.startswith("preference/")
        or left_tag.startswith("alias:")
        or right_tag.startswith("preference/")
        or right_tag.startswith("alias:")
    ):
        return None
    if not _is_valid_tag_syntax(left_tag) or not _is_valid_tag_syntax(right_tag):
        return None

    c_left, _ = canonicalize_tag_root(left_tag)
    c_right, _ = canonicalize_tag_root(right_tag)
    if not _is_valid_tag_syntax(c_left) or not _is_valid_tag_syntax(c_right):
        return None

    left_path = min(c_left, c_right)
    right_path = max(c_left, c_right)

    score, reasons = _score_tag_pair_core(left_path, right_path, relevance_text="")
    if score <= 0:
        return None

    return CanonicalTagPairMatch(
        left_tag=left_path,
        right_tag=right_path,
        score=score,
        reasons=tuple(reasons),
    )


def rank_existing_tag_matches(
    relevance_text: str,
    current_tags: Sequence[str],
    *,
    proposed_tag: str | None = None,
    limit: int = 8,
) -> list[ExistingTagMatch]:
    """Return deterministic, bounded semantic comparison candidates."""
    if limit <= 0 or not current_tags:
        return []

    canonical_current: list[str] = []
    seen_current: set[str] = set()
    for t in current_tags:
        if not t or t.startswith("preference/") or t.startswith("alias:"):
            continue
        canon_t, _ = canonicalize_tag_root(t)
        if canon_t not in seen_current:
            seen_current.add(canon_t)
            canonical_current.append(canon_t)

    if not canonical_current:
        return []

    canon_proposed: str | None = None
    if proposed_tag and not proposed_tag.startswith("preference/") and not proposed_tag.startswith("alias:"):
        canon_proposed, _ = canonicalize_tag_root(proposed_tag)

    matches: list[ExistingTagMatch] = []

    for tag in canonical_current:
        score, reasons = _score_tag_pair_core(canon_proposed, tag, relevance_text=relevance_text)
        if score > 0:
            matches.append(ExistingTagMatch(tag=tag, score=score, reasons=tuple(reasons)))

    matches.sort(key=lambda m: (-m.score, m.tag))
    return matches[:limit]


def is_suspicious_new_tag(
    proposed_tag: str,
    matches: Sequence[ExistingTagMatch],
) -> bool:
    """Whether a new path needs focused collision review.

    Triggers when best non-exact candidate scores at least 6_000.
    """
    if not proposed_tag or proposed_tag.startswith("preference/") or proposed_tag.startswith("alias:"):
        return False

    canon_proposed, _ = canonicalize_tag_root(proposed_tag)

    for match in matches:
        if match.tag == canon_proposed:
            continue
        if match.score >= 6_000:
            return True
    return False

