"""Deterministic evidence grounding for Pass 1 and Pass 2 candidates."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from src.methods.tag_graph.ingestion.extraction_contracts import (
    EVIDENCE_MATCHER_VERSION,
    EvidenceMatch,
    EvidenceSpan,
    EvidenceStatus,
)


_WORD_RE = re.compile(r"\w+", flags=re.UNICODE)
_ELLIPSIS_RE = re.compile(r"(?:\.{3,}|\u2026)")
_EXPORT_SUFFIXES = ("share prompt", "\uC9C0\uAE08 \uBC88\uC5ED\uD558\uAE30")


@dataclass(frozen=True)
class _Token:
    normalized: str
    start: int
    end: int


def _normalize_token(token: str) -> str:
    return unicodedata.normalize("NFKC", token).casefold()


def _markdown_url_ranges(text: str) -> tuple[tuple[int, int], ...]:
    ranges = []
    for match in re.finditer(r"\[([^\]]+)\]\(([^)]*)\)", text):
        label_end = match.start(1) + len(match.group(1))
        ranges.append((label_end, match.end()))
    return tuple(ranges)


def _tokenize(text: str) -> list[_Token]:
    excluded = _markdown_url_ranges(text)
    tokens = []
    for match in _WORD_RE.finditer(text):
        if any(start <= match.start() < end for start, end in excluded):
            continue
        normalized = _normalize_token(match.group(0))
        if normalized:
            tokens.append(_Token(normalized, match.start(), match.end()))
    return tokens


def _find_normalized_contiguous_in_source(
    evidence: str,
    source: str,
) -> tuple[EvidenceSpan, ...]:
    evidence_tokens = _tokenize(evidence)
    if not evidence_tokens:
        return ()

    source_tokens = _tokenize(source)
    width = len(evidence_tokens)
    target = [t.normalized for t in evidence_tokens]

    for index in range(len(source_tokens) - width + 1):
        if [t.normalized for t in source_tokens[index : index + width]] == target:
            matched_tokens = source_tokens[index : index + width]
            start = matched_tokens[0].start
            end = matched_tokens[-1].end
            return (EvidenceSpan(start, end, source[start:end]),)

    return ()


def _find_literal_in_source(
    evidence: str,
    source: str,
) -> tuple[EvidenceSpan, ...]:
    literal = evidence.strip()
    if not literal:
        return ()
    excluded = _markdown_url_ranges(source)
    position = 0
    while True:
        start = source.find(literal, position)
        if start < 0:
            return ()
        end = start + len(literal)
        left_boundary_ok = not (
            literal[0].isalnum()
            and start > 0
            and (source[start - 1].isalnum() or source[start - 1] == "_")
        )
        right_boundary_ok = not (
            literal[-1].isalnum()
            and end < len(source)
            and (source[end].isalnum() or source[end] == "_")
        )
        # Conversation exports sometimes concatenate a turn with a known UI
        # marker. Treat only those documented suffixes as a boundary; arbitrary
        # embedded substrings remain rejected (e.g. "cat" in "concatenate").
        # CJK scripts do not generally use whitespace word boundaries, but that
        # exception is safe only when the matching evidence edge is itself CJK.
        # Otherwise arbitrary CJK text could turn a partial Latin token into
        # apparently grounded evidence.
        after = source[end:]
        # These UI artifacts are valid only as a complete suffix of the
        # exported turn.  A prefix such as ``Share Prompting`` is ordinary
        # source text and must not create a synthetic word boundary.
        marker_suffix = any(
            after.casefold().strip() == marker for marker in _EXPORT_SUFFIXES
        )
        # Pagination cannot create a boundary inside an alphanumeric token:
        # without parsed export metadata, ``B12 / 100`` and
        # ``transaction1 / 1`` are indistinguishable.
        right_export_boundary = marker_suffix
        left_cjk_boundary = (
            start > 0
            and _is_cjk(literal[0])
            and _is_cjk(source[start - 1])
        )
        right_cjk_boundary = (
            end < len(source)
            and _is_cjk(literal[-1])
            and _is_cjk(source[end])
        )
        left_boundary_ok = left_boundary_ok or left_cjk_boundary
        right_boundary_ok = right_boundary_ok or right_export_boundary or right_cjk_boundary
        outside_excluded_ranges = not any(
            start < range_end and end > range_start
            for range_start, range_end in excluded
        )
        if left_boundary_ok and right_boundary_ok and outside_excluded_ranges:
            return (EvidenceSpan(start, end, source[start:end]),)
        position = start + 1


def _is_cjk(character: str) -> bool:
    """Whether a character belongs to a script without space word breaks."""

    codepoint = ord(character)
    return (
        0x3400 <= codepoint <= 0x4DBF
        or 0x4E00 <= codepoint <= 0x9FFF
        or 0x3040 <= codepoint <= 0x30FF
        or 0xAC00 <= codepoint <= 0xD7AF
    )


def _match_contiguous(
    evidence: str,
    source: str,
) -> tuple[EvidenceSpan, ...]:
    if not evidence or not source:
        return ()

    literal = _find_literal_in_source(evidence, source)
    if literal:
        return literal

    # Non-literal ellipsis cannot be normalized away
    if _ELLIPSIS_RE.search(evidence):
        return ()

    return _find_normalized_contiguous_in_source(evidence, source)


def _normalization_kinds(
    evidence: str,
    canonical_evidence: str,
) -> tuple[str, ...]:
    if evidence.strip() == canonical_evidence:
        return ()

    kinds = []
    if re.sub(r"\s+", " ", evidence).strip() != evidence.strip():
        kinds.append("whitespace")
    if evidence.casefold() == canonical_evidence.casefold():
        kinds.append("case")
    if any(character in evidence for character in "\u2018\u2019\u201c\u201d"):
        kinds.append("quotes")
    if not kinds:
        kinds.append("edge_punctuation")
    return tuple(kinds)


def match_evidence(
    evidence,
    *,
    current_source: str,
    previous_context: str = "",
    wrong_speaker_source: str = "",
) -> EvidenceMatch:
    """Ground evidence in the designated source before diagnosing leaks."""

    if not isinstance(evidence, str) or not evidence.strip():
        return EvidenceMatch(status=EvidenceStatus.MALFORMED)

    current_spans = _match_contiguous(evidence, current_source)
    if current_spans:
        canonical = current_spans[0].text
        return EvidenceMatch(
            status=EvidenceStatus.CURRENT_SOURCE,
            spans=current_spans,
            canonical_evidence=canonical,
            normalizations=_normalization_kinds(evidence, canonical),
        )

    if previous_context and _match_contiguous(evidence, previous_context):
        return EvidenceMatch(status=EvidenceStatus.PREVIOUS_CONTEXT)

    if wrong_speaker_source and _match_contiguous(evidence, wrong_speaker_source):
        return EvidenceMatch(status=EvidenceStatus.WRONG_SPEAKER)

    if _ELLIPSIS_RE.search(evidence):
        return EvidenceMatch(status=EvidenceStatus.NONCONTIGUOUS)

    return EvidenceMatch(status=EvidenceStatus.NOT_FOUND)


__all__ = ["EVIDENCE_MATCHER_VERSION", "match_evidence"]
