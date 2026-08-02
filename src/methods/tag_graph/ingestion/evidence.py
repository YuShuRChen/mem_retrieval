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
_MAX_ELLIPSIS_SEGMENTS = 3
_MIN_ELLIPSIS_SEGMENT_TOKENS = 2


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
            tokens.append(
                _Token(normalized, match.start(), match.end())
            )
    return tokens


def _evidence_segments(evidence: str) -> list[list[str]] | None:
    raw_segments = _ELLIPSIS_RE.split(evidence)
    uses_ellipsis = len(raw_segments) > 1
    if uses_ellipsis and len(raw_segments) > _MAX_ELLIPSIS_SEGMENTS:
        return None

    segments = []
    for raw_segment in raw_segments:
        tokens = [token.normalized for token in _tokenize(raw_segment)]
        if not tokens:
            return None
        if (
            uses_ellipsis
            and len(tokens) < _MIN_ELLIPSIS_SEGMENT_TOKENS
        ):
            return None
        segments.append(tokens)
    return segments


def _find_in_source(
    segments: list[list[str]],
    source: str,
) -> tuple[EvidenceSpan, ...]:
    source_tokens = _tokenize(source)
    position = 0
    spans = []
    for segment in segments:
        width = len(segment)
        match_index = None
        for index in range(position, len(source_tokens) - width + 1):
            if [
                token.normalized
                for token in source_tokens[index:index + width]
            ] == segment:
                match_index = index
                break
        if match_index is None:
            return ()

        matched_tokens = source_tokens[
            match_index:match_index + width
        ]
        start = matched_tokens[0].start
        end = matched_tokens[-1].end
        spans.append(EvidenceSpan(start, end, source[start:end]))
        position = match_index + width
    return tuple(spans)


def _find_literal_in_source(
    evidence: str,
    source: str,
) -> tuple[EvidenceSpan, ...]:
    literal = evidence.strip()
    if not literal or _ELLIPSIS_RE.search(literal):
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
        outside_excluded_ranges = not any(
            start < range_end and end > range_start
            for range_start, range_end in excluded
        )
        if left_boundary_ok and right_boundary_ok and outside_excluded_ranges:
            return (EvidenceSpan(start, end, source[start:end]),)
        position = start + 1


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

    segments = _evidence_segments(evidence)
    if segments is None:
        return EvidenceMatch(status=EvidenceStatus.MALFORMED)

    current_spans = (
        _find_literal_in_source(evidence, current_source)
        or _find_in_source(segments, current_source)
    )
    if current_spans:
        canonical = " ... ".join(span.text for span in current_spans)
        return EvidenceMatch(
            status=EvidenceStatus.CURRENT_SOURCE,
            spans=current_spans,
            canonical_evidence=canonical,
            normalizations=_normalization_kinds(evidence, canonical),
        )

    if previous_context and (
        _find_literal_in_source(evidence, previous_context)
        or _find_in_source(segments, previous_context)
    ):
        return EvidenceMatch(status=EvidenceStatus.PREVIOUS_CONTEXT)

    if (
        wrong_speaker_source
        and (
            _find_literal_in_source(evidence, wrong_speaker_source)
            or _find_in_source(segments, wrong_speaker_source)
        )
    ):
        return EvidenceMatch(status=EvidenceStatus.WRONG_SPEAKER)

    return EvidenceMatch(status=EvidenceStatus.NOT_FOUND)


__all__ = ["EVIDENCE_MATCHER_VERSION", "match_evidence"]
