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
_UNDERSCORE_RUN_RE = re.compile(r"_{2,}")
_PLACEHOLDER_SENTINEL = "\ue000"
_EXPORT_SUFFIXES = ("share prompt", "\uC9C0\uAE08 \uBC88\uC5ED\uD558\uAE30")
PLAIN_SOURCE_FORMAT = "plain"
LONGMEMEVAL_EXPORT_SOURCE_FORMAT = "longmemeval_export_v1"
_MARKDOWN_ESCAPABLE = frozenset("\\`*_{}[]<>()#+-.!|")
_LONGMEMEVAL_EXPORT_SUFFIX_RE = re.compile(
    r"(?:"
    r"1\s*/\s*1"
    r"(?:\s*지금\s*번역하기"
    r"(?:(?:Copy){1,2}\s*HTML\s*Read\s+Aloud\s*⏹️?\s*Stop"
    r"\s*\d+\s*chars?\s*\|\s*\d+\s*words?)?"
    r")?"
    r"|지금\s*번역하기"
    r"(?:(?:Copy){1,2}\s*HTML\s*Read\s+Aloud\s*⏹️?\s*Stop"
    r"\s*\d+\s*chars?\s*\|\s*\d+\s*words?)?"
    r")\s*$",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class _Token:
    normalized: str
    start: int
    end: int


@dataclass(frozen=True)
class _RenderedView:
    text: str
    starts: tuple[int, ...]
    ends: tuple[int, ...]


def _is_blank_placeholder_run(text: str, start: int, end: int) -> bool:
    """Recognize blank runs without weakening ordinary identifier matching.

    Two underscores count only as a standalone blank. Longer runs may be
    attached on one side, as in ``always_____``, but a run surrounded by word
    characters remains part of an identifier such as ``foo___bar``.
    """

    width = end - start
    left_is_word = start > 0 and text[start - 1].isalnum()
    right_is_word = end < len(text) and text[end].isalnum()
    if left_is_word and right_is_word:
        return False
    if width == 2:
        return not left_is_word and not right_is_word
    return True


def _collapse_blank_placeholders(view: _RenderedView) -> tuple[_RenderedView, int]:
    """Collapse recognized blank runs while retaining original offsets."""

    rendered: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    placeholder_count = 0
    index = 0
    while index < len(view.text):
        match = _UNDERSCORE_RUN_RE.match(view.text, index)
        if match is not None and _is_blank_placeholder_run(
            view.text, match.start(), match.end()
        ):
            rendered.append(_PLACEHOLDER_SENTINEL)
            starts.append(view.starts[match.start()])
            ends.append(view.ends[match.end() - 1])
            placeholder_count += 1
            index = match.end()
            continue
        rendered.append(view.text[index])
        starts.append(view.starts[index])
        ends.append(view.ends[index])
        index += 1
    return (
        _RenderedView(
            text="".join(rendered),
            starts=tuple(starts),
            ends=tuple(ends),
        ),
        placeholder_count,
    )


def _normalize_token(token: str) -> str:
    return unicodedata.normalize("NFKC", token).casefold()


def _markdown_url_ranges(text: str) -> tuple[tuple[int, int], ...]:
    ranges = []
    for match in re.finditer(r"\[([^\]]+)\]\(([^)]*)\)", text):
        label_end = match.start(1) + len(match.group(1))
        ranges.append((label_end, match.end()))
    return tuple(ranges)


def _longmemeval_export_content_end(text: str) -> int:
    match = _LONGMEMEVAL_EXPORT_SUFFIX_RE.search(text)
    return match.start() if match is not None else len(text)


def _rendered_view(
    text: str,
    *,
    source_format: str = PLAIN_SOURCE_FORMAT,
) -> _RenderedView:
    """Return a display-equivalent view with offsets into the original text."""

    content_end = (
        _longmemeval_export_content_end(text)
        if source_format == LONGMEMEVAL_EXPORT_SOURCE_FORMAT
        else len(text)
    )
    rendered: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    index = 0
    while index < content_end:
        character = text[index]
        if (
            character == "\\"
            and index + 1 < content_end
            and text[index + 1] in _MARKDOWN_ESCAPABLE
        ):
            index += 1
            character = text[index]
        if character.isspace():
            whitespace_start = index
            while index + 1 < content_end and text[index + 1].isspace():
                index += 1
            if rendered and rendered[-1] != " ":
                rendered.append(" ")
                starts.append(whitespace_start)
                ends.append(index + 1)
        else:
            rendered.append(character)
            starts.append(index)
            ends.append(index + 1)
        index += 1

    if rendered and rendered[-1] == " ":
        rendered.pop()
        starts.pop()
        ends.pop()
    return _RenderedView(
        text="".join(rendered),
        starts=tuple(starts),
        ends=tuple(ends),
    )


def _find_rendered_literal_in_source(
    evidence: str,
    source: str,
    *,
    source_format: str,
) -> tuple[EvidenceSpan, ...]:
    evidence_view = _rendered_view(evidence.strip())
    literal = evidence_view.text
    if not literal:
        return ()
    source_view = _rendered_view(source, source_format=source_format)
    excluded = _markdown_url_ranges(source)
    position = 0
    while True:
        start_in_view = source_view.text.find(literal, position)
        if start_in_view < 0:
            return ()
        end_in_view = start_in_view + len(literal)
        left_boundary_ok = not (
            literal[0].isalnum()
            and start_in_view > 0
            and (
                source_view.text[start_in_view - 1].isalnum()
                or source_view.text[start_in_view - 1] == "_"
            )
        )
        right_boundary_ok = not (
            literal[-1].isalnum()
            and end_in_view < len(source_view.text)
            and (
                source_view.text[end_in_view].isalnum()
                or source_view.text[end_in_view] == "_"
            )
        )
        original_start = source_view.starts[start_in_view]
        original_end = source_view.ends[end_in_view - 1]
        outside_excluded_ranges = not any(
            original_start < range_end and original_end > range_start
            for range_start, range_end in excluded
        )
        if left_boundary_ok and right_boundary_ok and outside_excluded_ranges:
            return (
                EvidenceSpan(
                    original_start,
                    original_end,
                    source[original_start:original_end],
                ),
            )
        position = start_in_view + 1


def _find_placeholder_equivalent_in_source(
    evidence: str,
    source: str,
    *,
    source_format: str,
) -> tuple[EvidenceSpan, ...]:
    """Match display-equivalent fill-in-the-blank runs of differing widths."""

    evidence_rendered = _rendered_view(evidence.strip())
    evidence_view, evidence_placeholders = _collapse_blank_placeholders(
        evidence_rendered
    )
    if evidence_placeholders == 0 or not evidence_view.text:
        return ()

    source_rendered = _rendered_view(source, source_format=source_format)
    source_view, source_placeholders = _collapse_blank_placeholders(
        source_rendered
    )
    if source_placeholders == 0:
        return ()

    literal = evidence_view.text
    excluded = _markdown_url_ranges(source)
    position = 0
    while True:
        start_in_view = source_view.text.find(literal, position)
        if start_in_view < 0:
            return ()
        end_in_view = start_in_view + len(literal)
        left_boundary_ok = not (
            literal[0].isalnum()
            and start_in_view > 0
            and (
                source_view.text[start_in_view - 1].isalnum()
                or source_view.text[start_in_view - 1] == "_"
            )
        )
        right_boundary_ok = not (
            literal[-1].isalnum()
            and end_in_view < len(source_view.text)
            and (
                source_view.text[end_in_view].isalnum()
                or source_view.text[end_in_view] == "_"
            )
        )
        original_start = source_view.starts[start_in_view]
        original_end = source_view.ends[end_in_view - 1]
        outside_excluded_ranges = not any(
            original_start < range_end and original_end > range_start
            for range_start, range_end in excluded
        )
        if left_boundary_ok and right_boundary_ok and outside_excluded_ranges:
            return (
                EvidenceSpan(
                    original_start,
                    original_end,
                    source[original_start:original_end],
                ),
            )
        position = start_in_view + 1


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
    *,
    source_format: str = PLAIN_SOURCE_FORMAT,
) -> tuple[EvidenceSpan, ...]:
    if not evidence or not source:
        return ()

    literal = _find_literal_in_source(evidence, source)
    if literal:
        return literal

    rendered_literal = _find_rendered_literal_in_source(
        evidence,
        source,
        source_format=source_format,
    )
    if rendered_literal:
        return rendered_literal

    placeholder_equivalent = _find_placeholder_equivalent_in_source(
        evidence,
        source,
        source_format=source_format,
    )
    if placeholder_equivalent:
        return placeholder_equivalent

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
    collapsed_evidence = re.sub(r"\s+", " ", evidence).strip()
    collapsed_canonical = re.sub(r"\s+", " ", canonical_evidence).strip()
    if (
        collapsed_evidence != evidence.strip()
        or collapsed_canonical != canonical_evidence.strip()
    ):
        kinds.append("whitespace")
    if (
        _rendered_view(evidence.strip()).text
        == _rendered_view(canonical_evidence).text
        and "\\" in canonical_evidence
    ):
        kinds.append("markdown_escape")
    evidence_placeholder_view, evidence_placeholder_count = (
        _collapse_blank_placeholders(_rendered_view(evidence.strip()))
    )
    canonical_placeholder_view, canonical_placeholder_count = (
        _collapse_blank_placeholders(_rendered_view(canonical_evidence))
    )
    placeholder_equivalent = (
        evidence_placeholder_count > 0
        and canonical_placeholder_count > 0
        and evidence_placeholder_view.text == canonical_placeholder_view.text
    )
    if placeholder_equivalent:
        if (
            _rendered_view(evidence.strip()).text
            != _rendered_view(canonical_evidence).text
        ):
            kinds.append("placeholder_width")
        if "\\" in canonical_evidence and "markdown_escape" not in kinds:
            kinds.append("markdown_escape")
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
    source_format: str = PLAIN_SOURCE_FORMAT,
) -> EvidenceMatch:
    """Ground evidence in the designated source before diagnosing leaks."""

    if not isinstance(evidence, str) or not evidence.strip():
        return EvidenceMatch(status=EvidenceStatus.MALFORMED)

    current_spans = _match_contiguous(
        evidence,
        current_source,
        source_format=source_format,
    )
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

    if wrong_speaker_source and _match_contiguous(
        evidence,
        wrong_speaker_source,
        source_format=source_format,
    ):
        return EvidenceMatch(status=EvidenceStatus.WRONG_SPEAKER)

    if _ELLIPSIS_RE.search(evidence):
        return EvidenceMatch(status=EvidenceStatus.NONCONTIGUOUS)

    return EvidenceMatch(status=EvidenceStatus.NOT_FOUND)


__all__ = [
    "EVIDENCE_MATCHER_VERSION",
    "LONGMEMEVAL_EXPORT_SOURCE_FORMAT",
    "PLAIN_SOURCE_FORMAT",
    "match_evidence",
]
