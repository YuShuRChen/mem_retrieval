"""Session candidate filtering before note or session ranking.

The filter returns an unordered set. Gold annotations and ranking scores are
deliberately absent from this interface.
"""

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Literal, Mapping

from src.methods.tag_graph.token_comparison import GENERIC_ROOT_TOKENS, comparison_tokens


FilterMode = Literal["all", "lexical", "tags", "union"]
TokenNormalization = Literal["exact", "morphological"]
FusionStrategy = Literal[
    "tags",
    "body",
    "union",
    "intersection",
    "two_tier",
    "adaptive_fallback",
]

_STOPWORDS = frozenset(
    "a an and are as at be been by did do does for from had has have how i in "
    "is it its me my of on or our she that the their them there these they "
    "this to was were what when where which who why will with would you your".split()
)


def filter_tokens(text: str) -> frozenset[str]:
    """Use the same deterministic normalization for queries, bodies, and tags."""
    return frozenset(
        token for token in re.findall(r"[a-z0-9]+", text.lower())
        if token not in _STOPWORDS and (len(token) > 1 or token.isdigit())
    )


@dataclass(frozen=True)
class SessionFeatures:
    session_id: str
    lexical_tokens: frozenset[str]
    tag_tokens: frozenset[str]
    note_count: int
    tag_paths: frozenset[str] = frozenset()
    faceted_tag_paths: frozenset[str] = frozenset()


@dataclass(frozen=True)
class FusedCandidate:
    """One selected unit with channel provenance retained for later ranking."""

    session_id: str
    matched_by_tags: bool
    matched_by_body: bool
    matched_by_facet: bool
    tier: int


@dataclass(frozen=True)
class CandidateFusionResult:
    """Unranked candidate membership plus deterministic channel tiers."""

    candidates: tuple[FusedCandidate, ...]
    tag_candidates: frozenset[str]
    body_candidates: frozenset[str]
    body_fallback_used: bool
    facet_candidates: frozenset[str] = frozenset()
    facet_expansion_used: bool = False

    @property
    def candidate_ids(self) -> frozenset[str]:
        return frozenset(candidate.session_id for candidate in self.candidates)

    @property
    def provenance(self) -> Mapping[str, FusedCandidate]:
        return {candidate.session_id: candidate for candidate in self.candidates}


def fuse_candidate_channels(
    tag_candidates: Iterable[str],
    body_candidates: Iterable[str],
    *,
    strategy: FusionStrategy,
    fallback_max_tag_candidates: int = 0,
) -> CandidateFusionResult:
    """Combine tag and note-body matches without consulting relevance labels.

    ``two_tier`` has the same unbounded membership as ``union``. Its tag
    matches occupy tier 1 and body-only matches occupy tier 2 so a later
    ranking experiment can assign different priors. ``adaptive_fallback``
    adds body matches only when the number of tag candidates is at or below
    the configured threshold.
    """
    if strategy not in (
        "tags",
        "body",
        "union",
        "intersection",
        "two_tier",
        "adaptive_fallback",
    ):
        raise ValueError(f"Unsupported fusion strategy: {strategy}")
    if fallback_max_tag_candidates < 0:
        raise ValueError("fallback_max_tag_candidates must be nonnegative")

    tags = frozenset(tag_candidates)
    body = frozenset(body_candidates)
    body_fallback_used = False
    if strategy == "tags":
        selected = tags
    elif strategy == "body":
        selected = body
    elif strategy in ("union", "two_tier"):
        selected = tags | body
    elif strategy == "intersection":
        selected = tags & body
    else:
        body_fallback_used = len(tags) <= fallback_max_tag_candidates
        selected = tags | body if body_fallback_used else tags

    candidates = tuple(
        FusedCandidate(
            session_id=session_id,
            matched_by_tags=session_id in tags,
            matched_by_body=session_id in body,
            matched_by_facet=False,
            tier=(
                2
                if strategy in ("two_tier", "adaptive_fallback")
                and session_id not in tags
                else 1
            ),
        )
        for session_id in sorted(selected)
    )
    return CandidateFusionResult(
        candidates=candidates,
        tag_candidates=tags,
        body_candidates=body,
        body_fallback_used=body_fallback_used,
    )


def infer_query_facets(query: str) -> frozenset[str]:
    """Infer 5W tag facets from explicit interrogative wording."""
    words = tuple(re.findall(r"[a-z]+", query.casefold()))
    word_set = frozenset(words)
    facets = set(word_set & {"who", "when", "where", "why"})
    if word_set & {"what", "which"}:
        facets.add("what")
    if "how" in word_set:
        how_index = words.index("how")
        following = words[how_index + 1] if how_index + 1 < len(words) else ""
        facets.add("when" if following in {"long", "often"} else "what")
    return frozenset(facets)


def facet_candidate_ids(
    sessions: Iterable[SessionFeatures],
    facets: Iterable[str],
) -> frozenset[str]:
    """Return units carrying at least one requested 5W tag facet."""
    requested = frozenset(facets)
    if not requested:
        return frozenset()
    return frozenset(
        session.session_id
        for session in sessions
        if any(
            faceted_path.partition(":")[0] in requested
            for faceted_path in session.faceted_tag_paths
        )
    )


def expand_candidates_by_facet(
    result: CandidateFusionResult,
    facet_candidates: Iterable[str],
    *,
    max_base_candidates: int | None,
) -> CandidateFusionResult:
    """Add matching 5W-facet units as tier 3 under a deterministic gate.

    A ``None`` gate always expands. Otherwise expansion occurs only when the
    existing fused candidate count is at or below the supplied threshold.
    """
    if max_base_candidates is not None and max_base_candidates < 0:
        raise ValueError("max_base_candidates must be nonnegative or None")
    facets = frozenset(facet_candidates)
    use_expansion = (
        max_base_candidates is None
        or len(result.candidates) <= max_base_candidates
    )
    selected = result.candidate_ids | facets if use_expansion else result.candidate_ids
    previous = result.provenance
    candidates = tuple(
        FusedCandidate(
            session_id=session_id,
            matched_by_tags=(
                previous[session_id].matched_by_tags
                if session_id in previous
                else False
            ),
            matched_by_body=(
                previous[session_id].matched_by_body
                if session_id in previous
                else False
            ),
            matched_by_facet=session_id in facets,
            tier=(previous[session_id].tier if session_id in previous else 3),
        )
        for session_id in sorted(selected)
    )
    return CandidateFusionResult(
        candidates=candidates,
        tag_candidates=result.tag_candidates,
        body_candidates=result.body_candidates,
        body_fallback_used=result.body_fallback_used,
        facet_candidates=facets,
        facet_expansion_used=use_expansion,
    )


def merge_candidate_expansion(
    result: CandidateFusionResult,
    candidate_ids: Iterable[str],
    *,
    tier: int = 4,
) -> CandidateFusionResult:
    """Add candidates reached by a later structural retrieval stage.

    Existing channel provenance is preserved. Newly reached candidates are
    deliberately not described as tag, body, or 5W matches because the caller
    reached them through another graph operation.
    """
    if tier < 1:
        raise ValueError("candidate tier must be positive")
    added = frozenset(candidate_ids)
    previous = result.provenance
    selected = result.candidate_ids | added
    candidates = tuple(
        previous[session_id]
        if session_id in previous
        else FusedCandidate(
            session_id=session_id,
            matched_by_tags=False,
            matched_by_body=False,
            matched_by_facet=False,
            tier=tier,
        )
        for session_id in sorted(selected)
    )
    return CandidateFusionResult(
        candidates=candidates,
        tag_candidates=result.tag_candidates,
        body_candidates=result.body_candidates,
        body_fallback_used=result.body_fallback_used,
        facet_candidates=result.facet_candidates,
        facet_expansion_used=result.facet_expansion_used,
    )


class SessionFilter:
    """Boolean candidate generator over a case's indexed sessions."""

    def __init__(
        self,
        sessions: Iterable[SessionFeatures],
        *,
        normalization: TokenNormalization = "morphological",
    ):
        if normalization not in ("exact", "morphological"):
            raise ValueError(f"Unsupported token normalization: {normalization}")
        self.normalization = normalization
        self.sessions = tuple(sessions)
        ids = [session.session_id for session in self.sessions]
        if len(ids) != len(set(ids)):
            raise ValueError("Session IDs must be unique within a case")
        self._expanded = {
            session.session_id: (
                comparison_tokens(" ".join(session.lexical_tokens)),
                comparison_tokens(" ".join(session.tag_tokens)),
            )
            for session in self.sessions
        } if normalization == "morphological" else {}
        self._path_tokens: dict[str, frozenset[str]] = {}
        self._path_sessions: dict[str, set[str]] = defaultdict(set)
        for session in self.sessions:
            for path in session.tag_paths:
                if path not in self._path_tokens:
                    words = filter_tokens(path.replace("/", " ").replace("_", " "))
                    self._path_tokens[path] = (
                        comparison_tokens(" ".join(words))
                        if normalization == "morphological" else words
                    )
                parts = path.split("/")
                for length in range(2, len(parts) + 1):
                    self._path_sessions["/".join(parts[:length])].add(session.session_id)

    def filter(
        self,
        query: str,
        *,
        mode: FilterMode,
        min_overlap: int = 1,
        parent_hops: int = 0,
    ) -> frozenset[str]:
        if mode not in ("all", "lexical", "tags", "union"):
            raise ValueError(f"Unsupported session filter mode: {mode}")
        if min_overlap < 1:
            raise ValueError("min_overlap must be positive")
        if parent_hops not in (0, 1, 2):
            raise ValueError("parent_hops must be 0, 1, or 2")
        if mode == "all":
            return frozenset(session.session_id for session in self.sessions)

        tokens = filter_tokens(query)
        # Empty tokenization should not silently discard every session.
        if not tokens:
            return frozenset(session.session_id for session in self.sessions)

        kept = set()
        query_forms = (
            {
                token: (comparison_tokens(token) - GENERIC_ROOT_TOKENS) | {token}
                for token in tokens
            }
            if self.normalization == "morphological" else {}
        )
        for session in self.sessions:
            if self.normalization == "morphological":
                lexical_tokens, tag_tokens = self._expanded[session.session_id]
                lexical = sum(bool(forms & lexical_tokens) for forms in query_forms.values()) >= min_overlap
                tags = sum(bool(forms & tag_tokens) for forms in query_forms.values()) >= min_overlap
            else:
                lexical = len(tokens & session.lexical_tokens) >= min_overlap
                tags = len(tokens & session.tag_tokens) >= min_overlap
            if (
                (mode == "lexical" and lexical)
                or (mode == "tags" and tags)
                or (mode == "union" and (lexical or tags))
            ):
                kept.add(session.session_id)
        if parent_hops == 0:
            return frozenset(kept)

        # Expand only from tag paths that actually match the query. A body-only
        # hit cannot turn all of its unrelated tags into expansion seeds.
        query_forms = query_forms or {token: frozenset({token}) for token in tokens}
        matched_forms = frozenset().union(*query_forms.values())
        parents: set[str] = set()
        for session in self.sessions:
            if session.session_id not in kept:
                continue
            for path in session.tag_paths:
                if not matched_forms & self._path_tokens[path]:
                    continue
                parts = path.split("/")
                for hops in range(1, parent_hops + 1):
                    if len(parts) - hops >= 2:
                        parents.add("/".join(parts[:-hops]))

        for parent in parents:
            kept.update(self._path_sessions.get(parent, ()))
        return frozenset(kept)
