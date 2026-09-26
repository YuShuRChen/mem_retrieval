"""Session candidate filtering before note or session ranking.

The filter returns an unordered set. Gold annotations and ranking scores are
deliberately absent from this interface.
"""

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Literal

from src.methods.tag_graph.token_comparison import GENERIC_ROOT_TOKENS, comparison_tokens


FilterMode = Literal["all", "lexical", "tags", "union"]
TokenNormalization = Literal["exact", "morphological"]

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
