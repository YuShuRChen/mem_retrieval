from typing import Set

from src.methods.tag_graph.util import query_tokens

from .context import CorpusView
from .contracts import NodeId


def _content_overlap(query_tokens: Set[str], content: str) -> float:
    if not query_tokens or not content:
        return 0.0
    lc = content.lower()
    hits = sum(1 for t in query_tokens if t in lc)
    return hits / len(query_tokens)


def score_lexical_overlap(
    *,
    query_tokens: Set[str],
    file_node: NodeId,
    corpus: CorpusView,
    use_tfidf: bool = True,
) -> float:
    """Computes note-body lexical TF-IDF overlap for a given file node."""
    if not use_tfidf or not query_tokens:
        return 0.0

    tokens = corpus.file_tokens.get(file_node, frozenset())
    matched_tokens = query_tokens & tokens
    if not matched_tokens:
        return 0.0

    idf = corpus.lexical_idf
    matched_idf_sum = sum(idf.get(t, 1.0) for t in matched_tokens)
    total_idf_sum = sum(idf.get(t, 1.0) for t in query_tokens)

    if total_idf_sum <= 0:
        return 0.0

    return matched_idf_sum / total_idf_sum
