from typing import Any, Dict, List, Sequence

from src.methods.tag_graph.models import RetrievalHit

from .context import CorpusView
from .contracts import NodeId, QueryTagSelection, TagScoreResult


def build_file_diagnostics(
    *,
    file_node: NodeId,
    selection: QueryTagSelection,
    tag_scores: TagScoreResult,
    lexical_score: float,
    recency_multiplier: float,
    corpus: CorpusView,
) -> Dict[str, Any]:
    """Constructs the diagnostic payload for a single retrieved file hit."""
    return {
        "candidate_query_tags": [(sqt.tag, sqt.match_score) for sqt in selection.selected],
        "selected_query_tags": [(sqt.tag, sqt.match_score, sqt.branch) for sqt in selection.selected],
        "token_idf_contributions": dict(corpus.token_idf),
        "complete_tag_idf": dict(corpus.tag_idf),
        "direct_tag_contribution": tag_scores.direct_contrib_by_file.get(file_node, 0.0),
        "ancestor_contribution": tag_scores.ancestor_contrib_by_file.get(file_node, 0.0),
        "descendant_contribution": tag_scores.descendant_contrib_by_file.get(file_node, 0.0),
        "sibling_contribution": tag_scores.sibling_contrib_by_file.get(file_node, 0.0),
        "branches_used": list(tag_scores.branches_used_by_file.get(file_node, ())),
        "redundant_contributions_removed": tag_scores.redundant_removed_by_file.get(file_node, False),
        "normalized_tag_score": tag_scores.tag_scores_by_file.get(file_node, 0.0),
        "lexical_content_score": lexical_score,
        "recency_multiplier": recency_multiplier,
    }


def add_gold_rank_diagnostics(
    *,
    ranked_hits: Sequence[RetrievalHit],
    gold_evidence_paths: Sequence[str] | None,
) -> None:
    """Enriches ranked RetrievalHits with gold ranks and score margin diagnostics."""
    if not gold_evidence_paths:
        return

    gold_ranks = []
    for rank, h in enumerate(ranked_hits, start=1):
        if any(str(h.path).endswith(gp) or gp in str(h.path) for gp in gold_evidence_paths):
            gold_ranks.append(rank)

    top_gold_score = None
    top_non_gold_score = None
    for h in ranked_hits:
        is_gold = any(str(h.path).endswith(gp) or gp in str(h.path) for gp in gold_evidence_paths)
        if is_gold and top_gold_score is None:
            top_gold_score = h.score
        elif not is_gold and top_non_gold_score is None:
            top_non_gold_score = h.score

    margin = (top_gold_score - top_non_gold_score) if (top_gold_score is not None and top_non_gold_score is not None) else None

    for h in ranked_hits:
        if "diagnostics" in h.metadata:
            h.metadata["diagnostics"]["gold_ranks"] = gold_ranks
            h.metadata["diagnostics"]["gold_top_margin"] = margin
