"""Compatibility wrapper and legacy functions for TagGraph retrieval."""

from typing import Any, Dict, List, Set, Tuple

import networkx as nx

from src.methods.tag_graph.models import RetrievalHit

from .config import resolve_localized_config
from .context import RetrievalContext, build_retrieval_context
from .corpus_stats import (
    collect_file_tags,
    compute_tag_statistics,
    tokenize_tag,
)
from .lexical import _content_overlap
from .ontology_expansion import (
    get_directional_relationship,
    get_related_tags_with_distances,
    get_tag_branch,
    resolve_node_path,
)
from .query_matching import (
    compute_query_tag_similarity,
    extract_tags_from_query,
)
from .strategies.localized import LocalizedRetrievalStrategy


def compute_token_and_tag_idfs(
    files: List[Any], kg: nx.MultiDiGraph, ontology: nx.DiGraph
) -> Tuple[Dict[str, float], Dict[Any, float], Dict[Any, Set[Any]]]:
    """Compatibility wrapper for compute_token_and_tag_idfs."""
    f_tags = collect_file_tags(kg, files)
    stats = compute_tag_statistics(files=files, file_tags=f_tags, kg=kg, ontology=ontology)
    return (
        dict(stats.token_idf),
        dict(stats.tag_idf),
        {fpath: set(tags) for fpath, tags in stats.file_tags.items()}
    )


def _topic_of_file(kg: nx.MultiDiGraph, fpath: Any, context: RetrievalContext | None = None) -> str:
    """Compatibility wrapper for finding file parent topic."""
    if context is not None:
        top = context.topic_by_file.get(fpath)
        return str(top) if top is not None else ""
    for u, _, d in kg.in_edges(fpath, data=True):
        if d.get("kind") == "topic-file":
            return str(u)
    return ""


def retrieve(
    query: str,
    kg: nx.MultiDiGraph,
    ontology: nx.DiGraph,
    k: int = 3,
    use_tfidf: bool = True,
    preference_only: bool | None = None,
    mode: str = "baseline",
    enable_recency: bool | None = None,
    enable_siblings: bool | None = None,
    enable_token_idf: bool | None = None,
    enable_tag_idf: bool | None = None,
    max_per_branch: bool | None = None,
    enable_normalization: bool | None = None,
    max_query_tags: int = 8,
    max_query_branches: int = 5,
    use_branch_limit: bool = True,
    rel_weights: Dict[str, float] | None = None,
    debug_diagnostics: bool = False,
    gold_evidence_paths: List[str] | None = None,
    *,
    context: RetrievalContext | None = None,
) -> List[RetrievalHit]:
    """Compatibility wrapper delegating to LocalizedRetrievalStrategy."""
    if context is None:
        context = build_retrieval_context(kg, ontology)

    config = resolve_localized_config(
        mode=mode,
        use_tfidf=use_tfidf,
        enable_recency=enable_recency,
        enable_siblings=enable_siblings,
        enable_token_idf=enable_token_idf,
        enable_tag_idf=enable_tag_idf,
        max_per_branch=max_per_branch,
        enable_normalization=enable_normalization,
        max_query_tags=max_query_tags,
        max_query_branches=max_query_branches,
        use_branch_limit=use_branch_limit,
        rel_weights=rel_weights,
        debug_diagnostics=debug_diagnostics,
    )

    strategy = LocalizedRetrievalStrategy()
    return strategy.retrieve(
        query=query,
        context=context,
        config=config,
        limit=k,
        preference_only=preference_only,
        gold_evidence_paths=gold_evidence_paths,
    )
