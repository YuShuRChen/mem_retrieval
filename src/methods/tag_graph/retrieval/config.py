from dataclasses import dataclass, field
from typing import Any, Dict, Mapping


@dataclass(frozen=True)
class LocalizedRetrievalConfig:
    mode: str = "baseline"
    use_tfidf: bool = True
    enable_recency: bool = True
    enable_siblings: bool = True
    enable_token_idf: bool = False
    enable_tag_idf: bool = False
    max_per_branch: bool = False
    enable_normalization: bool = False
    max_query_tags: int = 8
    max_query_branches: int = 5
    use_branch_limit: bool = True
    rel_weights: Mapping[str, float] = field(
        default_factory=lambda: {
            "direct": 1.00,
            "descendant": 0.50,
            "ancestor": 0.20,
            "sibling": 0.20,
        }
    )
    debug_diagnostics: bool = False


def resolve_localized_config(
    *,
    mode: str = "baseline",
    use_tfidf: bool = True,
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
) -> LocalizedRetrievalConfig:
    """Resolves mode defaults and explicit parameter overrides into LocalizedRetrievalConfig."""
    recency = enable_recency
    siblings = enable_siblings
    token_idf = enable_token_idf
    tag_idf = enable_tag_idf
    per_branch = max_per_branch
    normalization = enable_normalization

    if mode == "full_specificity":
        if token_idf is None: token_idf = True
        if tag_idf is None: tag_idf = True
        if per_branch is None: per_branch = True
        if normalization is None: normalization = True
        if recency is None: recency = False
        if siblings is None: siblings = False
    elif mode == "no_recency":
        if recency is None: recency = False
    elif mode == "no_siblings":
        if siblings is None: siblings = False
    elif mode == "token_idf_match":
        if token_idf is None: token_idf = True
    elif mode == "complete_tag_idf":
        if token_idf is None: token_idf = True
        if tag_idf is None: tag_idf = True
    elif mode == "max_per_branch":
        if token_idf is None: token_idf = True
        if tag_idf is None: tag_idf = True
        if per_branch is None: per_branch = True

    # Fallback defaults
    if recency is None: recency = True
    if siblings is None: siblings = True
    if token_idf is None: token_idf = False
    if tag_idf is None: tag_idf = False
    if per_branch is None: per_branch = False
    if normalization is None: normalization = False

    if rel_weights is None:
        rel_weights_map = {
            "direct": 1.00,
            "descendant": 0.50,
            "ancestor": 0.20,
            "sibling": 0.00 if not siblings else 0.20,
        }
    else:
        rel_weights_map = dict(rel_weights)

    return LocalizedRetrievalConfig(
        mode=mode,
        use_tfidf=use_tfidf,
        enable_recency=recency,
        enable_siblings=siblings,
        enable_token_idf=token_idf,
        enable_tag_idf=tag_idf,
        max_per_branch=per_branch,
        enable_normalization=normalization,
        max_query_tags=max_query_tags,
        max_query_branches=max_query_branches,
        use_branch_limit=use_branch_limit,
        rel_weights=rel_weights_map,
        debug_diagnostics=debug_diagnostics,
    )
