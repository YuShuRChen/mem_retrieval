import re
from typing import List, Set, Tuple
import networkx as nx

from src.methods.tag_graph.preference import PREFERENCE_TAG_ROOT, is_preference_tag
from src.methods.tag_graph.util import query_tokens, tag_leaf_tokens

from .config import LocalizedRetrievalConfig
from .context import CorpusView, RetrievalContext
from .contracts import NodeId, QueryTagCandidate, QueryTagSelection, SelectedQueryTag
from .corpus_stats import tokenize_tag
from .ontology_expansion import get_tag_branch


def compute_query_tag_similarity(
    query: str,
    tag: str,
    idf_token: dict[str, float],
    qtokens: set[str],
) -> float:
    """Calculates token IDF-weighted similarity between query and tag."""
    tag_tokens = tokenize_tag(tag)
    if not tag_tokens or not qtokens:
        return 0.0

    matching_tokens = qtokens & tag_tokens
    if not matching_tokens:
        return 0.0

    # Single generic token match penalty
    if len(matching_tokens) == 1:
        tok = next(iter(matching_tokens))
        tok_idf = idf_token.get(tok, 1.0)
        if tok_idf < 1.5 or tok in ("support", "group", "event", "activity", "time", "place", "person", "action", "item"):
            return 0.0

    intersection_idf = sum(idf_token.get(tok, 1.0) for tok in matching_tokens)
    total_tag_idf = sum(idf_token.get(tok, 1.0) for tok in tag_tokens)

    if total_tag_idf <= 0:
        return 0.0

    score = intersection_idf / total_tag_idf

    query_lower = query.lower()
    leaf = tag.split("/")[-1].lstrip("#").lower().replace("_", " ").replace("-", " ")
    if len(leaf) > 2 and leaf in query_lower:
        score *= 1.25

    non_cat_tokens = {t for t in tag_tokens if t not in ("who", "what", "when", "where", "why", "person", "event")}
    if non_cat_tokens and non_cat_tokens.issubset(qtokens):
        score *= 1.2

    return min(score, 1.5)


def extract_tags_from_query(
    query: str,
    ontology: nx.DiGraph,
    kg: nx.MultiDiGraph = None,
    specific_tokens: set[str] = None,
    preference_only: bool = False,
) -> list[str]:
    """Extracts tag strings directly from query text or token overlap."""
    found: set[str] = set()
    query_lower = query.lower()

    if specific_tokens is not None:
        tokens = specific_tokens
    else:
        tokens = query_tokens(query)

    tags_pool = set(str(n) for n in ontology.nodes)
    if kg is not None:
        tags_pool.update(n for n, d in kg.nodes(data=True) if d.get("kind") == "tag")

    pool_by_lower = {t.lower(): t for t in tags_pool}
    for m in re.findall(r"#([\w/-]+)", query_lower):
        canonical = pool_by_lower.get(m)
        if canonical and (is_preference_tag(canonical) == preference_only):
            found.add(canonical)

    for tag in tags_pool:
        if tag.lower() == "#who/me" or "system/" in tag.lower():
            continue
        if is_preference_tag(tag) != preference_only:
            continue
        leaf_tokens = tag_leaf_tokens(tag)
        if any(" " in lt and lt in query_lower for lt in leaf_tokens):
            found.add(tag)
            continue
        if leaf_tokens & tokens:
            found.add(tag)

    return list(found)


def select_query_tags(
    *,
    query: str,
    context: RetrievalContext,
    corpus: CorpusView,
    config: LocalizedRetrievalConfig,
    preference_only: bool,
) -> QueryTagSelection:
    """Selects and ranks candidate query tags based on retrieval configuration."""
    qtokens = query_tokens(query)
    ontology = context.ontology_graph
    kg = context.knowledge_graph

    tags_pool = set(str(t) for t in context.tag_pool if str(t).lower() != "#who/me" and "system/" not in str(t).lower())

    candidates: list[QueryTagCandidate] = []
    selected: list[SelectedQueryTag] = []

    if config.enable_token_idf:
        candidate_scores = []
        for tag in tags_pool:
            if is_preference_tag(tag) != preference_only:
                continue
            sim = compute_query_tag_similarity(query, tag, corpus.token_idf, qtokens)
            if sim >= 0.15:
                branch = get_tag_branch(tag, ontology)
                cand = QueryTagCandidate(
                    tag=tag,
                    match_score=sim,
                    matched_tokens=tuple(qtokens & tokenize_tag(tag)),
                    token_idf_contributions={t: corpus.token_idf.get(t, 1.0) for t in qtokens & tokenize_tag(tag)},
                    branch=branch,
                )
                candidates.append(cand)
                candidate_scores.append((tag, sim, branch, cand))

        candidate_scores.sort(key=lambda x: x[1], reverse=True)

        if config.use_branch_limit:
            seen_branches = set()
            for tag, sim, branch, cand in candidate_scores:
                if branch not in seen_branches:
                    seen_branches.add(branch)
                    selected.append(
                        SelectedQueryTag(
                            tag=tag,
                            weight=1.0,
                            match_score=sim,
                            matched_tokens=cand.matched_tokens,
                            token_idf_contributions=cand.token_idf_contributions,
                            branch=branch,
                        )
                    )
                    if len(seen_branches) >= config.max_query_branches:
                        break
        else:
            for tag, sim, branch, cand in candidate_scores[:config.max_query_tags]:
                selected.append(
                    SelectedQueryTag(
                        tag=tag,
                        weight=1.0,
                        match_score=sim,
                        matched_tokens=cand.matched_tokens,
                        token_idf_contributions=cand.token_idf_contributions,
                        branch=branch,
                    )
                )

        if not selected and preference_only and (PREFERENCE_TAG_ROOT in ontology or PREFERENCE_TAG_ROOT in kg):
            selected = [
                SelectedQueryTag(
                    tag=PREFERENCE_TAG_ROOT,
                    weight=1.0,
                    match_score=1.0,
                    matched_tokens=(),
                    token_idf_contributions={},
                    branch="preference",
                )
            ]
    else:
        generic_threshold = max(3, int(0.15 * corpus.document_count))
        specific_qtokens = {qt for qt in qtokens if corpus.lexical_document_frequency.get(qt, 0) <= generic_threshold}
        query_tags = extract_tags_from_query(query, ontology, kg, specific_qtokens, preference_only=preference_only)
        if preference_only and not query_tags and (PREFERENCE_TAG_ROOT in ontology or PREFERENCE_TAG_ROOT in kg):
            query_tags = [PREFERENCE_TAG_ROOT]
        for q_tag in query_tags:
            b = get_tag_branch(q_tag, ontology)
            cand = QueryTagCandidate(
                tag=q_tag,
                match_score=1.0,
                matched_tokens=tuple(qtokens & tokenize_tag(q_tag)),
                token_idf_contributions={},
                branch=b,
            )
            candidates.append(cand)
            selected.append(
                SelectedQueryTag(
                    tag=q_tag,
                    weight=1.0,
                    match_score=1.0,
                    matched_tokens=cand.matched_tokens,
                    token_idf_contributions={},
                    branch=b,
                )
            )

    return QueryTagSelection(candidates=tuple(candidates), selected=tuple(selected))
