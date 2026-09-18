import re
from typing import List, Mapping, Set, Tuple
import networkx as nx

from src.methods.tag_graph.preference import PREFERENCE_TAG_ROOT, is_preference_tag
from src.methods.tag_graph.util import query_tokens, tag_leaf_tokens

from .config import LocalizedRetrievalConfig
from .context import CorpusView, RetrievalContext
from .contracts import NodeId, QueryTagCandidate, QueryTagSelection, SelectedQueryTag
from .corpus_stats import tokenize_tag
from .ontology_expansion import get_tag_branch


GENERIC_CATEGORY_TOKENS = {
    "who", "what", "when", "where", "why", "person", "event",
    "support", "group", "activity", "time", "place", "action", "item", "category"
}


def is_numeric_token(tok: str) -> bool:
    """Returns True if token consists of numeric digits."""
    return tok.isdigit()


def is_ambiguous_short_token(tok: str) -> bool:
    """Returns True if token is a single-letter alphabetic token."""
    return len(tok) == 1 and tok.isalpha()


def is_informative_lexical_token(tok: str) -> bool:
    """Returns True if token is non-numeric, non-short, and not generic category root."""
    if is_numeric_token(tok) or is_ambiguous_short_token(tok):
        return False
    if tok.lower() in GENERIC_CATEGORY_TOKENS:
        return False
    return True


def norm_tok(t: str) -> str:
    """Simple token normalization to handle plurals like houses -> house."""
    lower = t.lower()
    if len(lower) > 3 and lower.endswith("s") and not lower.endswith("ss"):
        return lower[:-1]
    return lower


def compute_query_tag_similarity(
    query: str,
    tag: str,
    idf_token: dict[str, float],
    qtokens: set[str],
) -> float:
    """Calculates token IDF-weighted similarity between query and tag with numeric/short safeguards."""
    tag_tokens = tokenize_tag(tag)
    if not tag_tokens or not qtokens:
        return 0.0

    tag_tokens_norm = {norm_tok(t) for t in tag_tokens}
    qtokens_norm = {norm_tok(t) for t in qtokens}

    matching_tokens = qtokens_norm & tag_tokens_norm
    if not matching_tokens:
        return 0.0

    query_lower = query.lower()
    leaf = tag.split("/")[-1].lstrip("#").lower().replace("_", " ").replace("-", " ")
    is_multi_token_leaf_match = len(leaf.split()) > 1 and leaf in query_lower

    informative_matching = {t for t in matching_tokens if is_informative_lexical_token(t)}

    # Gate: Bare numeric or short tokens alone cannot seed a match unless part of a multi-token phrase/alias
    if not informative_matching and not is_multi_token_leaf_match:
        return 0.0

    # Single generic token match penalty
    if len(matching_tokens) == 1:
        tok = next(iter(matching_tokens))
        tok_idf = idf_token.get(tok, 1.0)
        if tok_idf < 1.5 or tok in GENERIC_CATEGORY_TOKENS:
            return 0.0

    intersection_idf = sum(idf_token.get(tok, 1.0) for tok in matching_tokens)
    total_tag_idf = sum(idf_token.get(tok, 1.0) for tok in tag_tokens_norm)

    if total_tag_idf <= 0:
        return 0.0

    score = intersection_idf / total_tag_idf

    if len(leaf) > 2 and leaf in query_lower:
        score *= 1.25

    non_cat_tokens = {norm_tok(t) for t in tag_tokens if t not in ("who", "what", "when", "where", "why", "person", "event")}
    if non_cat_tokens and non_cat_tokens.issubset(qtokens_norm):
        score *= 1.2

    return min(score, 1.5)


def extract_tags_from_query(
    query: str,
    ontology: nx.DiGraph,
    kg: nx.MultiDiGraph = None,
    specific_tokens: set[str] = None,
    preference_only: bool = False,
    alias_to_canonical: Mapping[str, Tuple[str, ...]] = None,
) -> list[str]:
    """Extracts tag strings directly from query text or token overlap, including aliases."""
    found: set[str] = set()
    tag_scores: dict[str, float] = {}
    query_lower = query.lower()

    if specific_tokens is not None:
        tokens = specific_tokens
    else:
        tokens = query_tokens(query)

    norm_tokens = {norm_tok(t) for t in tokens}

    tags_pool = {
        str(n) for n, d in ontology.nodes(data=True)
        if d.get("type") != "alias"
    }
    if kg is not None:
        tags_pool.update(n for n, d in kg.nodes(data=True) if d.get("kind") == "tag")

    pool_by_lower = {t.lower(): t for t in tags_pool}
    for m in re.findall(r"#([\w/-]+)", query_lower):
        canonical = pool_by_lower.get(m)
        if canonical and (is_preference_tag(canonical) == preference_only):
            found.add(canonical)
            tag_scores[canonical] = 10.0

    for tag in tags_pool:
        if tag.lower() == "#who/me" or "system/" in tag.lower():
            continue
        if is_preference_tag(tag) != preference_only:
            continue

        leaf_tokens = tag_leaf_tokens(tag)
        is_phrase = any(" " in lt and lt in query_lower for lt in leaf_tokens)

        norm_tag = {norm_tok(t) for t in tokenize_tag(tag)}
        norm_leaf = {norm_tok(lt) for lt in leaf_tokens}

        matching_leaf = norm_leaf & norm_tokens
        matching_tag = norm_tag & norm_tokens

        has_informative_support = any(is_informative_lexical_token(t) for t in matching_tag)

        if is_phrase or (matching_leaf and has_informative_support):
            found.add(tag)
            score = len(matching_leaf) + len(matching_tag) + (0.5 if has_informative_support else 0.0)
            tag_scores[tag] = max(tag_scores.get(tag, 0.0), score)

    if alias_to_canonical:
        for alias_str, canonical_list in alias_to_canonical.items():
            alias_lower = alias_str.lower()
            alias_toks = query_tokens(alias_str)
            if alias_lower in query_lower or (alias_toks and alias_toks.issubset(tokens)):
                for canonical in canonical_list:
                    if canonical in tags_pool and is_preference_tag(canonical) == preference_only:
                        found.add(canonical)
                        tag_scores[canonical] = max(tag_scores.get(canonical, 0.0), 5.0)

    sorted_found = sorted(list(found), key=lambda t: tag_scores.get(t, 0.0), reverse=True)
    return sorted_found


def select_query_tags(
    *,
    query: str,
    context: RetrievalContext,
    corpus: CorpusView,
    config: LocalizedRetrievalConfig,
    preference_only: bool,
) -> QueryTagSelection:
    """Selects and ranks candidate query tags based on retrieval configuration and aliases."""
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

            canonical_sim = compute_query_tag_similarity(query, tag, corpus.token_idf, qtokens)
            best_sim = canonical_sim
            best_source = "canonical"
            best_matched_text = tag
            best_matched_tokens = qtokens & tokenize_tag(tag)

            aliases = context.canonical_to_aliases.get(tag, ())
            for alias_surface in aliases:
                alias_sim = compute_query_tag_similarity(query, alias_surface, corpus.token_idf, qtokens)
                if alias_sim > best_sim:
                    best_sim = alias_sim
                    best_source = "alias"
                    best_matched_text = alias_surface
                    best_matched_tokens = qtokens & tokenize_tag(alias_surface)

            if best_sim >= 0.15:
                branch = get_tag_branch(tag, ontology)
                has_semantic = any(is_informative_lexical_token(t) for t in best_matched_tokens)
                has_numeric = any(is_numeric_token(t) for t in best_matched_tokens)

                cand = QueryTagCandidate(
                    tag=tag,
                    match_score=best_sim,
                    matched_tokens=tuple(best_matched_tokens),
                    token_idf_contributions={t: corpus.token_idf.get(t, 1.0) for t in best_matched_tokens},
                    branch=branch,
                    match_source=best_source,
                    matched_text=best_matched_text,
                    semantic_support=has_semantic,
                    numeric_match_used=has_numeric,
                )
                candidates.append(cand)
                candidate_scores.append((tag, best_sim, branch, cand))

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
                            match_source=cand.match_source,
                            matched_text=cand.matched_text,
                            semantic_support=cand.semantic_support,
                            numeric_match_used=cand.numeric_match_used,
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
                        match_source=cand.match_source,
                        matched_text=cand.matched_text,
                        semantic_support=cand.semantic_support,
                        numeric_match_used=cand.numeric_match_used,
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
                    match_source="canonical",
                    matched_text=PREFERENCE_TAG_ROOT,
                )
            ]
    else:
        generic_threshold = max(3, int(0.15 * corpus.document_count))
        specific_qtokens = {qt for qt in qtokens if corpus.lexical_document_frequency.get(qt, 0) <= generic_threshold}
        query_tags = extract_tags_from_query(
            query,
            ontology,
            kg,
            specific_qtokens,
            preference_only=preference_only,
            alias_to_canonical=context.alias_to_canonical,
        )
        if preference_only and not query_tags and (PREFERENCE_TAG_ROOT in ontology or PREFERENCE_TAG_ROOT in kg):
            query_tags = [PREFERENCE_TAG_ROOT]

        for q_tag in query_tags:
            b = get_tag_branch(q_tag, ontology)
            aliases = context.canonical_to_aliases.get(q_tag, ())
            matched_src = "canonical"
            matched_txt = q_tag
            for a_surf in aliases:
                if a_surf.lower() in query.lower() or (query_tokens(a_surf) and query_tokens(a_surf).issubset(qtokens)):
                    matched_src = "alias"
                    matched_txt = a_surf
                    break

            matched_toks = tuple(qtokens & tokenize_tag(q_tag if matched_src == "canonical" else matched_txt))
            has_semantic = any(is_informative_lexical_token(t) for t in matched_toks)
            has_numeric = any(is_numeric_token(t) for t in matched_toks)

            cand = QueryTagCandidate(
                tag=q_tag,
                match_score=1.0,
                matched_tokens=matched_toks,
                token_idf_contributions={},
                branch=b,
                match_source=matched_src,
                matched_text=matched_txt,
                semantic_support=has_semantic,
                numeric_match_used=has_numeric,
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
                    match_source=matched_src,
                    matched_text=matched_txt,
                    semantic_support=has_semantic,
                    numeric_match_used=has_numeric,
                )
            )

    return QueryTagSelection(candidates=tuple(candidates), selected=tuple(selected))
