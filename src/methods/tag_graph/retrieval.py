"""Retrieval over the 5W knowledge graph.

Two scoring paths feed the same hit pool:

1. Tag-based: query → tags (via ontology + kg pool) → walk
   tag→topic→file edges, weighted by ontology distance.
2. Content-based: every file's content is keyword-scored against the
   query directly. This is the safety net when the question
   paraphrases the ingest-side tags ("the play" vs `#what/Glass_Menagerie`),
   which is the common case in LongMemEval-style benchmarks.

Both signals add into the same per-file score so a file with weak tag
match but strong content overlap still surfaces.
"""

import math
import re
import collections
from datetime import date
from typing import List, Set, Dict

import networkx as nx

from .models import RetrievalHit

THRESHOLD = 0.0
TOPIC_WALK_DIST = 2

# Lexical-variant ablation switch (paper: TagGraph-Basic / -Stopwords / -TFIDF).
#   basic     — raw query tokens for tag matching, unweighted content overlap
#   stopwords — generic-token filtering (corpus DF > 15%) for tag matching only
#   tfidf     — stopwords + TF-IDF-weighted content overlap (default)
VARIANTS = ("basic", "stopwords", "tfidf")


def _query_tokens(query: str) -> Set[str]:
    """Tokenize and normalize text to alphanumeric words longer than 2 characters."""
    tokens = {re.sub(r"\W+", "", w) for w in query.lower().split()}
    return {t for t in tokens if len(t) > 2}


def _tag_leaf_tokens(tag: str) -> Set[str]:
    """`#what/Glass_Menagerie` → {'glass', 'menagerie', 'glass menagerie'}.

    Multi-word values must be matchable both as the whole phrase (when
    the question quotes them verbatim) and as their parts (when the
    question paraphrases). Single-word values just yield themselves.
    """
    leaf = tag.split("/")[-1].lstrip("#").lower()
    phrase = leaf.replace("_", " ").replace("-", " ").strip()
    parts = {p for p in re.split(r"\s+", phrase) if len(p) > 2}
    if " " in phrase:
        parts.add(phrase)
    return parts


def extract_tags_from_query(query: str, ontology: nx.DiGraph, kg: nx.MultiDiGraph = None, specific_tokens: Set[str] = None) -> List[str]:
    found: Set[str] = set()
    query_lower = query.lower()
    
    # Use filtered/specific tokens if provided, otherwise default to raw query tokens
    if specific_tokens is not None:
        tokens = specific_tokens
    else:
        tokens = _query_tokens(query)

    tags_pool = set(str(n) for n in ontology.nodes)
    if kg is not None:
        tags_pool.update(n for n, d in kg.nodes(data=True) if d.get("kind") == "tag")

    pool_by_lower = {t.lower(): t for t in tags_pool}
    for m in re.findall(r"#([\w/-]+)", query_lower):
        canonical = pool_by_lower.get(m)
        if canonical:
            found.add(canonical)

    for tag in tags_pool:
        # `#who/Me` is sticky on every note (canonical.normalize_category
        # injects it). Matching on it would pull the entire corpus and
        # drown real signal, so skip it on the query side.
        if tag.lower() == "#who/me":
            continue
        leaf_tokens = _tag_leaf_tokens(tag)
        # Whole-phrase match for multi-word tags
        if any(" " in lt and lt in query_lower for lt in leaf_tokens):
            found.add(tag)
            continue
        if leaf_tokens & tokens:
            found.add(tag)

    return list(found)


def _content_overlap(query_tokens: Set[str], content: str) -> float:
    if not query_tokens or not content:
        return 0.0
    lc = content.lower()
    hits = sum(1 for t in query_tokens if t in lc)
    return hits / len(query_tokens)


def _topic_of_file(kg: nx.MultiDiGraph, fpath: str) -> str:
    for u, _, d in kg.in_edges(fpath, data=True):
        if d.get("kind") == "topic-file":
            return u
    return ""


def get_related_tags_with_distances(ontology: nx.DiGraph, root_tag: str, max_dist: int = 2) -> Dict[str, int]:
    """Retrieve related tags within max_dist using BFS (horizontal & vertical)."""
    visited = {root_tag: 0}
    queue = [root_tag]
    
    while queue:
        curr = queue.pop(0)
        curr_dist = visited[curr]
        if curr_dist >= max_dist:
            continue
            
        # Vertical walking (parents & children)
        neighbors = list(ontology.successors(curr)) + list(ontology.predecessors(curr))
        for n in neighbors:
            if n not in visited:
                visited[n] = curr_dist + 1
                queue.append(n)
                
    return visited


def retrieve(query: str, kg: nx.MultiDiGraph, ontology: nx.DiGraph, k: int = 3,
             variant: str = "tfidf") -> List[RetrievalHit]:
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    files = [n for n, d in kg.nodes(data=True) if d.get("kind") == "file"]
    N = len(files)

    if N == 0:
        return []

    # Calculate DF and IDF across the case corpus
    df = collections.Counter()
    file_tokens = {}
    for fpath in files:
        content = kg.nodes[fpath].get("content", "")
        tokens = _query_tokens(content)
        file_tokens[fpath] = tokens
        for t in tokens:
            df[t] += 1
            
    idf = {}
    for token, count in df.items():
        # Smooth IDF
        idf[token] = math.log((N + 1) / (count + 1)) + 1.0

    qtokens = _query_tokens(query)

    # Generic word threshold: if a word appears in > 15% of all files, it is skipped for tag matching
    if variant == "basic":
        specific_qtokens = qtokens
    else:
        generic_threshold = max(3, int(0.15 * N))
        specific_qtokens = {qt for qt in qtokens if df.get(qt, 0) <= generic_threshold}

    # Extract query tags using only specific/non-generic tokens
    query_tags = extract_tags_from_query(query, ontology, kg, specific_qtokens)
    today = date.today()
    scores: dict = {}

    def _bucket(path: str, topic_id: str) -> dict:
        if path not in scores:
            scores[path] = {
                "score": 0.0,
                "matched_tags": [],
                "expansion": [],
                "reasons": [],
                "topic_id": topic_id,
                "suggestions": [],
            }
        return scores[path]

    # Path 1: tag-based scoring with ontology expansion
    for q_tag in query_tags:
        related_map = get_related_tags_with_distances(ontology, q_tag, max_dist=TOPIC_WALK_DIST)
        for tag, dist in related_map.items():
            if tag not in kg:
                continue
            for topic_id in kg.successors(tag):
                e = kg.get_edge_data(tag, topic_id)
                if not any(d.get("kind") == "tag-topic" for d in e.values()):
                    continue
                for fpath in kg.successors(topic_id):
                    fe = kg.get_edge_data(topic_id, fpath)
                    if not any(d.get("kind") == "topic-file" for d in fe.values()):
                        continue
                    s = _bucket(fpath, topic_id)
                    s["score"] += 1.0 / (dist + 1)
                    if dist == 0:
                        s["matched_tags"].append(tag)
                        s["reasons"].append(f"Direct match on {tag}")
                    else:
                        s["expansion"].append(tag)
                        s["reasons"].append(f"Related via {tag} (dist={dist} from {q_tag})")
                    for c in kg.nodes[topic_id].get("conflicts", []):
                        s["suggestions"].append(c)

                # Sibling-topic suggestions via similarity edges
                for similar_topic, s_edge in kg[topic_id].items():
                    for key in s_edge:
                        if s_edge[key].get("kind") == "similarity":
                            shared = s_edge[key].get("shared", [])
                            suggestion = f"Related topic found ({similar_topic}) sharing: {', '.join(shared)}."
                            for f in kg.successors(topic_id):
                                if f in scores:
                                    scores[f]["suggestions"].append(suggestion)

    # Path 2: content overlap fallback (TF-IDF-weighted for the tfidf variant,
    # plain token fraction for basic/stopwords)
    for fpath in files:
        tokens = file_tokens[fpath]
        matched_tokens = qtokens & tokens
        if not matched_tokens:
            continue

        if variant == "tfidf":
            matched_idf_sum = sum(idf.get(t, 1.0) for t in matched_tokens)
            total_idf_sum = sum(idf.get(t, 1.0) for t in qtokens)
            overlap = matched_idf_sum / total_idf_sum if total_idf_sum > 0 else 0.0
            reason = f"TF-IDF overlap {overlap:.2f}"
        else:
            overlap = len(matched_tokens) / len(qtokens) if qtokens else 0.0
            reason = f"Content overlap {overlap:.2f}"

        if overlap <= 0:
            continue

        topic_id = _topic_of_file(kg, fpath)
        s = _bucket(fpath, topic_id)
        s["score"] += overlap
        s["reasons"].append(reason)

    hits: List[RetrievalHit] = []
    for path, data in scores.items():
        final_score = data["score"]
        file_node = kg.nodes[path]
        file_date = file_node.get("date")
        file_turn = file_node.get("turn", 0)
        
        if file_date:
            days_old = (today - file_date).days
            # Use turn index to break ties on the same day.
            effective_age = max(0.0, float(days_old) - (file_turn * 0.001))
            recency_factor = 1.0 / (1.0 + 0.1 * math.log(1.0 + effective_age))
            final_score *= recency_factor
            data["reasons"].append(f"Temporal weight: {recency_factor:.2f} (Turn {file_turn}, {days_old} days old)")

        if final_score >= THRESHOLD:
            node_content = kg.nodes[path].get("content", "")
            hits.append(RetrievalHit(
                path=path,
                score=final_score,
                content=node_content,
                metadata={
                    "matched_tags": list(set(data["matched_tags"])),
                    "expansion": list(set(data["expansion"])),
                    "extra_tags": kg.nodes[path].get("extra_tags", []),
                    "comment": f"Topic: {data['topic_id']}. " + "; ".join(data["reasons"]),
                    "topic_id": data["topic_id"],
                    "suggestion": " ".join(list(set(data["suggestions"]))) if data["suggestions"] else None,
                }
            ))

    hits.sort(key=lambda x: x.score, reverse=True)
    return hits[:k]
