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
from datetime import date
from typing import List, Set, Dict

import networkx as nx

from .models import RetrievalHit

THRESHOLD = 0.3
TOPIC_WALK_DIST = 2


def _query_tokens(query: str) -> Set[str]:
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


def extract_tags_from_query(query: str, ontology: nx.DiGraph, kg: nx.MultiDiGraph = None) -> List[str]:
    found: Set[str] = set()
    query_lower = query.lower()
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


def get_related_tags_with_distances(graph: nx.DiGraph, tag: str, max_dist: int = 2) -> Dict[str, int]:
    if tag not in graph:
        return {tag: 0}
    undirected = graph.to_undirected()
    return nx.single_source_shortest_path_length(undirected, tag, cutoff=max_dist)


def retrieve(query: str, kg: nx.MultiDiGraph, ontology: nx.DiGraph, k: int = 3,
             mode: str = "combined") -> List[RetrievalHit]:
    """Retrieve top-k files for a query.

    ``mode`` selects which scoring paths contribute:
      - ``"combined"``     : tag traversal + content overlap (default)
      - ``"graph_only"``   : tag traversal only (Path 1)
      - ``"content_only"`` : content overlap only (Path 2)
    """
    if mode not in ("combined", "graph_only", "content_only"):
        raise ValueError(f"Unknown retrieve mode: {mode!r}")
    query_tags = extract_tags_from_query(query, ontology, kg)
    qtokens = _query_tokens(query)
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
    for q_tag in (query_tags if mode != "content_only" else []):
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

    # Path 2: content overlap fallback. Every file gets scored against
    # the query keywords, regardless of whether its tag aligned. This is
    # what carries paraphrased questions where the ingest-side tag ("Glass
    # Menagerie") never appears in the surface form of the question.
    for fpath, fdata in (kg.nodes(data=True) if mode != "graph_only" else []):
        if fdata.get("kind") != "file":
            continue
        overlap = _content_overlap(qtokens, fdata.get("content", ""))
        if overlap <= 0:
            continue
        topic_id = _topic_of_file(kg, fpath)
        s = _bucket(fpath, topic_id)
        s["score"] += overlap  # full weight; can dominate when tags miss
        s["reasons"].append(f"Content overlap {overlap:.2f}")

    hits: List[RetrievalHit] = []
    for path, data in scores.items():
        final_score = data["score"]
        file_date = kg.nodes[path].get("date")
        if file_date:
            days_old = (today - file_date).days
            recency_factor = 1.0 / (1.0 + 0.1 * math.log(1.0 + max(0, days_old)))
            final_score *= recency_factor
            data["reasons"].append(f"Temporal weight: {recency_factor:.2f} ({days_old} days old)")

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
