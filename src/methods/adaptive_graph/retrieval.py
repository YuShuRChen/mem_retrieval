import math
import re
import collections
from datetime import date
from typing import List, Dict, Set, Any
import networkx as nx

from src.methods.tag_graph.models import RetrievalHit

THRESHOLD = 0.0  # Keep all files with positive RWR probability


def _get_basic_tokens(text: str) -> Set[str]:
    """Tokenize and normalize text to alphanumeric words longer than 2 characters."""
    tokens = {re.sub(r"\W+", "", w) for w in text.lower().split()}
    return {t for t in tokens if len(t) > 2}


def _get_tag_leaf_tokens(tag: str) -> Set[str]:
    """Extract leaf tokens of a tag, handling multi-word tokens."""
    leaf = tag.split("/")[-1].lstrip("#").lower()
    phrase = leaf.replace("_", " ").replace("-", " ").strip()
    parts = {p for p in re.split(r"\s+", phrase) if len(p) > 2}
    if " " in phrase:
        parts.add(phrase)
    return parts


def retrieve(
    query: str,
    kg: nx.MultiDiGraph,
    ontology: nx.DiGraph,
    k: int = 3,
    *,
    iterations: int = 20,
    temporal_edges: bool = True,
    file_seed: bool = True,
) -> List[RetrievalHit]:
    """Rank note files by random walk with restart over the 5W knowledge graph.

    The three keyword switches exist to answer a reviewer's objection that this
    method differs from bounded ontology traversal along more than one axis, so
    a win cannot be attributed to diffusion. Each isolates one difference and
    defaults to the behaviour the paper reports:

    - iterations: power-iteration steps. 0 skips propagation entirely, leaving
      the normalized restart vector, which is the same graph and the same
      initial query scores without any diffusion.
    - temporal_edges: chronological edges chaining files in (date, turn) order.
    - file_seed: whether the restart vector also scores file nodes by IDF-
      weighted content overlap, on top of ontology-tag matches.
    """
    # 1. Classify all nodes in the workspace
    node_kinds = {}
    for n, d in kg.nodes(data=True):
        node_kinds[n] = d.get("kind", "tag")
    for n in ontology.nodes:
        node_kinds[n] = "tag"

    files = [n for n, kind in node_kinds.items() if kind == "file"]
    N = len(files)

    if N == 0:
        return []

    # 2. Compute Document Frequency (DF) and Inverse Document Frequency (IDF)
    df = collections.Counter()
    file_tokens = {}
    for fpath in files:
        content = kg.nodes[fpath].get("content", "")
        tokens = _get_basic_tokens(content)
        file_tokens[fpath] = tokens
        for t in tokens:
            df[t] += 1

    idf = {}
    for token, count in df.items():
        # Smooth IDF
        idf[token] = math.log((N + 1) / (count + 1)) + 1.0

    # 3. Classify specific vs generic query tokens
    qtokens = _get_basic_tokens(query)
    
    # Generic threshold: if a token appears in more than 15% of all files, it is generic
    generic_threshold = max(3, int(0.15 * N))
    specific_qtokens = {qt for qt in qtokens if df.get(qt, 0) <= generic_threshold}

    # 4. Extract query tags using only specific/non-generic tokens (prevents "new" matching "new_york")
    found_tags = set()
    query_lower = query.lower()
    tags_pool = list(ontology.nodes) + [n for n, d in kg.nodes(data=True) if d.get("kind") == "tag"]
    
    for tag in tags_pool:
        if tag.lower() == "#who/me":
            continue
        leaf_tokens = _get_tag_leaf_tokens(tag)
        
        # Whole-phrase match for multi-word tags
        if any(" " in lt and lt in query_lower for lt in leaf_tokens):
            found_tags.add(tag)
            continue
            
        # Token overlap matching using only specific query tokens
        if leaf_tokens & specific_qtokens:
            found_tags.add(tag)

    # 5. Build the transition DiGraph 'TG'
    TG = nx.DiGraph()
    for n in node_kinds:
        TG.add_node(n)

    # Add bidirectional ontology edges
    for u, v in ontology.edges():
        TG.add_edge(u, v)
        TG.add_edge(v, u)

    # Add bidirectional knowledge graph edges
    for u, v, d in kg.edges(data=True):
        kind = d.get("kind")
        if kind in ["tag-topic", "topic-file", "similarity"]:
            TG.add_edge(u, v)
            TG.add_edge(v, u)

    # Add temporal sequence edges between consecutive files
    def get_file_key(fpath):  # noqa: D401 - local helper
        if fpath in kg.nodes:
            node_data = kg.nodes[fpath]
            f_date = node_data.get("date")
            f_turn = node_data.get("turn", 0)
            if isinstance(f_date, str):
                try:
                    f_date = date.fromisoformat(f_date[:10])
                except Exception:
                    f_date = date.min
            elif not isinstance(f_date, date):
                f_date = date.min
            return (f_date, f_turn)
        return (date.min, 0)

    if temporal_edges:
        sorted_files = sorted(files, key=get_file_key)
        for i in range(len(sorted_files) - 1):
            TG.add_edge(sorted_files[i], sorted_files[i + 1])

    # 6. Compute transition probabilities (uniform edge distribution over neighbors)
    for u in list(TG.nodes):
        successors = list(TG.successors(u))
        if not successors:
            continue
        for v in successors:
            TG[u][v]["weight"] = 1.0 / len(successors)

    # 7. Construct Teleportation (Restart) Vector 's' using TF-IDF term weights
    s = {}
    for tag in found_tags:
        if tag in TG:
            s[tag] = s.get(tag, 0.0) + 1.0

    # Content overlap weighted by dynamic IDF
    if file_seed:
        for fpath in files:
            tokens = file_tokens[fpath]
            matched_tokens = qtokens & tokens
            if matched_tokens:
                matched_idf_sum = sum(idf.get(t, 1.0) for t in matched_tokens)
                total_idf_sum = sum(idf.get(t, 1.0) for t in qtokens)
                overlap = matched_idf_sum / total_idf_sum if total_idf_sum > 0 else 0.0
                if overlap > 0.0:
                    s[fpath] = s.get(fpath, 0.0) + overlap

    if not s:
        # Fallback: uniform restart across all nodes
        s = {node: 1.0 / len(TG) for node in TG.nodes}
    else:
        # Normalize s
        total_s = sum(s.values())
        s = {node: val / total_s for node, val in s.items()}

    # 8. Run Random Walk with Restart (Power Iteration)
    scores = s.copy()
    alpha = 0.85
    for _ in range(iterations):
        next_scores = {node: (1.0 - alpha) * s.get(node, 0.0) for node in TG.nodes}
        dangling_sum = 0.0
        for u in TG.nodes:
            u_score = scores.get(u, 0.0)
            if u_score == 0.0:
                continue
            successors = list(TG.successors(u))
            if not successors:
                dangling_sum += u_score
            else:
                for v in successors:
                    prob = TG[u][v].get("weight", 1.0 / len(successors))
                    next_scores[v] += alpha * u_score * prob
        
        if dangling_sum > 0.0:
            for node, val in s.items():
                next_scores[node] += alpha * dangling_sum * val
        
        scores = next_scores

    # 9. Gather and rank file node hits
    hits: List[RetrievalHit] = []
    for node in TG.nodes:
        if node_kinds.get(node) == "file":
            score = scores.get(node, 0.0)
            if score >= THRESHOLD:
                content = kg.nodes[node].get("content", "")
                
                # Find parent topic ID
                topic_id = ""
                for u, _, d in kg.in_edges(node, data=True):
                    if d.get("kind") == "topic-file":
                        topic_id = u
                        break
                
                hits.append(RetrievalHit(
                    path=node,
                    score=score,
                    content=content,
                    metadata={
                        "topic_id": topic_id,
                        "comment": f"Adaptive TF-IDF PageRank probability: {score:.6f}",
                    }
                ))

    hits.sort(key=lambda x: x.score, reverse=True)
    return hits[:k]
