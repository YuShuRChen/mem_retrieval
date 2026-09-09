"""Adaptive random-walk retrieval over a TagGraph knowledge graph."""

import collections
import math
import re
from datetime import date
from typing import List, Set

import networkx as nx

from src.methods.tag_graph.models import RetrievalHit

from ..context import RetrievalContext


THRESHOLD = 0.0  # Keep all files with non-negative RWR probability.


def _get_basic_tokens(text: str) -> Set[str]:
    """Tokenize and normalize text to alphanumeric words longer than two chars."""
    tokens = {re.sub(r"\W+", "", word) for word in text.lower().split()}
    return {token for token in tokens if len(token) > 2}


def _get_tag_leaf_tokens(tag: str) -> Set[str]:
    """Extract normalized leaf tokens, including multi-word leaf phrases."""
    leaf = tag.split("/")[-1].lstrip("#").lower()
    phrase = leaf.replace("_", " ").replace("-", " ").strip()
    parts = {part for part in re.split(r"\s+", phrase) if len(part) > 2}
    if " " in phrase:
        parts.add(phrase)
    return parts


class AdaptiveRetrievalStrategy:
    """Personalized PageRank / random-walk-with-restart TagGraph strategy."""

    name = "adaptive"

    def retrieve(
        self,
        *,
        query: str,
        context: RetrievalContext,
        limit: int = 3,
    ) -> List[RetrievalHit]:
        return retrieve(
            query,
            context.knowledge_graph,
            context.ontology_graph,
            k=limit,
        )


def retrieve(
    query: str,
    kg: nx.MultiDiGraph,
    ontology: nx.DiGraph,
    k: int = 3,
) -> List[RetrievalHit]:
    """Rank TagGraph file nodes using the established adaptive RWR algorithm."""
    node_kinds = {node: data.get("kind", "tag") for node, data in kg.nodes(data=True)}
    node_kinds.update({node: "tag" for node in ontology.nodes})

    files = [node for node, kind in node_kinds.items() if kind == "file"]
    document_count = len(files)
    if document_count == 0:
        return []

    document_frequency = collections.Counter()
    file_tokens = {}
    for file_path in files:
        content = kg.nodes[file_path].get("content", "")
        tokens = _get_basic_tokens(content)
        file_tokens[file_path] = tokens
        document_frequency.update(tokens)

    idf = {
        token: math.log((document_count + 1) / (count + 1)) + 1.0
        for token, count in document_frequency.items()
    }

    query_tokens = _get_basic_tokens(query)
    generic_threshold = max(3, int(0.15 * document_count))
    specific_query_tokens = {
        token
        for token in query_tokens
        if document_frequency.get(token, 0) <= generic_threshold
    }

    found_tags = set()
    query_lower = query.lower()
    tag_pool = list(ontology.nodes) + [
        node for node, data in kg.nodes(data=True) if data.get("kind") == "tag"
    ]
    for tag in tag_pool:
        if tag.lower() == "#who/me":
            continue
        leaf_tokens = _get_tag_leaf_tokens(tag)
        if any(" " in token and token in query_lower for token in leaf_tokens):
            found_tags.add(tag)
        elif leaf_tokens & specific_query_tokens:
            found_tags.add(tag)

    transition_graph = nx.DiGraph()
    transition_graph.add_nodes_from(node_kinds)

    for source, target in ontology.edges():
        transition_graph.add_edge(source, target)
        transition_graph.add_edge(target, source)

    for source, target, data in kg.edges(data=True):
        if data.get("kind") in {"tag-topic", "topic-file", "similarity"}:
            transition_graph.add_edge(source, target)
            transition_graph.add_edge(target, source)

    def file_sort_key(file_path):
        node_data = kg.nodes[file_path]
        file_date = node_data.get("date")
        file_turn = node_data.get("turn", 0)
        if isinstance(file_date, str):
            try:
                file_date = date.fromisoformat(file_date[:10])
            except ValueError:
                file_date = date.min
        elif not isinstance(file_date, date):
            file_date = date.min
        return file_date, file_turn

    sorted_files = sorted(files, key=file_sort_key)
    for earlier, later in zip(sorted_files, sorted_files[1:]):
        transition_graph.add_edge(earlier, later)

    for source in transition_graph.nodes:
        successors = list(transition_graph.successors(source))
        for target in successors:
            transition_graph[source][target]["weight"] = 1.0 / len(successors)

    restart = {}
    for tag in found_tags:
        if tag in transition_graph:
            restart[tag] = restart.get(tag, 0.0) + 1.0

    total_query_idf = sum(idf.get(token, 1.0) for token in query_tokens)
    for file_path in files:
        matched_tokens = query_tokens & file_tokens[file_path]
        if matched_tokens:
            overlap = sum(idf.get(token, 1.0) for token in matched_tokens) / total_query_idf
            if overlap > 0.0:
                restart[file_path] = restart.get(file_path, 0.0) + overlap

    if not restart:
        restart = {
            node: 1.0 / len(transition_graph)
            for node in transition_graph.nodes
        }
    else:
        restart_total = sum(restart.values())
        restart = {node: score / restart_total for node, score in restart.items()}

    scores = restart.copy()
    alpha = 0.85
    for _ in range(20):
        next_scores = {
            node: (1.0 - alpha) * restart.get(node, 0.0)
            for node in transition_graph.nodes
        }
        dangling_sum = 0.0
        for source in transition_graph.nodes:
            source_score = scores.get(source, 0.0)
            if source_score == 0.0:
                continue
            successors = list(transition_graph.successors(source))
            if not successors:
                dangling_sum += source_score
                continue
            for target in successors:
                next_scores[target] += alpha * source_score * transition_graph[source][target]["weight"]
        if dangling_sum:
            for node, score in restart.items():
                next_scores[node] += alpha * dangling_sum * score
        scores = next_scores

    hits = []
    for node in transition_graph.nodes:
        if node_kinds.get(node) != "file":
            continue
        score = scores.get(node, 0.0)
        if score < THRESHOLD:
            continue
        topic_id = next(
            (
                source
                for source, _, data in kg.in_edges(node, data=True)
                if data.get("kind") == "topic-file"
            ),
            "",
        )
        hits.append(
            RetrievalHit(
                path=node,
                score=score,
                content=kg.nodes[node].get("content", ""),
                metadata={
                    "topic_id": topic_id,
                    "comment": f"Adaptive TF-IDF PageRank probability: {score:.6f}",
                },
            )
        )

    hits.sort(key=lambda hit: hit.score, reverse=True)
    return hits[:k]
