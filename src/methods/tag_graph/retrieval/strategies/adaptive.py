"""Adaptive random-walk retrieval over a TagGraph knowledge graph."""

import collections
import math
import re
from dataclasses import dataclass
from datetime import date
from typing import List, Set, Tuple

import networkx as nx

from src.methods.tag_graph.models import RetrievalHit

from ..context import RetrievalContext


THRESHOLD = 0.0  # Keep all files with non-negative RWR probability.


@dataclass(frozen=True)
class AdaptiveSeedTrace:
    """One restart-distribution contribution used by adaptive retrieval."""

    node: str
    node_kind: str
    raw_score: float
    normalized_score: float
    matched_tokens: Tuple[str, ...] = ()


@dataclass(frozen=True)
class AdaptiveIterationTrace:
    """Probability mass by node kind after one random-walk iteration."""

    iteration: int
    tag_mass: float
    topic_mass: float
    file_mass: float
    other_mass: float


@dataclass(frozen=True)
class AdaptiveRetrievalTrace:
    """Inspectable state from one production adaptive retrieval call.

    The trace intentionally retains only compact aggregate iteration data plus
    the final file ranking.  This keeps it practical for notebook inspection
    without retaining every node score for every iteration.
    """

    query: str
    query_tokens: Tuple[str, ...]
    specific_query_tokens: Tuple[str, ...]
    found_tags: Tuple[str, ...]
    tag_seeds: Tuple[AdaptiveSeedTrace, ...]
    file_seeds: Tuple[AdaptiveSeedTrace, ...]
    fallback_uniform_restart: bool
    graph_node_counts: Tuple[Tuple[str, int], ...]
    graph_edge_counts: Tuple[Tuple[str, int], ...]
    iteration_masses: Tuple[AdaptiveIterationTrace, ...]
    ranked_file_scores: Tuple[Tuple[str, float], ...]
    hits: Tuple[RetrievalHit, ...]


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

    def trace(
        self,
        *,
        query: str,
        context: RetrievalContext,
        limit: int = 3,
    ) -> AdaptiveRetrievalTrace:
        """Run the production scorer and return its compact diagnostic trace."""
        return trace_retrieve(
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
    hits, _ = _retrieve(query, kg, ontology, k=k, capture_trace=False)
    return hits


def trace_retrieve(
    query: str,
    kg: nx.MultiDiGraph,
    ontology: nx.DiGraph,
    k: int = 3,
) -> AdaptiveRetrievalTrace:
    """Run adaptive retrieval and expose the scoring state for diagnostics."""
    _, trace = _retrieve(query, kg, ontology, k=k, capture_trace=True)
    assert trace is not None
    return trace


def _mass_by_kind(scores, node_kinds) -> AdaptiveIterationTrace:
    masses = collections.Counter()
    for node, score in scores.items():
        kind = node_kinds.get(node, "other")
        masses[kind if kind in {"tag", "topic", "file"} else "other"] += score
    return AdaptiveIterationTrace(
        iteration=0,
        tag_mass=masses["tag"],
        topic_mass=masses["topic"],
        file_mass=masses["file"],
        other_mass=masses["other"],
    )


def _retrieve(
    query: str,
    kg: nx.MultiDiGraph,
    ontology: nx.DiGraph,
    *,
    k: int,
    capture_trace: bool,
) -> tuple[List[RetrievalHit], AdaptiveRetrievalTrace | None]:
    node_kinds = {node: data.get("kind", "tag") for node, data in kg.nodes(data=True)}
    node_kinds.update({node: "tag" for node in ontology.nodes})

    files = [node for node, kind in node_kinds.items() if kind == "file"]
    document_count = len(files)
    if document_count == 0:
        if not capture_trace:
            return [], None
        return [], AdaptiveRetrievalTrace(
            query=query,
            query_tokens=(),
            specific_query_tokens=(),
            found_tags=(),
            tag_seeds=(),
            file_seeds=(),
            fallback_uniform_restart=False,
            graph_node_counts=(),
            graph_edge_counts=(),
            iteration_masses=(),
            ranked_file_scores=(),
            hits=(),
        )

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
    graph_edge_keys = collections.defaultdict(set) if capture_trace else None

    def add_transition_edge(source, target, *, kind: str) -> None:
        transition_graph.add_edge(source, target)
        if graph_edge_keys is not None:
            graph_edge_keys[kind].add((source, target))

    for source, target in ontology.edges():
        add_transition_edge(source, target, kind="ontology")
        add_transition_edge(target, source, kind="ontology")

    for source, target, data in kg.edges(data=True):
        if data.get("kind") in {"tag-topic", "topic-file", "similarity"}:
            edge_kind = str(data["kind"])
            add_transition_edge(source, target, kind=edge_kind)
            add_transition_edge(target, source, kind=edge_kind)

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
        add_transition_edge(earlier, later, kind="temporal")

    for source in transition_graph.nodes:
        successors = list(transition_graph.successors(source))
        for target in successors:
            transition_graph[source][target]["weight"] = 1.0 / len(successors)

    restart = {}
    for tag in found_tags:
        if tag in transition_graph:
            restart[tag] = restart.get(tag, 0.0) + 1.0

    total_query_idf = sum(idf.get(token, 1.0) for token in query_tokens)
    file_seed_tokens = {} if capture_trace else None
    for file_path in files:
        matched_tokens = query_tokens & file_tokens[file_path]
        if matched_tokens:
            overlap = sum(idf.get(token, 1.0) for token in matched_tokens) / total_query_idf
            if overlap > 0.0:
                restart[file_path] = restart.get(file_path, 0.0) + overlap
                if file_seed_tokens is not None:
                    file_seed_tokens[file_path] = tuple(sorted(matched_tokens))

    fallback_uniform_restart = not restart
    if not restart:
        restart = {
            node: 1.0 / len(transition_graph)
            for node in transition_graph.nodes
        }
    else:
        restart_total = sum(restart.values())
        restart = {node: score / restart_total for node, score in restart.items()}

    scores = restart.copy()
    iteration_masses = []
    if capture_trace:
        initial_mass = _mass_by_kind(scores, node_kinds)
        iteration_masses.append(
            AdaptiveIterationTrace(
                iteration=0,
                tag_mass=initial_mass.tag_mass,
                topic_mass=initial_mass.topic_mass,
                file_mass=initial_mass.file_mass,
                other_mass=initial_mass.other_mass,
            )
        )
    alpha = 0.85
    for iteration in range(1, 21):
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
        if capture_trace:
            mass = _mass_by_kind(scores, node_kinds)
            iteration_masses.append(
                AdaptiveIterationTrace(
                    iteration=iteration,
                    tag_mass=mass.tag_mass,
                    topic_mass=mass.topic_mass,
                    file_mass=mass.file_mass,
                    other_mass=mass.other_mass,
                )
            )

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
    result_hits = hits[:k]
    if not capture_trace:
        return result_hits, None

    node_counts = collections.Counter(node_kinds.values())
    assert graph_edge_keys is not None
    assert file_seed_tokens is not None
    tag_seeds = tuple(
        AdaptiveSeedTrace(
            node=str(tag),
            node_kind="tag",
            raw_score=1.0,
            normalized_score=restart.get(tag, 0.0),
        )
        for tag in sorted(found_tags)
        if tag in restart
    )
    file_seeds = tuple(
        AdaptiveSeedTrace(
            node=str(file_path),
            node_kind="file",
            raw_score=(
                sum(idf.get(token, 1.0) for token in file_seed_tokens[file_path])
                / total_query_idf
            ),
            normalized_score=restart.get(file_path, 0.0),
            matched_tokens=file_seed_tokens[file_path],
        )
        for file_path in sorted(file_seed_tokens, key=str)
    )
    trace = AdaptiveRetrievalTrace(
        query=query,
        query_tokens=tuple(sorted(query_tokens)),
        specific_query_tokens=tuple(sorted(specific_query_tokens)),
        found_tags=tuple(sorted(found_tags)),
        tag_seeds=tag_seeds,
        file_seeds=file_seeds,
        fallback_uniform_restart=fallback_uniform_restart,
        graph_node_counts=tuple(sorted((str(kind), count) for kind, count in node_counts.items())),
        graph_edge_counts=tuple(
            sorted((kind, len(edges)) for kind, edges in graph_edge_keys.items())
        ),
        iteration_masses=tuple(iteration_masses),
        ranked_file_scores=tuple((str(hit.path), hit.score) for hit in hits),
        hits=tuple(result_hits),
    )
    return result_hits, trace
