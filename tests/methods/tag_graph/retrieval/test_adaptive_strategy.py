import math
from datetime import date
from pathlib import Path

import networkx as nx
import pytest

from src.methods.tag_graph.graph import GraphEngine, TagGraph
from src.methods.tag_graph.retrieval import (
    AdaptiveRetrievalStrategy,
    build_retrieval_context,
)
from src.methods.tag_graph.retrieval.strategies.adaptive import retrieve, trace_retrieve
from tests.fixtures.retrieval_graphs import adaptive_fixture


def test_pagerank_order_scores_and_metadata_characterization():
    fixture = adaptive_fixture()
    hits = retrieve("astronomy Saturn telescope", fixture.kg, fixture.ontology, k=3)

    assert [Path(hit.path).name for hit in hits] == [
        "gardening-new.md",
        "astronomy-old.md",
        "bridge.md",
    ]
    assert [hit.score for hit in hits] == pytest.approx(
        [0.111174474900, 0.088286622501, 0.069773425885]
    )
    assert all(math.isfinite(hit.score) and hit.score >= 0 for hit in hits)
    assert hits[0].metadata == {
        "topic_id": "topic-node:gardening",
        "comment": "Adaptive TF-IDF PageRank probability: 0.111174",
    }


@pytest.mark.parametrize(
    ("query", "expected_names", "expected_scores"),
    [
        (
            "gardening",
            ["gardening-new.md", "bridge.md", "astronomy-old.md"],
            [0.101652180, 0.018865115, 0.012966993],
        ),
        (
            "Saturn",
            ["astronomy-old.md", "bridge.md", "gardening-new.md"],
            [0.190189150362, 0.113727861905, 0.097556013884],
        ),
        (
            "unmatched quasarword",
            ["gardening-new.md", "bridge.md", "astronomy-old.md"],
            [0.121474733942, 0.066958270287, 0.045585754742],
        ),
    ],
)
def test_adaptive_restart_seed_characterization(query, expected_names, expected_scores):
    fixture = adaptive_fixture()
    hits = retrieve(query, fixture.kg, fixture.ontology, k=3)

    assert [Path(hit.path).name for hit in hits] == expected_names
    assert [hit.score for hit in hits] == pytest.approx(expected_scores, rel=1e-7)


def test_adaptive_trace_matches_production_ranking_and_records_score_flow():
    fixture = adaptive_fixture()

    trace = trace_retrieve("Saturn", fixture.kg, fixture.ontology, k=3)

    assert [Path(hit.path).name for hit in trace.hits] == [
        "astronomy-old.md",
        "bridge.md",
        "gardening-new.md",
    ]
    assert trace.query_tokens == ("saturn",)
    assert trace.fallback_uniform_restart is False
    assert trace.found_tags == ()
    assert trace.tag_seeds == ()
    assert trace.file_seeds
    assert len(trace.iteration_masses) == 21
    assert trace.iteration_masses[0].iteration == 0
    assert trace.iteration_masses[-1].iteration == 20
    assert sum(trace.ranked_file_scores[i][1] for i in range(3)) == pytest.approx(
        sum(hit.score for hit in trace.hits),
    )


def test_graph_engine_exposes_adaptive_trace():
    fixture = adaptive_fixture()
    engine = GraphEngine()
    engine.kg = fixture.kg
    engine.ontology.graph = fixture.ontology
    engine.retrieval_context = build_retrieval_context(fixture.kg, fixture.ontology)

    trace = engine.trace_search("Saturn", k=3, strategy="adaptive")

    assert [hit.path for hit in trace.hits] == [
        hit.path for hit in retrieve("Saturn", fixture.kg, fixture.ontology, k=3)
    ]


def test_temporal_sequence_uses_date_then_turn_ordering():
    kg = nx.MultiDiGraph()
    ontology = nx.DiGraph()
    for index, (name, turn, content) in enumerate(
        (("a.md", 20, "alpha only"), ("b.md", 10, "unmatched beta"), ("c.md", 30, "unmatched gamma"))
    ):
        topic = f"topic:{index}"
        path = f"fixture-notes/{name}"
        kg.add_node(topic, kind="topic")
        kg.add_node(path, kind="file", content=content, date=date(2024, 1, 1), turn=turn, extra_tags=[])
        kg.add_edge(topic, path, kind="topic-file")

    scores = {Path(hit.path).name: hit.score for hit in retrieve("alpha", kg, ontology, k=3)}
    assert scores["c.md"] > scores["b.md"]


def test_graph_engine_selects_adaptive_strategy():
    fixture = adaptive_fixture()
    engine = GraphEngine()
    engine.kg = fixture.kg
    engine.ontology.graph = fixture.ontology
    engine.retrieval_context = build_retrieval_context(fixture.kg, fixture.ontology)

    wrapped = engine.search("Saturn", k=3, strategy="adaptive")
    direct = retrieve("Saturn", fixture.kg, fixture.ontology, k=3)

    assert [hit.path for hit in wrapped] == [hit.path for hit in direct]
    assert [hit.score for hit in wrapped] == pytest.approx([hit.score for hit in direct])


def test_tag_graph_can_default_to_adaptive_strategy(tmp_path):
    fixture = adaptive_fixture()
    graph = TagGraph(storage_dir=tmp_path, retrieval_strategy="adaptive")
    graph.engine.kg = fixture.kg
    graph.engine.ontology.graph = fixture.ontology
    graph.engine.retrieval_context = build_retrieval_context(
        fixture.kg,
        fixture.ontology,
    )

    wrapped = graph.engine.search("Saturn", k=3)
    direct = retrieve("Saturn", fixture.kg, fixture.ontology, k=3)

    assert graph.retrieval_strategy == "adaptive"
    assert [hit.path for hit in wrapped] == [hit.path for hit in direct]


def test_tag_graph_query_uses_configured_adaptive_strategy(tmp_path, monkeypatch):
    graph = TagGraph(storage_dir=tmp_path, retrieval_strategy="adaptive")
    context = build_retrieval_context(graph.engine.kg, graph.engine.ontology.graph)
    graph.engine.retrieval_context = context
    graph._dirty = False
    calls = []

    def fake_retrieve(**kwargs):
        calls.append(kwargs)
        return []

    monkeypatch.setattr(graph.engine._adaptive_strategy, "retrieve", fake_retrieve)

    graph.query("configured strategy")

    assert calls == [
        {
            "query": "configured strategy",
            "context": context,
            "limit": 5,
        }
    ]


def test_adaptive_strategy_is_publicly_exported():
    namespace = {}
    exec(
        "from src.methods.tag_graph.retrieval.strategies import *",
        namespace,
    )
    assert namespace["AdaptiveRetrievalStrategy"] is AdaptiveRetrievalStrategy


def test_no_file_nodes_returns_empty():
    assert retrieve("anything", nx.MultiDiGraph(), nx.DiGraph(), k=3) == []
