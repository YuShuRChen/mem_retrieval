import math
from datetime import date
from pathlib import Path
from unittest.mock import patch

import networkx as nx
import pytest

from src.methods.adaptive_graph.graph import AdaptiveGraph
from src.methods.adaptive_graph.retrieval import retrieve
from src.methods.tag_graph.models import RetrievalHit
from tests.fixtures.retrieval_graphs import adaptive_fixture


def test_pagerank_order_scores_and_metadata_characterization():
    fixture = adaptive_fixture()
    hits = retrieve(
        "astronomy Saturn telescope", fixture.kg, fixture.ontology, k=3
    )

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


def test_pagerank_k_truncates_results():
    fixture = adaptive_fixture()
    hits = retrieve("astronomy Saturn telescope", fixture.kg, fixture.ontology, k=1)

    assert len(hits) == 1
    assert Path(hits[0].path).name == "gardening-new.md"


def test_query_tag_restart_seed_affects_ranking():
    fixture = adaptive_fixture()
    hits = retrieve("gardening", fixture.kg, fixture.ontology, k=3)

    assert [Path(hit.path).name for hit in hits] == [
        "gardening-new.md",
        "bridge.md",
        "astronomy-old.md",
    ]
    assert [hit.score for hit in hits] == pytest.approx(
        [0.101652180, 0.018865115, 0.012966993], rel=1e-7
    )


def test_lexical_restart_seed_affects_ranking():
    fixture = adaptive_fixture()
    hits = retrieve("Saturn", fixture.kg, fixture.ontology, k=3)

    assert [Path(hit.path).name for hit in hits] == [
        "astronomy-old.md",
        "bridge.md",
        "gardening-new.md",
    ]
    assert [hit.score for hit in hits] == pytest.approx(
        [0.190189150362, 0.113727861905, 0.097556013884]
    )


def test_uniform_restart_when_no_tag_or_lexical_seed_characterization():
    fixture = adaptive_fixture()
    hits = retrieve("unmatched quasarword", fixture.kg, fixture.ontology, k=3)

    assert [Path(hit.path).name for hit in hits] == [
        "gardening-new.md",
        "bridge.md",
        "astronomy-old.md",
    ]
    assert [hit.score for hit in hits] == pytest.approx(
        [0.121474733942, 0.066958270287, 0.045585754742]
    )


def test_temporal_sequence_uses_date_then_turn_ordering():
    kg = nx.MultiDiGraph()
    ontology = nx.DiGraph()
    specs = (
        ("a.md", 20, "alpha only"),
        ("b.md", 10, "unmatched beta"),
        ("c.md", 30, "unmatched gamma"),
    )
    for index, (name, turn, content) in enumerate(specs):
        topic = f"topic:{index}"
        path = f"fixture-notes/{name}"
        kg.add_node(topic, kind="topic")
        kg.add_node(
            path,
            kind="file",
            content=content,
            date=date(2024, 1, 1),
            turn=turn,
            extra_tags=[],
        )
        kg.add_edge(topic, path, kind="topic-file")

    hits = retrieve("alpha", kg, ontology, k=3)
    scores = {Path(hit.path).name: hit.score for hit in hits}

    # Sorted sequence is b(turn 10) -> a(turn 20) -> c(turn 30), so the
    # forward-only temporal edge carries probability from seeded a to c.
    assert scores["c.md"] > scores["b.md"]


def test_adaptive_graph_installs_search_override(tmp_path):
    graph = AdaptiveGraph(storage_dir=tmp_path)

    assert graph.engine.search.__self__ is graph
    assert graph.engine.search.__func__ is graph._search_override.__func__


def test_search_override_delegates_and_forwards_k(tmp_path):
    graph = AdaptiveGraph(storage_dir=tmp_path)
    expected = [RetrievalHit(path="note.md", score=0.4)]

    with patch("src.methods.adaptive_graph.graph.retrieve", return_value=expected) as mocked:
        actual = graph._search_override("query", 7)

    assert actual == expected
    mocked.assert_called_once_with(
        "query", graph.engine.kg, graph.engine.ontology.graph, 7
    )


def test_wrapper_search_matches_direct_pagerank(tmp_path):
    fixture = adaptive_fixture()
    graph = AdaptiveGraph(storage_dir=tmp_path)
    graph.engine.kg = fixture.kg
    graph.engine.ontology.graph = fixture.ontology

    wrapped = graph.engine.search("Saturn", k=3)
    direct = retrieve("Saturn", fixture.kg, fixture.ontology, k=3)

    assert [hit.path for hit in wrapped] == [hit.path for hit in direct]
    assert [hit.score for hit in wrapped] == pytest.approx(
        [hit.score for hit in direct]
    )


def test_no_file_nodes_returns_empty():
    assert retrieve("anything", nx.MultiDiGraph(), nx.DiGraph(), k=3) == []
