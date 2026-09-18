"""Small deterministic graphs for retrieval characterization tests."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import networkx as nx


@dataclass(frozen=True)
class RetrievalGraphFixture:
    kg: nx.MultiDiGraph
    ontology: nx.DiGraph
    paths: Mapping[str, str]


def _ontology(edges: Sequence[tuple[str, str]], nodes: Iterable[str] = ()) -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from(edges)
    return graph


def _graph_fixture(
    *,
    ontology_edges: Sequence[tuple[str, str]],
    ontology_nodes: Iterable[str] = (),
    files: Sequence[Mapping[str, object]],
    similarity_edges: Sequence[tuple[str, str]] = (),
) -> RetrievalGraphFixture:
    ontology = _ontology(ontology_edges, ontology_nodes)
    kg = nx.MultiDiGraph()
    paths: dict[str, str] = {}

    for index, spec in enumerate(files):
        name = str(spec["name"])
        path = str(Path("fixture-notes") / name)
        paths[name] = path
        topic = str(spec.get("topic", f"topic:{index}:{name}"))
        tags = tuple(str(tag) for tag in spec.get("tags", ()))
        extra_tags = tuple(str(tag) for tag in spec.get("extra_tags", ()))

        kg.add_node(topic, kind="topic")
        kg.add_node(
            path,
            kind="file",
            content=str(spec.get("content", "")),
            date=spec.get("date", date(2024, 1, 1)),
            turn=int(spec.get("turn", index + 1)),
            extra_tags=list(extra_tags),
        )
        if not bool(spec.get("without_topic", False)):
            kg.add_edge(topic, path, kind="topic-file")

        for tag in tags:
            kg.add_node(tag, kind="tag")
            kg.add_edge(tag, topic, kind="tag-topic")

    for left, right in similarity_edges:
        kg.add_edge(left, right, kind="similarity")

    return RetrievalGraphFixture(kg=kg, ontology=ontology, paths=paths)


def ontology_directions_fixture() -> RetrievalGraphFixture:
    return _graph_fixture(
        ontology_edges=(
            ("event", "event/support_group"),
            ("event/support_group", "event/support_group/attended_lgbtq_support_group"),
            ("event/support_group", "event/support_group/attended_grief_support_group"),
            ("event/support_group", "event/support_group/attended_parent_support_group"),
            ("event", "event/concert"),
        ),
        files=(
            {
                "name": "direct.md",
                "tags": ("event/support_group/attended_lgbtq_support_group",),
                "content": "Caroline attended the LGBTQ meeting.",
                "date": date(2024, 1, 4),
                "turn": 4,
            },
            {
                "name": "sibling.md",
                "tags": ("event/support_group/attended_grief_support_group",),
                "content": "Morgan attended a grief meeting.",
                "date": date(2024, 1, 3),
                "turn": 3,
            },
            {
                "name": "ancestor.md",
                "tags": ("event/support_group",),
                "content": "A general support meeting was discussed.",
                "date": date(2024, 1, 2),
                "turn": 2,
            },
            {
                "name": "unrelated.md",
                "tags": ("event/concert",),
                "content": "A violin concert happened downtown.",
                "date": date(2024, 1, 1),
                "turn": 1,
            },
        ),
    )


def idf_fixture() -> RetrievalGraphFixture:
    return _graph_fixture(
        ontology_edges=(
            ("event", "event/support"),
            ("event", "event/community_support"),
            ("event", "event/rare_orchid_support"),
            ("topic", "topic/support_resources"),
            ("unused", "unused/ontology_only"),
        ),
        files=(
            {
                "name": "rare.md",
                "tags": ("event/rare_orchid_support",),
                "content": "The rare orchid clinic met on Tuesday.",
                "extra_tags": ("source/interview",),
            },
            {
                "name": "broad-a.md",
                "tags": ("event/support", "topic/support_resources"),
                "content": "General support resources were listed.",
            },
            {
                "name": "broad-b.md",
                "tags": ("event/support",),
                "content": "General support was requested.",
            },
            {
                "name": "broad-c.md",
                "tags": ("event/support",),
                "content": "General support was provided.",
            },
        ),
    )


def branch_fixture() -> RetrievalGraphFixture:
    return _graph_fixture(
        ontology_edges=(
            ("activity", "activity/running"),
            ("activity", "activity/morning_running"),
            ("activity", "activity/trail_running"),
            ("location", "location/park"),
        ),
        files=(
            {
                "name": "multi-branch-tags.md",
                "tags": (
                    "activity/running",
                    "activity/morning_running",
                    "activity/trail_running",
                ),
                "content": "Morning trail running practice.",
                "date": date(2024, 3, 1),
            },
            {
                "name": "single-strong-tag.md",
                "tags": ("activity/trail_running", "location/park"),
                "content": "Trail running in the park.",
                "date": date(2024, 3, 2),
            },
        ),
    )


def recency_fixture() -> RetrievalGraphFixture:
    return _graph_fixture(
        ontology_edges=(("activity", "activity/running"),),
        files=(
            {
                "name": "older.md",
                "tags": ("activity/running",),
                "content": "Running practice details.",
                "date": date(2020, 1, 1),
                "turn": 1,
            },
            {
                "name": "newer.md",
                "tags": ("activity/running",),
                "content": "Running practice details.",
                "date": date(2024, 12, 1),
                "turn": 20,
            },
        ),
    )


def lexical_fixture() -> RetrievalGraphFixture:
    return _graph_fixture(
        ontology_edges=(("topic", "topic/ordinary"),),
        files=(
            {
                "name": "lexical.md",
                "tags": ("topic/ordinary",),
                "content": "The cobalt telescope calibration finished successfully.",
            },
            {
                "name": "other.md",
                "tags": ("topic/ordinary",),
                "content": "The grocery list contains apples and bread.",
            },
        ),
    )


def preference_fixture() -> RetrievalGraphFixture:
    return _graph_fixture(
        ontology_edges=(
            ("activity", "activity/running"),
            ("activity", "activity/cycling"),
            ("preference", "preference/activity"),
            ("preference/activity", "preference/activity/running"),
            ("preference/activity", "preference/activity/cycling"),
        ),
        files=(
            {
                "name": "running-preference.md",
                "tags": ("activity/running", "preference/activity/running"),
                "extra_tags": ("preference/activity/running",),
                "content": "The user prefers running.",
            },
            {
                "name": "cycling-preference.md",
                "tags": ("activity/cycling", "preference/activity/cycling"),
                "extra_tags": ("preference/activity/cycling",),
                "content": "The user prefers cycling.",
            },
            {
                "name": "running-fact.md",
                "tags": ("activity/running",),
                "content": "The user ran once.",
            },
        ),
    )


def adaptive_fixture() -> RetrievalGraphFixture:
    return _graph_fixture(
        ontology_edges=(
            ("topic", "topic/astronomy"),
            ("topic", "topic/gardening"),
        ),
        files=(
            {
                "name": "astronomy-old.md",
                "topic": "topic-node:astronomy",
                "tags": ("topic/astronomy",),
                "content": "The telescope observed Saturn and its rings.",
                "date": date(2024, 1, 1),
                "turn": 2,
            },
            {
                "name": "bridge.md",
                "topic": "topic-node:bridge",
                "tags": ("topic/astronomy",),
                "content": "An observation log mentioned a distant object.",
                "date": date(2024, 1, 2),
                "turn": 1,
            },
            {
                "name": "gardening-new.md",
                "topic": "topic-node:gardening",
                "tags": ("topic/gardening",),
                "content": "The greenhouse telescope mount stood beside tomato plants.",
                "date": date(2024, 1, 3),
                "turn": 7,
            },
        ),
        similarity_edges=(("topic-node:astronomy", "topic-node:bridge"),),
    )
