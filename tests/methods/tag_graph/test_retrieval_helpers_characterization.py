import math

import networkx as nx
import pytest

from src.methods.tag_graph.retrieval import (
    compute_query_tag_similarity,
    compute_token_and_tag_idfs,
    get_directional_relationship,
    get_related_tags_with_distances,
    get_tag_branch,
    resolve_node_path,
    tokenize_tag,
)
from tests.fixtures.retrieval_graphs import idf_fixture, ontology_directions_fixture


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("#event/support_group", {"event", "support", "group"}),
        ("event/support-group", {"event", "support", "group"}),
        ("event/support group", {"event", "support", "group"}),
        ("system/cache", {"cache"}),
        # The slash tokenizer splits "n/a" before filtering, leaving n and a.
        ("event/n/a/na/useful", {"event", "n", "a", "useful"}),
    ],
)
def test_tokenize_tag_characterization(raw, expected):
    assert tokenize_tag(raw) == expected


def test_compute_token_and_tag_idfs_characterization():
    fixture = idf_fixture()
    files = list(fixture.paths.values())

    token_idf, tag_idf, file_tags = compute_token_and_tag_idfs(
        files, fixture.kg, fixture.ontology
    )

    assert token_idf["support"] == pytest.approx(1.0)
    assert token_idf["orchid"] == pytest.approx(math.log(5 / 2) + 1.0)
    assert token_idf["source"] == pytest.approx(math.log(5 / 2) + 1.0)
    assert tag_idf["event/support"] == pytest.approx(math.log(5 / 4) + 1.0)
    assert tag_idf["event/rare_orchid_support"] == pytest.approx(math.log(5 / 2) + 1.0)
    assert tag_idf["unused/ontology_only"] == pytest.approx(math.log(5) + 1.0)
    assert file_tags[fixture.paths["rare.md"]] == {
        "event/rare_orchid_support",
        "source/interview",
    }


def test_repeated_tag_tokens_count_once_per_note_for_document_frequency():
    fixture = idf_fixture()
    files = list(fixture.paths.values())
    token_idf, _, _ = compute_token_and_tag_idfs(files, fixture.kg, fixture.ontology)

    # broad-a has two tags containing "support", but it remains one document.
    assert token_idf["support"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("query", "tag", "query_token_set", "expected"),
    [
        ("nothing relevant", "event/rare_orchid_support", {"nothing", "relevant"}, 0.0),
        ("support", "event/rare_orchid_support", {"support"}, 0.0),
    ],
)
def test_query_tag_similarity_zero_cases(query, tag, query_token_set, expected):
    fixture = idf_fixture()
    files = list(fixture.paths.values())
    token_idf, _, _ = compute_token_and_tag_idfs(files, fixture.kg, fixture.ontology)
    assert compute_query_tag_similarity(query, tag, token_idf, query_token_set) == expected


def test_query_tag_similarity_distinctive_and_multiple_token_characterization():
    fixture = idf_fixture()
    files = list(fixture.paths.values())
    token_idf, _, _ = compute_token_and_tag_idfs(files, fixture.kg, fixture.ontology)
    tag = "event/rare_orchid_support"

    one = compute_query_tag_similarity("orchid", tag, token_idf, {"orchid"})
    several = compute_query_tag_similarity(
        "rare orchid support", tag, token_idf, {"rare", "orchid", "support"}
    )

    total = sum(token_idf[token] for token in {"event", "rare", "orchid", "support"})
    assert one == pytest.approx(token_idf["orchid"] / total)
    assert several == pytest.approx(
        sum(token_idf[token] for token in {"rare", "orchid", "support"})
        / total
        * 1.25
        * 1.2
    )


def test_query_tag_similarity_leaf_and_all_noncategory_bonuses_and_clip():
    idfs = {"activity": 1.0, "trail": 2.0, "running": 2.0}
    exact = compute_query_tag_similarity(
        "trail running", "activity/trail_running", idfs, {"trail", "running"}
    )
    without_phrase = compute_query_tag_similarity(
        "running on a trail", "activity/trail_running", idfs, {"trail", "running"}
    )
    clipped = compute_query_tag_similarity(
        "trail running activity",
        "activity/trail_running",
        idfs,
        {"activity", "trail", "running"},
    )

    # "activity" is not treated as a category token by the all-token bonus.
    assert exact == pytest.approx((4 / 5) * 1.25)
    assert without_phrase == pytest.approx(4 / 5)
    assert clipped == pytest.approx(1.5)


def test_get_tag_branch_characterization():
    fixture = ontology_directions_fixture()

    assert get_tag_branch(
        "event/support_group/attended_lgbtq_support_group", fixture.ontology
    ) == "event"
    assert get_tag_branch("event", fixture.ontology) == "event"
    assert get_tag_branch("attended_lgbtq_support_group", fixture.ontology) == (
        "attended_lgbtq_support_group"
    )
    assert get_tag_branch("invented/path", fixture.ontology) == "invented"


def test_resolve_node_path_characterization():
    fixture = ontology_directions_fixture()
    full = "event/support_group/attended_lgbtq_support_group"

    assert resolve_node_path(full, fixture.ontology) == full
    assert resolve_node_path(f"#{full}", fixture.ontology) == full
    assert resolve_node_path(
        "support_group/attended_lgbtq_support_group", fixture.ontology
    ) == full
    assert resolve_node_path("attended_lgbtq_support_group", fixture.ontology) == full
    assert resolve_node_path("missing/leaf", fixture.ontology) == "missing/leaf"


def test_directional_relationships_from_ontology_characterization():
    fixture = ontology_directions_fixture()
    query = "event/support_group/attended_lgbtq_support_group"

    assert get_directional_relationship(query, query, fixture.ontology) == "direct"
    assert get_directional_relationship(query, "event/support_group", fixture.ontology) == "ancestor"
    assert get_directional_relationship("event/support_group", query, fixture.ontology) == "descendant"
    assert get_directional_relationship(
        query,
        "event/support_group/attended_grief_support_group",
        fixture.ontology,
    ) == "sibling"
    assert get_directional_relationship(query, "event/concert", fixture.ontology) == "unrelated"


def test_directional_relationship_path_string_fallback_characterization():
    empty = nx.DiGraph()

    assert get_directional_relationship("a/b", "a/b", empty) == "direct"
    assert get_directional_relationship("a/b", "a/b/c", empty) == "descendant"
    assert get_directional_relationship("a/b/c", "a/b", empty) == "ancestor"
    assert get_directional_relationship("a/b", "a/c", empty) == "sibling"
    assert get_directional_relationship("a/b", "x/y", empty) == "unrelated"


def test_related_tags_two_edge_distance_map_characterization():
    fixture = ontology_directions_fixture()
    root = "event/support_group/attended_lgbtq_support_group"

    assert get_related_tags_with_distances(fixture.ontology, root, max_dist=2) == {
        root: 0,
        "event/support_group": 1,
        "event": 2,
        "event/support_group/attended_grief_support_group": 2,
        "event/support_group/attended_parent_support_group": 2,
    }
