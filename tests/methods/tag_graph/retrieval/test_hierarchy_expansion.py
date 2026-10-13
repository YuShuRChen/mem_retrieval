from src.methods.tag_graph.retrieval.filtering import SessionFeatures
from src.methods.tag_graph.retrieval.hierarchy_expansion import (
    HierarchyExpansionConfig,
    expand_tag_hierarchy,
)
from src.methods.tag_graph.retrieval.tag_candidates import build_tag_nodes


def _nodes():
    sessions = (
        SessionFeatures(
            "cbt",
            frozenset(),
            frozenset(),
            1,
            faceted_tag_paths=frozenset({"what:health/therapy/cbt"}),
        ),
        SessionFeatures(
            "cbt-home",
            frozenset(),
            frozenset(),
            1,
            faceted_tag_paths=frozenset({"what:health/therapy/cbt/home"}),
        ),
        SessionFeatures(
            "emdr",
            frozenset(),
            frozenset(),
            1,
            faceted_tag_paths=frozenset({"what:health/therapy/emdr"}),
        ),
        SessionFeatures(
            "parent-exact",
            frozenset(),
            frozenset(),
            1,
            faceted_tag_paths=frozenset({"what:health/therapy"}),
        ),
        SessionFeatures(
            "medication",
            frozenset(),
            frozenset(),
            1,
            faceted_tag_paths=frozenset({"what:health/medication/ssri"}),
        ),
    )
    return build_tag_nodes(sessions)


def test_parent_exact_and_sibling_expansion_are_distinct() -> None:
    nodes = _nodes()
    seed = {"what:health/therapy/cbt"}

    parent = expand_tag_hierarchy(
        nodes,
        seed,
        config=HierarchyExpansionConfig("parent_exact"),
    )
    siblings = expand_tag_hierarchy(
        nodes,
        seed,
        config=HierarchyExpansionConfig("siblings"),
    )

    assert parent.candidate_ids == {"parent-exact"}
    assert siblings.candidate_ids == {"emdr"}


def test_parent_subtree_and_descendants_reach_expected_units() -> None:
    nodes = _nodes()
    seed = {"what:health/therapy/cbt"}

    subtree = expand_tag_hierarchy(
        nodes,
        seed,
        config=HierarchyExpansionConfig("parent_subtree"),
    )
    descendants = expand_tag_hierarchy(
        nodes,
        seed,
        config=HierarchyExpansionConfig("descendants"),
    )

    assert subtree.candidate_ids == {"cbt", "cbt-home", "emdr", "parent-exact"}
    assert descendants.candidate_ids == {"cbt-home"}


def test_relation_frequency_gate_skips_broad_nodes() -> None:
    result = expand_tag_hierarchy(
        _nodes(),
        {"what:health/therapy/cbt"},
        config=HierarchyExpansionConfig(
            "parent_subtree",
            max_relation_units=3,
        ),
    )

    assert result.candidate_ids == set()
    assert result.skipped_node_ids == {"what:health/therapy"}
