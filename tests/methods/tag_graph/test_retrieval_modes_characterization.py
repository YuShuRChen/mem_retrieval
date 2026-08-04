from datetime import date
from pathlib import Path

import networkx as nx
import pytest

import src.methods.tag_graph.retrieval as retrieval_module
from src.methods.tag_graph.retrieval import retrieve
from tests.fixtures.retrieval_graphs import (
    branch_fixture,
    lexical_fixture,
    ontology_directions_fixture,
    preference_fixture,
    recency_fixture,
)


class FixedDate(date):
    @classmethod
    def today(cls):
        return cls(2025, 1, 1)


@pytest.fixture(autouse=True)
def fixed_retrieval_date(monkeypatch):
    monkeypatch.setattr(retrieval_module, "date", FixedDate)


EXPECTED_MODES = {
    "baseline": {
        "paths": ["direct.md", "sibling.md", "ancestor.md", "unrelated.md"],
        "scores": [1.5350332530, 1.3447720048, 1.1960864152, 0.1257437814],
        "top": (1.0, 0.0, 0.5, 0.4, 1.9, 0.5402642946, 0.6290438525),
        "top_expansion": ["event/support_group/attended_lgbtq_support_group"],
    },
    "no_recency": {
        "paths": ["direct.md", "sibling.md", "ancestor.md", "unrelated.md"],
        "scores": [2.4402642946, 2.1381725787, 1.9020917159, 0.2],
        "top": (1.0, 0.0, 0.5, 0.4, 1.9, 0.5402642946, 1.0),
        "top_expansion": ["event/support_group/attended_lgbtq_support_group"],
    },
    "no_siblings": {
        "paths": ["direct.md", "ancestor.md", "sibling.md"],
        "scores": [1.2834157120, 1.1960864152, 1.0931979236],
        "top": (1.0, 0.0, 0.5, 0.0, 1.5, 0.5402642946, 0.6290438525),
        "top_expansion": ["event/support_group/attended_lgbtq_support_group"],
    },
    "token_idf_match": {
        "paths": ["direct.md", "ancestor.md", "sibling.md"],
        "scores": [1.1461379013, 0.3511653678, 0.3110248601],
        "top": (1.2817675029, 0.0, 0.0, 0.0, 1.2817675029, 0.5402642946, 0.6290438525),
        "top_expansion": [],
    },
    "complete_tag_idf": {
        "paths": ["direct.md", "ancestor.md", "sibling.md"],
        "scores": [1.8849320937, 0.4988732427, 0.4587581774],
        "top": (2.4562391863, 0.0, 0.0, 0.0, 2.4562391863, 0.5402642946, 0.6290438525),
        "top_expansion": [],
    },
    "max_per_branch": {
        "paths": ["direct.md", "ancestor.md", "sibling.md", "unrelated.md"],
        "scores": [1.8849320937, 0.4988732427, 0.4587581774, 0.0],
        "top": (2.4562391863, 0.0, 0.0, 0.0, 2.4562391863, 0.5402642946, 0.6290438525),
        "top_expansion": [],
    },
    "full_specificity": {
        "paths": ["direct.md", "ancestor.md", "sibling.md", "unrelated.md"],
        "scores": [1.5402642946, 0.5020917159, 0.2381725787, 0.0],
        "top": (2.4562391863, 0.0, 0.0, 0.0, 1.0, 0.5402642946, 1.0),
        "top_expansion": [],
    },
}


def _assert_mode(mode: str):
    fixture = ontology_directions_fixture()
    hits = retrieve(
        "attended lgbtq support group",
        fixture.kg,
        fixture.ontology,
        k=10,
        mode=mode,
        debug_diagnostics=True,
    )
    expected = EXPECTED_MODES[mode]

    assert [Path(hit.path).name for hit in hits] == expected["paths"]
    assert [round(hit.score, 10) for hit in hits] == expected["scores"]

    top = hits[0]
    diagnostics = top.metadata["diagnostics"]
    assert sorted(top.metadata["matched_tags"]) == [
        "event/support_group/attended_lgbtq_support_group"
    ]
    assert sorted(top.metadata["expansion"]) == expected["top_expansion"]
    assert sorted(diagnostics["branches_used"]) == ["event"]
    assert diagnostics["redundant_contributions_removed"] is False
    actual = (
        diagnostics["direct_tag_contribution"],
        diagnostics["ancestor_contribution"],
        diagnostics["descendant_contribution"],
        diagnostics["sibling_contribution"],
        diagnostics["normalized_tag_score"],
        diagnostics["lexical_content_score"],
        diagnostics["recency_multiplier"],
    )
    assert actual == pytest.approx(expected["top"])


def test_baseline_characterization():
    _assert_mode("baseline")


def test_no_recency_characterization():
    _assert_mode("no_recency")


def test_no_siblings_characterization():
    _assert_mode("no_siblings")


def test_token_idf_match_characterization():
    _assert_mode("token_idf_match")


def test_complete_tag_idf_characterization():
    _assert_mode("complete_tag_idf")


def test_max_per_branch_characterization():
    _assert_mode("max_per_branch")


def test_full_specificity_characterization():
    _assert_mode("full_specificity")


@pytest.mark.parametrize(
    ("mode", "effective"),
    [
        (
            "baseline",
            dict(
                enable_token_idf=False,
                enable_tag_idf=False,
                max_per_branch=False,
                enable_normalization=False,
                enable_recency=True,
                enable_siblings=True,
            ),
        ),
        (
            "no_recency",
            dict(
                enable_token_idf=False,
                enable_tag_idf=False,
                max_per_branch=False,
                enable_normalization=False,
                enable_recency=False,
                enable_siblings=True,
            ),
        ),
        (
            "no_siblings",
            dict(
                enable_token_idf=False,
                enable_tag_idf=False,
                max_per_branch=False,
                enable_normalization=False,
                enable_recency=True,
                enable_siblings=False,
            ),
        ),
        (
            "token_idf_match",
            dict(
                enable_token_idf=True,
                enable_tag_idf=False,
                max_per_branch=False,
                enable_normalization=False,
                enable_recency=True,
                enable_siblings=True,
            ),
        ),
        (
            "complete_tag_idf",
            dict(
                enable_token_idf=True,
                enable_tag_idf=True,
                max_per_branch=False,
                enable_normalization=False,
                enable_recency=True,
                enable_siblings=True,
            ),
        ),
        (
            "max_per_branch",
            dict(
                enable_token_idf=True,
                enable_tag_idf=True,
                max_per_branch=True,
                enable_normalization=False,
                enable_recency=True,
                enable_siblings=True,
            ),
        ),
        (
            "full_specificity",
            dict(
                enable_token_idf=True,
                enable_tag_idf=True,
                max_per_branch=True,
                enable_normalization=True,
                enable_recency=False,
                enable_siblings=False,
            ),
        ),
    ],
)
def test_mode_default_matrix_matches_explicit_effective_options(mode, effective):
    fixture = ontology_directions_fixture()
    common = dict(
        query="attended lgbtq support group",
        kg=fixture.kg,
        ontology=fixture.ontology,
        k=10,
        debug_diagnostics=True,
    )
    preset = retrieve(mode=mode, **common)
    explicit = retrieve(mode="baseline", **effective, **common)

    assert [Path(hit.path).name for hit in preset] == [
        Path(hit.path).name for hit in explicit
    ]
    assert [hit.score for hit in preset] == pytest.approx(
        [hit.score for hit in explicit]
    )
    assert [
        hit.metadata["diagnostics"]["normalized_tag_score"] for hit in preset
    ] == pytest.approx(
        [
            hit.metadata["diagnostics"]["normalized_tag_score"]
            for hit in explicit
        ]
    )


def test_full_specificity_explicit_recency_overrides_mode_default():
    fixture = recency_fixture()
    without = retrieve(
        "running", fixture.kg, fixture.ontology, k=2, mode="full_specificity"
    )
    with_recency = retrieve(
        "running",
        fixture.kg,
        fixture.ontology,
        k=2,
        mode="full_specificity",
        enable_recency=True,
    )

    # The common token is rejected as a query tag in this two-note corpus;
    # these scores are entirely the lexical fallback.
    assert [hit.score for hit in without] == pytest.approx([1.0, 1.0])
    assert Path(with_recency[0].path).name == "newer.md"
    assert with_recency[0].score < without[0].score


def test_baseline_explicit_sibling_setting_overrides_mode_default():
    fixture = ontology_directions_fixture()
    default = retrieve(
        "attended lgbtq support group",
        fixture.kg,
        fixture.ontology,
        k=10,
        use_tfidf=False,
        mode="baseline",
    )
    disabled = retrieve(
        "attended lgbtq support group",
        fixture.kg,
        fixture.ontology,
        k=10,
        use_tfidf=False,
        mode="baseline",
        enable_siblings=False,
    )

    assert Path(default[0].path).name == "direct.md"
    assert [Path(hit.path).name for hit in disabled] == [
        "ancestor.md",
        "direct.md",
        "sibling.md",
    ]


def test_max_per_branch_explicit_false_overrides_mode_default():
    fixture = branch_fixture()
    common = dict(
        query="morning trail running park",
        kg=fixture.kg,
        ontology=fixture.ontology,
        k=5,
        use_tfidf=False,
        use_branch_limit=False,
        debug_diagnostics=True,
    )
    maximum = retrieve(mode="max_per_branch", **common)
    additive = retrieve(mode="max_per_branch", max_per_branch=False, **common)

    assert [Path(hit.path).name for hit in maximum] == [
        "multi-branch-tags.md",
        "single-strong-tag.md",
    ]
    assert [round(hit.score, 10) for hit in maximum] == [0.6312495808, 0.5299896139]
    assert maximum[0].metadata["diagnostics"]["redundant_contributions_removed"] is True
    assert [round(hit.score, 10) for hit in additive] == [1.6750977949, 0.6198361271]
    assert additive[0].metadata["diagnostics"]["redundant_contributions_removed"] is False


def test_explicit_token_and_complete_tag_idf_options_match_presets():
    fixture = ontology_directions_fixture()
    common = dict(
        query="attended lgbtq support group",
        kg=fixture.kg,
        ontology=fixture.ontology,
        k=10,
    )

    token_preset = retrieve(mode="token_idf_match", **common)
    token_explicit = retrieve(mode="baseline", enable_token_idf=True, **common)
    complete_preset = retrieve(mode="complete_tag_idf", **common)
    complete_explicit = retrieve(
        mode="baseline", enable_token_idf=True, enable_tag_idf=True, **common
    )

    assert [hit.score for hit in token_explicit] == pytest.approx(
        [hit.score for hit in token_preset]
    )
    assert [hit.score for hit in complete_explicit] == pytest.approx(
        [hit.score for hit in complete_preset]
    )


def test_explicit_normalization_option_changes_maximum_scores():
    fixture = ontology_directions_fixture()
    common = dict(
        query="attended lgbtq support group",
        kg=fixture.kg,
        ontology=fixture.ontology,
        k=10,
        mode="max_per_branch",
        use_tfidf=False,
        enable_recency=False,
        enable_siblings=False,
        debug_diagnostics=True,
    )
    raw = retrieve(enable_normalization=False, **common)
    normalized = retrieve(enable_normalization=True, **common)

    assert raw[0].score == pytest.approx(2.4562391863)
    assert normalized[0].score == pytest.approx(1.0)
    assert normalized[0].metadata["diagnostics"]["normalized_tag_score"] == pytest.approx(1.0)


def test_custom_relationship_weights_override_current_defaults():
    fixture = ontology_directions_fixture()
    hits = retrieve(
        "attended lgbtq support group",
        fixture.kg,
        fixture.ontology,
        k=10,
        use_tfidf=False,
        mode="baseline",
        enable_token_idf=True,
        enable_recency=False,
        rel_weights={"direct": 0.7, "ancestor": 0.3, "descendant": 0.2, "sibling": 0.05},
        debug_diagnostics=True,
    )

    assert [Path(hit.path).name for hit in hits] == ["direct.md", "ancestor.md", "sibling.md"]
    assert [hit.score for hit in hits] == pytest.approx(
        [1.2817675029 * 0.7, 1.2817675029 * 0.3, 1.2817675029 * 0.05]
    )
    assert hits[0].metadata["diagnostics"]["direct_tag_contribution"] == pytest.approx(
        1.2817675029 * 0.7
    )


def test_query_tag_and_branch_limits_characterization():
    fixture = branch_fixture()

    unlimited = retrieve(
        "morning trail running park",
        fixture.kg,
        fixture.ontology,
        k=2,
        mode="complete_tag_idf",
        use_branch_limit=False,
        max_query_tags=8,
        debug_diagnostics=True,
    )
    one_tag = retrieve(
        "morning trail running park",
        fixture.kg,
        fixture.ontology,
        k=2,
        mode="complete_tag_idf",
        use_branch_limit=False,
        max_query_tags=1,
        debug_diagnostics=True,
    )
    one_branch = retrieve(
        "morning trail running park",
        fixture.kg,
        fixture.ontology,
        k=2,
        mode="complete_tag_idf",
        use_branch_limit=True,
        max_query_branches=1,
        debug_diagnostics=True,
    )

    assert len(unlimited[0].metadata["diagnostics"]["selected_query_tags"]) == 2
    assert len(one_tag[0].metadata["diagnostics"]["selected_query_tags"]) == 1
    assert len(one_branch[0].metadata["diagnostics"]["selected_query_tags"]) == 1


def test_fixed_recency_characterization():
    fixture = recency_fixture()
    hits = retrieve(
        "running",
        fixture.kg,
        fixture.ontology,
        k=2,
        use_tfidf=False,
        mode="baseline",
        debug_diagnostics=True,
    )

    assert [Path(hit.path).name for hit in hits] == ["newer.md", "older.md"]
    assert hits[0].score != hits[1].score
    assert hits[0].metadata["diagnostics"]["recency_multiplier"] == pytest.approx(
        0.7426600655
    )
    assert hits[1].metadata["diagnostics"]["recency_multiplier"] == pytest.approx(
        0.5710703568
    )


def test_lexical_fallback_enabled_and_disabled():
    fixture = lexical_fixture()
    enabled = retrieve(
        "cobalt telescope calibration",
        fixture.kg,
        fixture.ontology,
        k=2,
        use_tfidf=True,
        enable_recency=False,
    )
    disabled = retrieve(
        "cobalt telescope calibration",
        fixture.kg,
        fixture.ontology,
        k=2,
        use_tfidf=False,
        enable_recency=False,
    )

    assert [Path(hit.path).name for hit in enabled] == ["lexical.md"]
    assert enabled[0].score == pytest.approx(1.0)
    assert disabled == []


def test_preference_only_auto_detection_from_hash_preference():
    fixture = preference_fixture()
    hits = retrieve(
        "#preference running",
        fixture.kg,
        fixture.ontology,
        k=5,
        use_tfidf=False,
        enable_recency=False,
    )

    assert [Path(hit.path).name for hit in hits] == [
        "running-preference.md",
        "cycling-preference.md",
    ]
    assert all("preference/" in " ".join(hit.metadata["matched_tags"] + hit.metadata["expansion"]) for hit in hits)


def test_preference_only_explicit_true_and_root_fallback():
    fixture = preference_fixture()
    specific = retrieve(
        "running",
        fixture.kg,
        fixture.ontology,
        k=5,
        preference_only=True,
        use_tfidf=False,
        enable_recency=False,
    )
    fallback = retrieve(
        "what are my preferences",
        fixture.kg,
        fixture.ontology,
        k=5,
        preference_only=True,
        use_tfidf=False,
        enable_recency=False,
    )

    assert [Path(hit.path).name for hit in specific] == ["running-preference.md"]
    assert {Path(hit.path).name for hit in fallback} == {
        "running-preference.md",
        "cycling-preference.md",
    }


def test_preference_only_explicit_false_overrides_hash_detection():
    fixture = preference_fixture()
    hits = retrieve(
        "#preference running",
        fixture.kg,
        fixture.ontology,
        k=5,
        preference_only=False,
        use_tfidf=False,
    )

    assert [Path(hit.path).name for hit in hits] == [
        "running-fact.md",
        "running-preference.md",
        "cycling-preference.md",
    ]


def test_empty_graph_and_zero_k_return_empty():
    assert retrieve("anything", nx.MultiDiGraph(), nx.DiGraph(), k=3) == []

    fixture = lexical_fixture()
    assert retrieve("cobalt", fixture.kg, fixture.ontology, k=0) == []


def test_ontology_only_tag_and_disabled_lexical_return_empty():
    kg = nx.MultiDiGraph()
    ontology = nx.DiGraph()
    ontology.add_edge("topic", "topic/orphan")
    kg.add_node(
        "fixture-notes/file.md",
        kind="file",
        content="unrelated body",
        date=FixedDate(2024, 1, 1),
        turn=1,
        extra_tags=[],
    )

    assert retrieve("orphan", kg, ontology, k=3, use_tfidf=False) == []


def test_file_without_parent_topic_is_still_retrieved_lexically():
    fixture = lexical_fixture()
    lexical_path = fixture.paths["lexical.md"]
    for source, _, key, data in list(fixture.kg.in_edges(lexical_path, keys=True, data=True)):
        if data.get("kind") == "topic-file":
            fixture.kg.remove_edge(source, lexical_path, key)

    hits = retrieve(
        "cobalt telescope calibration",
        fixture.kg,
        fixture.ontology,
        k=2,
        enable_recency=False,
    )

    assert [Path(hit.path).name for hit in hits] == ["lexical.md"]
    assert hits[0].metadata["topic_id"] == ""


@pytest.mark.parametrize("query", ["system cache", "#who/me"])
def test_system_and_who_me_tags_are_excluded_from_normal_matching(query):
    kg = nx.MultiDiGraph()
    ontology = nx.DiGraph()
    ontology.add_nodes_from(["system/cache", "#who/me"])
    for index, tag in enumerate(("system/cache", "#who/me")):
        topic = f"topic:{index}"
        path = f"fixture-notes/{index}.md"
        kg.add_node(tag, kind="tag")
        kg.add_node(topic, kind="topic")
        kg.add_node(
            path,
            kind="file",
            content="irrelevant",
            date=FixedDate(2024, 1, 1),
            turn=index,
            extra_tags=[],
        )
        kg.add_edge(tag, topic, kind="tag-topic")
        kg.add_edge(topic, path, kind="topic-file")

    assert retrieve(query, kg, ontology, k=3, use_tfidf=False) == []
