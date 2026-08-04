from datetime import date
from pathlib import Path

import pytest

import src.methods.tag_graph.retrieval as retrieval_module
from src.methods.tag_graph.retrieval import retrieve
from tests.fixtures.retrieval_graphs import ontology_directions_fixture


class FixedDate(date):
    @classmethod
    def today(cls):
        return cls(2025, 1, 1)


@pytest.fixture(autouse=True)
def fixed_retrieval_date(monkeypatch):
    monkeypatch.setattr(retrieval_module, "date", FixedDate)


def _diagnostic_hits(*, gold_paths=None, k=10):
    fixture = ontology_directions_fixture()
    return retrieve(
        "attended lgbtq support group",
        fixture.kg,
        fixture.ontology,
        k=k,
        mode="complete_tag_idf",
        debug_diagnostics=True,
        gold_evidence_paths=gold_paths,
    )


def test_diagnostics_shape_and_representative_values_characterization():
    hit = _diagnostic_hits()[0]
    diagnostics = hit.metadata["diagnostics"]

    assert set(diagnostics) == {
        "candidate_query_tags",
        "selected_query_tags",
        "token_idf_contributions",
        "complete_tag_idf",
        "direct_tag_contribution",
        "ancestor_contribution",
        "descendant_contribution",
        "sibling_contribution",
        "branches_used",
        "redundant_contributions_removed",
        "normalized_tag_score",
        "lexical_content_score",
        "recency_multiplier",
    }
    assert diagnostics["candidate_query_tags"] == [
        ("event/support_group/attended_lgbtq_support_group", pytest.approx(1.2817675029))
    ]
    assert diagnostics["selected_query_tags"] == [
        (
            "event/support_group/attended_lgbtq_support_group",
            pytest.approx(1.2817675029),
            "event",
        )
    ]
    assert diagnostics["token_idf_contributions"]["lgbtq"] == pytest.approx(
        1.9162907319
    )
    assert diagnostics["complete_tag_idf"][
        "event/support_group/attended_lgbtq_support_group"
    ] == pytest.approx(1.9162907319)
    assert diagnostics["direct_tag_contribution"] == pytest.approx(2.4562391863)
    assert diagnostics["lexical_content_score"] == pytest.approx(0.5402642946)
    assert sorted(diagnostics["branches_used"]) == ["event"]


def test_one_gold_note_at_rank_one_characterization():
    hits = _diagnostic_hits(gold_paths=["direct.md"])
    diagnostics = hits[0].metadata["diagnostics"]

    assert diagnostics["gold_ranks"] == [1]
    assert diagnostics["gold_top_margin"] == pytest.approx(
        hits[0].score - hits[1].score
    )


def test_multiple_gold_notes_characterization():
    hits = _diagnostic_hits(gold_paths=["direct.md", "ancestor.md"])

    assert hits[0].metadata["diagnostics"]["gold_ranks"] == [1, 2]
    assert all(
        hit.metadata["diagnostics"]["gold_ranks"] == [1, 2] for hit in hits
    )


def test_no_retrieved_gold_note_characterization():
    hits = _diagnostic_hits(gold_paths=["absent.md"])

    assert hits[0].metadata["diagnostics"]["gold_ranks"] == []
    assert hits[0].metadata["diagnostics"]["gold_top_margin"] is None


def test_gold_below_highest_incorrect_result_characterization():
    hits = _diagnostic_hits(gold_paths=["ancestor.md"])
    by_name = {Path(hit.path).name: hit for hit in hits}
    diagnostics = hits[0].metadata["diagnostics"]

    assert diagnostics["gold_ranks"] == [2]
    assert diagnostics["gold_top_margin"] == pytest.approx(
        by_name["ancestor.md"].score - by_name["direct.md"].score
    )
    assert diagnostics["gold_top_margin"] < 0


def test_gold_ranks_are_computed_before_k_truncation_characterization():
    hits = _diagnostic_hits(gold_paths=["sibling.md"], k=1)

    assert [Path(hit.path).name for hit in hits] == ["direct.md"]
    assert hits[0].metadata["diagnostics"]["gold_ranks"] == [3]
