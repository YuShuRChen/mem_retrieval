from src.evaluations.tag_graph.retrieval.experiments.filter_signal_audit import (
    _counterfactual_row,
    _provenance,
)


def test_provenance_records_overlapping_channels_in_stable_order() -> None:
    assert (
        _provenance(
            "n1",
            dense=frozenset({"n1"}),
            lexical=frozenset({"n1"}),
            facet=frozenset(),
            recovery=frozenset({"n1"}),
        )
        == "dense_tag+lexical_tag+dense_body_fringe"
    )


def test_counterfactual_counts_removed_gold_and_non_gold_separately() -> None:
    row = _counterfactual_row(
        common={"scope": "evaluation", "benchmark": "toy"},
        variant="current",
        ablation="remove_dense_tag",
        baseline=frozenset({"g1", "g2", "n1", "n2"}),
        candidates=frozenset({"g1", "n2"}),
        gold=frozenset({"g1", "g2"}),
    )

    assert row["candidate_notes_removed"] == 2
    assert row["non_gold_removed"] == 1
    assert row["gold_notes_removed"] == 1
    assert row["baseline_every_gold"] is True
    assert row["every_gold_after_ablation"] is False
    assert row["any_gold_after_ablation"] is True
    assert row["missing_gold_note_ids"] == "g2"
