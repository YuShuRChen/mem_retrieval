from src.evaluations.tag_graph.retrieval.experiments.query_to_tag_matching_report import (
    combine_summaries,
    hybrid_budget20_misses,
)


def test_combine_summaries_weights_split_metrics_by_evaluable_queries() -> None:
    normalization = [
        {
            "benchmark": "atant", "split": "a", "normalization": "exact",
            "candidate_unit": "note", "queries": "2", "evaluable_queries": "2",
            "non_evaluable_queries": "0", "any_gold_retained": "0.5",
            "all_gold_retained": "0.25", "mean_gold_recall": "0.4",
            "any_exact_evidence_note_reachable": "0.5",
            "all_exact_evidence_notes_reachable": "0.25",
            "mean_exact_evidence_note_recall": "0.4",
            "mean_candidate_units": "2", "mean_candidate_fraction": "0.2",
            "mean_removed_fraction": "0.8",
        },
        {
            "benchmark": "atant", "split": "b", "normalization": "exact",
            "candidate_unit": "note", "queries": "1", "evaluable_queries": "1",
            "non_evaluable_queries": "0", "any_gold_retained": "1.0",
            "all_gold_retained": "1.0", "mean_gold_recall": "1.0",
            "any_exact_evidence_note_reachable": "1.0",
            "all_exact_evidence_notes_reachable": "1.0",
            "mean_exact_evidence_note_recall": "1.0",
            "mean_candidate_units": "5", "mean_candidate_fraction": "0.5",
            "mean_removed_fraction": "0.5",
        },
    ]
    selection = [
        {
            "benchmark": "locomo", "split": "all", "strategy": "full_path",
            "tag_budget": "10", "candidate_unit": "session", "queries": "1",
            "evaluable_queries": "1", "non_evaluable_queries": "0",
            "any_gold_reached": "1", "all_gold_reached": "1",
            "mean_gold_recall": "1", "mean_candidate_units": "3",
            "any_exact_evidence_note_reachable": "1",
            "all_exact_evidence_notes_reachable": "1",
            "mean_exact_evidence_note_recall": "1",
            "mean_candidate_fraction": "0.3", "mean_removed_fraction": "0.7",
        }
    ]

    all_matching = [dict(selection[0], tag_budget="100000")]
    embedding = [
        {
            "scope": "all", "benchmark": "atant",
            "configuration": "lexical_union_dense_full_path",
            "similarity_threshold": "0.2", "candidate_unit": "note",
            "queries": "3", "evaluable_queries": "3",
            "non_evaluable_queries": "0", "any_gold_reached": "1",
            "all_gold_reached": "0.9", "mean_gold_recall": "0.95",
            "any_exact_evidence_note_reachable": "1",
            "all_exact_evidence_notes_reachable": "0.9",
            "mean_exact_evidence_note_recall": "0.95",
            "mean_candidate_units": "4", "mean_candidate_fraction": "0.4",
            "mean_removed_fraction": "0.6",
        }
    ]
    rows = combine_summaries(normalization, selection, all_matching, embedding)
    normalized = next(row for row in rows if row["phase"] == "normalization")
    assert normalized["queries"] == 3
    assert normalized["any_gold"] == 2 / 3
    assert normalized["any_exact_evidence_note"] == 2 / 3
    assert normalized["mean_candidate_units"] == 3
    selected = next(row for row in rows if row["phase"] == "tag_selection")
    assert selected["tag_budget"] == 10
    assert selected["any_gold"] == 1
    unbounded = next(row for row in rows if row["phase"] == "all_matching")
    assert unbounded["tag_budget"] is None
    dense = next(row for row in rows if row["phase"] == "embedding")
    assert dense["similarity_threshold"] == 0.2
    assert dense["any_exact_evidence_note"] == 1


def test_hybrid_budget20_misses_classifies_budget_and_no_match() -> None:
    base = {
        "strategy": "hybrid_specificity_diverse", "evaluable": "True",
        "any_gold_reached_at_20": "False", "benchmark": "locomo",
        "split": "all", "case_id": "case", "query_id": "q",
        "question_type": "1", "question": "question", "gold_units": "1",
        "gold_unit_ids": "session_1", "candidate_units_at_20": "2",
        "candidate_unit_ids_at_20": "session_2", "zero_candidates_at_20": "False",
        "any_gold_reached_at_50": "True",
    }
    no_candidates = dict(
        base,
        query_id="q2",
        zero_candidates_at_20="True",
        any_gold_reached_at_50="False",
    )
    misses = hybrid_budget20_misses((base, no_candidates))
    assert [row["classification"] for row in misses] == [
        "budget_or_ordering", "no_tag_candidates"
    ]
