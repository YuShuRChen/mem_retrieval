from src.evaluations.tag_graph.retrieval.experiments.tag_matching import (
    _budget_fields,
    summarize,
)
from src.evaluations.tag_graph.retrieval.experiments.query_normalization import (
    GoldEvidence,
)
from src.methods.tag_graph.retrieval.filtering import SessionFeatures
from src.methods.tag_graph.retrieval.tag_matching import expand_query_with_wordnet
from src.methods.tag_graph.retrieval.tag_candidates import (
    build_tag_nodes,
    rank_tag_candidates,
)


def test_budget_fields_measure_direct_candidate_survival() -> None:
    sessions = (
        SessionFeatures(
            "gold",
            frozenset(),
            frozenset(),
            1,
            faceted_tag_paths=frozenset({"what:relationship/spouse/alex"}),
        ),
        SessionFeatures(
            "other",
            frozenset(),
            frozenset(),
            1,
            faceted_tag_paths=frozenset({"what:travel/paris"}),
        ),
    )
    ranked = rank_tag_candidates(
        expand_query_with_wordnet("Who is my partner?"),
        build_tag_nodes(sessions),
        strategy="specificity",
        limit=5,
    )
    fields = _budget_fields(
        ranked=ranked,
        evidence=GoldEvidence(
            candidate_units=frozenset({"gold"}),
            exact_note_ids=frozenset({"evidence-note-1", "evidence-note-2"}),
            candidate_by_exact_note_id={
                "evidence-note-1": "gold",
                "evidence-note-2": "gold",
            },
            status="evaluable",
            details=(),
            basis="dialogue_turn_id",
        ),
        total_units=2,
        evaluable=True,
        budgets=(1, 3),
    )
    assert fields["any_gold_reached_at_1"] is True
    assert fields["all_gold_reached_at_1"] is True
    assert fields["candidate_units_at_1"] == 1
    assert fields["all_exact_evidence_notes_reachable_at_1"] is True
    assert fields["exact_evidence_note_recall_at_1"] == 1.0


def test_summary_expands_each_saved_budget() -> None:
    row = {
        "benchmark": "locomo",
        "split": "all",
        "strategy": "full_path",
        "candidate_unit": "session",
        "evaluable": True,
        "first_gold_tag_rank": 1,
        "elapsed_seconds": 0.01,
    }
    for budget, candidates in ((1, 1), (3, 2)):
        suffix = f"at_{budget}"
        row.update(
            {
                f"candidate_units_{suffix}": candidates,
                f"candidate_fraction_{suffix}": candidates / 4,
                f"removed_fraction_{suffix}": 1 - candidates / 4,
                f"zero_candidates_{suffix}": False,
                f"any_gold_reached_{suffix}": True,
                f"all_gold_reached_{suffix}": budget == 3,
                f"gold_recall_{suffix}": 1.0 if budget == 3 else 0.5,
                f"any_exact_evidence_note_reachable_{suffix}": True,
                f"all_exact_evidence_notes_reachable_{suffix}": budget == 3,
                f"exact_evidence_note_recall_{suffix}": (
                    1.0 if budget == 3 else 0.5
                ),
            }
        )

    summaries = summarize((row,), budgets=(1, 3))
    assert [item["tag_budget"] for item in summaries] == [1, 3]
    assert summaries[0]["mean_candidate_units"] == 1.0
    assert summaries[1]["all_gold_reached"] == 1.0
