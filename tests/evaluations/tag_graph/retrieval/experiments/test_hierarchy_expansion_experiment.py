from src.evaluations.tag_graph.retrieval.experiments.hierarchy_expansion import (
    build_conditions,
    build_matrix_conditions,
    compact_per_query_rows,
    normalized_query_rows,
    paired_changes,
    select_condition,
    summarize,
)


def _row(condition: str, *, any_gold: bool, candidates: int, added: int) -> dict:
    return {
        "benchmark": "atant",
        "split": "core",
        "condition": condition,
        "relation": "none" if condition == "none" else "parent_subtree",
        "hops": 0 if condition == "none" else 1,
        "max_relation_units": None,
        "max_base_candidates": None,
        "candidate_unit": "note",
        "case_id": "case",
        "query_id": "query",
        "question_type": "single-hop",
        "question": "What treatment did I discuss?",
        "annotation_status": "evaluable",
        "annotation_details": "",
        "evaluable": True,
        "total_units": 10,
        "gold_units": 1,
        "gold_unit_ids": "gold",
        "seed_nodes": 1,
        "seed_node_ids": "what:health/treatment/cbt",
        "base_candidate_units": 1,
        "base_candidate_unit_ids": "wrong",
        "expansion_applied": condition != "none",
        "traversed_nodes": int(condition != "none"),
        "skipped_nodes": 0,
        "traversed_node_ids": "what:health/treatment" if condition != "none" else "",
        "skipped_node_ids": "",
        "expansion_candidate_units": added,
        "added_candidate_units": added,
        "added_candidate_unit_ids": "gold" if added else "",
        "candidate_units": candidates,
        "candidate_unit_ids": "gold|wrong" if added else "wrong",
        "candidate_fraction": candidates / 10,
        "removed_fraction": 1 - candidates / 10,
        "zero_candidates": False,
        "any_gold_retained": any_gold,
        "all_gold_retained": any_gold,
        "gold_recall": float(any_gold),
        "any_gold_gain_vs_base": condition != "none" and any_gold,
        "all_gold_gain_vs_base": condition != "none" and any_gold,
        "new_gold_units": int(condition != "none" and any_gold),
        "retained_gold_unit_ids": "gold" if any_gold else "",
        "new_gold_unit_ids": "gold" if condition != "none" and any_gold else "",
        "elapsed_seconds": 0.01,
    }


def test_conditions_cover_relations_and_breadth_controls() -> None:
    conditions = {condition.name: condition for condition in build_conditions()}

    assert conditions["none"].config is None
    assert conditions["parent_exact_h2"].config.hops == 2
    assert conditions["parent_subtree_h1_cap3"].config.max_relation_units == 3
    assert conditions["parent_subtree_h1_if_base_le_1"].max_base_candidates == 1
    assert len(build_matrix_conditions()) == 27


def test_selection_prefers_no_graph_when_graph_is_an_exact_tie() -> None:
    baseline = {
        **_row("tags__none", any_gold=True, candidates=2, added=0),
        "condition": "tags__none",
        "candidate_source": "tags",
        "graph_condition": "none",
        "evaluation_split": "development",
    }
    descendant = {
        **baseline,
        "condition": "tags__descendants",
        "graph_condition": "descendants",
        "relation": "descendants",
    }

    selected = select_condition((baseline, descendant), objective="every")

    assert selected["condition"] == "tags__none"


def test_summary_and_changes_measure_recovery_against_frozen_base() -> None:
    rows = (
        _row("none", any_gold=False, candidates=1, added=0),
        _row("parent_subtree_h1", any_gold=True, candidates=2, added=1),
    )

    summary = {row["condition"]: row for row in summarize(rows)}
    changes = paired_changes(rows)

    assert summary["parent_subtree_h1"]["any_gold_retained"] == 1.0
    assert summary["parent_subtree_h1"]["any_gold_gained_vs_base"] == 1
    assert changes[0]["new_gold_unit_ids"] == "gold"


def test_query_text_and_candidate_identifiers_are_normalized() -> None:
    rows = (
        _row("none", any_gold=False, candidates=1, added=0),
        _row("parent_subtree_h1", any_gold=True, candidates=2, added=1),
    )

    assert len(normalized_query_rows(rows)) == 1
    compact = compact_per_query_rows(rows)
    assert "question" not in compact[0]
    assert "candidate_unit_ids" not in compact[0]
