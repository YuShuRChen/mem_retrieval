from src.evaluations.tag_graph.retrieval.experiments.tag_text_fusion import (
    build_conditions,
    build_facet_conditions,
    compact_per_query_rows,
    normalized_candidate_rows,
    normalized_query_rows,
    paired_changes,
    remaining_any_gold_misses,
    select_primary_condition,
    summarize,
    tag_baseline_conditions,
)


def test_build_conditions_expands_only_body_dependent_settings() -> None:
    conditions = build_conditions(
        strategies=("tags", "union", "adaptive_fallback"),
        body_overlaps=(1, 2),
        fallback_thresholds=(0, 1),
    )

    assert [condition.name for condition in conditions] == [
        "tags",
        "union_body_o1",
        "union_body_o2",
        "adaptive_body_o1_tag_le_0",
        "adaptive_body_o1_tag_le_1",
        "adaptive_body_o2_tag_le_0",
        "adaptive_body_o2_tag_le_1",
    ]


def test_build_facet_conditions_extend_only_the_primary_body_threshold() -> None:
    assert build_facet_conditions((2, 3)) == ()
    assert [condition.name for condition in build_facet_conditions((1, 2))] == [
        "two_tier_body_o1_facet_if_empty",
        "two_tier_body_o1_facet_if_le_1",
        "two_tier_body_o1_facet_if_le_2",
        "two_tier_body_o1_facet_always",
    ]


def test_tag_baselines_keep_lexical_dense_and_selected_union_separate() -> None:
    assert [
        (condition.name, condition.tag_source)
        for condition in tag_baseline_conditions()
    ] == [
        ("lexical_tags", "lexical"),
        ("dense_tags", "dense"),
        ("tags", "combined"),
    ]


def test_tag_baselines_can_freeze_dense_only_experiment2_selection() -> None:
    assert [
        (condition.name, condition.tag_source)
        for condition in tag_baseline_conditions("dense")
    ] == [
        ("lexical_tags", "lexical"),
        ("dense_tags", "dense"),
        ("tags", "dense"),
    ]
    assert all(
        condition.tag_source == "dense"
        for condition in build_conditions(
            strategies=("tags", "two_tier"),
            body_overlaps=(1,),
            fallback_thresholds=(0,),
            selected_tag_source="dense",
        )
    )


def _row(condition: str, *, any_gold: bool, candidates: int) -> dict:
    return {
        "benchmark": "locomo",
        "split": "all",
        "condition": condition,
        "strategy": "tags" if condition == "tags" else "union",
        "tag_source": "combined",
        "body_min_overlap": None if condition == "tags" else 1,
        "fallback_max_tag_candidates": None,
        "facet_expansion": "none",
        "facet_max_base_candidates": None,
        "candidate_unit": "session",
        "case_id": "case",
        "query_id": "query",
        "question_type": "single-hop",
        "question": "Where did I travel?",
        "query_facets": "where",
        "evaluable": True,
        "total_units": 10,
        "candidate_units": candidates,
        "candidate_fraction": candidates / 10,
        "removed_fraction": 1 - candidates / 10,
        "zero_candidates": not candidates,
        "tag_candidates": 1,
        "body_candidates": 2,
        "facet_candidates": 0,
        "body_only_candidates": max(0, candidates - 1),
        "tier_two_candidates": 0,
        "facet_only_candidates": 0,
        "tier_three_candidates": 0,
        "body_fallback_used": False,
        "facet_expansion_used": False,
        "any_gold_retained": any_gold,
        "all_gold_retained": any_gold,
        "gold_recall": float(any_gold),
        "any_gold_gain_vs_tags": condition != "tags" and any_gold,
        "any_gold_loss_vs_tags": False,
        "any_gold_gain_vs_primary": False,
        "any_gold_loss_vs_primary": False,
        "new_gold_from_body_only": int(condition != "tags" and any_gold),
        "new_gold_from_facet_only": 0,
        "elapsed_seconds": 0.01,
        "gold_unit_ids": "gold",
        "retained_gold_unit_ids": "gold" if any_gold else "",
        "body_only_candidate_unit_ids": "gold" if condition != "tags" else "",
        "facet_candidate_unit_ids": "",
    }


def test_summary_and_paired_changes_report_body_recovery() -> None:
    rows = (
        _row("tags", any_gold=False, candidates=1),
        _row("union_body_o1", any_gold=True, candidates=2),
    )

    summaries = {row["condition"]: row for row in summarize(rows)}
    changes = paired_changes(rows)

    assert summaries["union_body_o1"]["any_gold_retained"] == 1.0
    assert summaries["union_body_o1"]["any_gold_gained_vs_tags"] == 1
    assert changes[0]["condition"] == "union_body_o1"
    assert changes[0]["tag_any_gold"] is False
    assert changes[0]["condition_any_gold"] is True


def test_repeated_query_and_channel_data_are_normalized_before_writing() -> None:
    rows = [
        {
            **_row("tags", any_gold=False, candidates=1),
            "annotation_status": "evaluable",
            "annotation_details": "",
            "candidate_unit_ids": "tag",
            "tag_candidate_unit_ids": "tag",
            "body_candidate_unit_ids": "",
        },
        {
            **_row("union_body_o1", any_gold=True, candidates=2),
            "annotation_status": "evaluable",
            "annotation_details": "",
            "candidate_unit_ids": "body|tag",
            "tag_candidate_unit_ids": "tag",
            "body_candidate_unit_ids": "body",
        },
    ]

    assert len(normalized_query_rows(rows)) == 1
    assert len(normalized_candidate_rows(rows)) == 2
    compact = compact_per_query_rows(rows)
    assert "question" not in compact[0]
    assert "candidate_unit_ids" not in compact[0]


def test_remaining_misses_distinguish_empty_from_wrong_candidates() -> None:
    empty = {
        **_row("two_tier_body_o1", any_gold=False, candidates=0),
        "zero_candidates": True,
        "tag_candidates": 0,
        "body_candidates": 0,
        "gold_units": 1,
        "candidate_unit_ids": "",
    }
    wrong = {
        **_row("two_tier_body_o1", any_gold=False, candidates=1),
        "zero_candidates": False,
        "gold_units": 1,
        "candidate_unit_ids": "wrong",
    }

    misses = remaining_any_gold_misses((empty, wrong))

    assert [row["classification"] for row in misses] == [
        "no_channel_candidates",
        "non_gold_candidates_only",
    ]


def test_primary_selection_uses_development_coverage_then_candidate_size() -> None:
    rows = []
    for condition, any_gold, candidates in (
        ("two_tier_body_o1", False, 1),
        ("two_tier_body_o1_facet_if_empty", True, 2),
        ("two_tier_body_o1_facet_if_le_1", True, 3),
    ):
        rows.append(
            {
                **_row(condition, any_gold=any_gold, candidates=candidates),
                "evaluation_split": "development",
            }
        )

    selected = select_primary_condition(rows)

    assert selected["condition"] == "two_tier_body_o1_facet_if_empty"
    assert selected["selection_scope"] == "development"


def test_primary_selection_can_prioritize_every_gold() -> None:
    rows = []
    for condition, any_gold, all_gold, candidates in (
        ("tags", True, False, 1),
        ("two_tier_body_o1", True, True, 3),
    ):
        row = {
            **_row(condition, any_gold=any_gold, candidates=candidates),
            "evaluation_split": "development",
            "all_gold_retained": all_gold,
            "gold_recall": 0.5 if not all_gold else 1.0,
        }
        rows.append(row)

    selected = select_primary_condition(rows, objective="every")

    assert selected["condition"] == "two_tier_body_o1"
    assert selected["objective"] == "every"
