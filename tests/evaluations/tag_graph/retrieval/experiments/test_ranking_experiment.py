from src.benchmarks.contracts import BenchmarkQuery, RelevanceAnnotation
from src.evaluations.tag_graph.retrieval.experiments.query_normalization import (
    LoadedCaseUnits,
)
from src.evaluations.tag_graph.retrieval.experiments.ranking import (
    build_core_last_gold_conditions,
    NoteCase,
    _budget_metrics,
    _gold_notes,
    _ranking_metrics,
    analyze_saved_rankings,
    load_frozen_candidate_sets,
    load_frozen_candidate_sets_many,
    load_filter_candidate_sets,
    select_condition,
    select_operating_points,
    summarize_gold_note_counts,
)


def test_core_last_gold_conditions_cover_base_signal_choices_only() -> None:
    conditions = build_core_last_gold_conditions()

    assert len(conditions) == 43
    assert {condition.representation for condition in conditions} >= {
        None,
        "tags",
        "combined",
        "separate_tag75",
        "separate_equal",
    }
    assert {condition.family for condition in conditions} == {
        "anchor",
        "last_gold_deterministic_profile",
        "last_gold_fusion_grid",
    }
    assert not any(
        condition.answer_weight
        or condition.temporal_weight
        or condition.duplicate_penalty
        or condition.aspect_coverage_bonus
        or condition.session_repeat_penalty
        for condition in conditions
    )


def _note_case(
    *, evidence: frozenset[str], missing: tuple[str, ...] = ()
) -> NoteCase:
    empty_units = LoadedCaseUnits((), frozenset(), frozenset())
    return NoteCase(
        notes=(),
        note_units=empty_units,
        session_units=empty_units,
        documents=(),
        note_sessions={},
        notes_by_session={},
        note_sources={},
        exact_evidence_notes=evidence,
        evidence_answer_ends={},
        missing_evidence_interactions=missing,
    )


def _query() -> BenchmarkQuery:
    return BenchmarkQuery(
        benchmark="longmemeval",
        query_id="q",
        case_id="q",
        question="question",
        gold_answer="answer",
        relevance=RelevanceAnnotation(source_ids=("answer-session",)),
    )


def test_longmemeval_ranking_uses_message_level_evidence_notes() -> None:
    gold, status, details = _gold_notes(
        benchmark="longmemeval_s_cleaned",
        query=_query(),
        case=_note_case(evidence=frozenset({"answer-note.md"})),
        adapter=object(),
    )

    assert gold == frozenset({"answer-note.md"})
    assert status == "evaluable"
    assert details == ("message_has_answer",)


def test_longmemeval_ranking_excludes_incomplete_evidence_notes() -> None:
    gold, status, details = _gold_notes(
        benchmark="longmemeval_s_cleaned",
        query=_query(),
        case=_note_case(
            evidence=frozenset(), missing=("session:role-v2:msg-0001",)
        ),
        adapter=object(),
    )

    assert gold == frozenset()
    assert status == "gold_note_not_indexed"
    assert details == ("session:role-v2:msg-0001",)


def test_budget_metrics_credit_visible_answer_span_in_truncated_note() -> None:
    metrics = _budget_metrics(
        ("first.md", "gold.md"),
        frozenset({"gold.md"}),
        {"first.md": "s1", "gold.md": "s2"},
        {"first.md": 5, "gold.md": 10},
        (12,),
        evidence_answer_ends={"gold.md": 6},
    )

    assert metrics["hit_tokens_12"] is True
    assert metrics["all_gold_tokens_12"] is True
    assert metrics["used_tokens_12"] == 12
    assert metrics["notes_tokens_12"] == 2


def test_budget_metrics_do_not_credit_answer_after_boundary() -> None:
    metrics = _budget_metrics(
        ("first.md", "gold.md"),
        frozenset({"gold.md"}),
        {"first.md": "s1", "gold.md": "s2"},
        {"first.md": 5, "gold.md": 10},
        (10,),
        evidence_answer_ends={"gold.md": 6},
    )

    assert metrics["hit_tokens_10"] is False
    assert metrics["recall_tokens_10"] == 0.0


def test_frozen_tags_candidates_union_lexical_and_dense(tmp_path) -> None:
    path = tmp_path / "channel_candidates.csv"
    path.write_text(
        "benchmark,split,case_id,query_id,channel,candidate_unit_ids\n"
        "longmemeval_s_cleaned,all,c1,q1,lexical_tags,a.md|b.md\n"
        "longmemeval_s_cleaned,all,c1,q1,dense_tags,b.md|c.md\n"
        "longmemeval_s_cleaned,all,c1,q1,body,z.md\n",
        encoding="utf-8",
    )

    candidates = load_frozen_candidate_sets(path, condition="tags")

    assert candidates[("longmemeval_s_cleaned", "all", "c1", "q1")] == (
        "a.md", "b.md", "c.md"
    )


def test_gated_facet_candidates_expand_only_without_lexical_or_body_match(
    tmp_path,
) -> None:
    path = tmp_path / "channel_candidates.csv"
    path.write_text(
        "benchmark,split,case_id,query_id,channel,min_overlap,candidate_unit_ids\n"
        "atant,core,c1,q1,dense_tags,,dense.md\n"
        "atant,core,c1,q1,lexical_tags,,\n"
        "atant,core,c1,q1,body,1,\n"
        "atant,core,c1,q1,facet,,facet.md\n"
        "atant,core,c2,q2,dense_tags,,dense.md\n"
        "atant,core,c2,q2,lexical_tags,,lexical.md\n"
        "atant,core,c2,q2,body,1,\n"
        "atant,core,c2,q2,facet,,facet.md\n",
        encoding="utf-8",
    )

    candidates = load_frozen_candidate_sets(
        path, condition="tags_gated_facet"
    )

    assert candidates[("atant", "core", "c1", "q1")] == (
        "dense.md", "facet.md"
    )
    assert candidates[("atant", "core", "c2", "q2")] == (
        "dense.md", "lexical.md"
    )


def test_frozen_candidates_reject_another_ingestion_model(tmp_path) -> None:
    path = tmp_path / "channel_candidates.csv"
    path.write_text(
        "benchmark,split,case_id,query_id,channel,candidate_unit_ids,ingestion_model\n"
        "longmemeval_s_cleaned,all,c1,q1,dense_tags,a.md,gemma\n",
        encoding="utf-8",
    )

    try:
        load_frozen_candidate_sets(
            path,
            condition="tags",
            expected_ingestion_model="qwen3-small",
        )
    except ValueError as error:
        assert "expected qwen3-small, found gemma" in str(error)
    else:
        raise AssertionError("candidate model mismatch was not rejected")


def test_frozen_candidate_shards_merge_without_changing_existing_keys(tmp_path) -> None:
    header = "benchmark,split,case_id,query_id,channel,candidate_unit_ids\n"
    first = tmp_path / "first.csv"
    first.write_text(
        header + "longmemeval_s_cleaned,all,c1,q1,dense_tags,a.md\n",
        encoding="utf-8",
    )
    second = tmp_path / "second.csv"
    second.write_text(
        header + "longmemeval_s_cleaned,all,c2,q2,dense_tags,b.md\n",
        encoding="utf-8",
    )

    candidates = load_frozen_candidate_sets_many(
        (first, second), condition="tags"
    )

    assert candidates[("longmemeval_s_cleaned", "all", "c1", "q1")] == ("a.md",)
    assert candidates[("longmemeval_s_cleaned", "all", "c2", "q2")] == ("b.md",)


def test_universal_filter_candidates_select_policy_and_model(tmp_path) -> None:
    path = tmp_path / "candidate_sets.csv"
    path.write_text(
        "benchmark,split,case_id,query_id,policy,candidate_unit_ids,ingestion_model\n"
        "locomo,all,c1,q1,standard,b.md|a.md,qwen3-small\n"
        "locomo,all,c1,q1,conservative_recovery,a.md|b.md|c.md,qwen3-small\n",
        encoding="utf-8",
    )

    candidates = load_filter_candidate_sets(
        path, policy="standard", expected_ingestion_model="qwen3-small"
    )

    assert candidates[("locomo", "all", "c1", "q1")] == ("a.md", "b.md")


def test_ranking_metrics_measure_notes_needed_for_every_gold() -> None:
    metrics = _ranking_metrics(
        ("gold-a", "noise-a", "gold-b", "noise-b"),
        frozenset(("gold-a", "gold-b")),
        {"gold-a": 10, "noise-a": 20, "gold-b": 30, "noise-b": 40},
    )

    assert metrics["all_gold_reachable"] is True
    assert metrics["last_gold_note_rank"] == 3
    assert metrics["notes_to_all_gold"] == 3
    assert metrics["excess_notes_to_all_gold"] == 1
    assert metrics["all_gold_note_concentration"] == 2 / 3
    assert metrics["tokens_to_all_gold"] == 60
    assert metrics["excess_tokens_to_all_gold"] == 20
    assert metrics["all_gold_token_concentration"] == 2 / 3
    assert metrics["note_every_gold_at_4"] is True
    assert metrics["note_every_gold_at_8"] is True


def test_ranking_metrics_assign_zero_concentration_when_gold_is_unreachable() -> None:
    metrics = _ranking_metrics(
        ("gold-a", "noise-a"),
        frozenset(("gold-a", "missing-gold")),
        {"gold-a": 10, "noise-a": 20},
    )

    assert metrics["all_gold_reachable"] is False
    assert metrics["notes_to_all_gold"] is None
    assert metrics["excess_notes_to_all_gold"] is None
    assert metrics["all_gold_note_concentration"] == 0.0
    assert metrics["tokens_to_all_gold"] is None
    assert metrics["all_gold_token_concentration"] == 0.0


def test_saved_ranking_analysis_reports_fixed_note_cutoffs(tmp_path) -> None:
    path = tmp_path / "selected_per_query.csv"
    path.write_text(
        "ingestion_model,benchmark,benchmark_split,evaluation_split,condition,"
        "case_id,query_id,question_type,evaluable,candidate_notes,gold_note_ids,"
        "ranked_note_ids,top_20_note_ids\n"
        "qwen3-small,longmemeval_s_cleaned,all,evaluation,selected,c1,q1,"
        "multi-session,True,5,g1|g2,g1|noise|g2|x|y,g1|noise|g2|x|y\n",
        encoding="utf-8",
    )

    details, summaries = analyze_saved_rankings(path)

    assert details[0]["notes_to_all_gold"] == 3
    assert details[0]["excess_notes_to_all_gold"] == 1
    assert details[0]["all_gold_note_concentration"] == 2 / 3
    assert summaries[0]["note_every_gold_at_4"] == 1.0
    assert summaries[0]["multi_gold_every_at_4"] == 1.0


def test_selection_prioritizes_all_gold_concentration() -> None:
    base = {
        "benchmark": "longmemeval_s_cleaned",
        "evaluation_split": "development",
        "mean_all_gold_note_concentration": 0.5,
        "multi_gold_mean_all_gold_note_concentration": 0.5,
        "all_gold_reachable": 1.0,
        "mean_notes_to_all_gold": 5.0,
        "multi_gold_mean_notes_to_all_gold": 6.0,
        "mean_excess_notes_to_all_gold": 3.0,
        "multi_gold_mean_excess_notes_to_all_gold": 4.0,
        "mean_all_gold_token_concentration": 0.5,
        "note_every_gold_at_4": 0.5,
        "note_every_gold_at_8": 0.8,
        "note_every_gold_at_12": 0.9,
        "note_every_gold_at_16": 0.9,
        "note_every_gold_at_20": 0.9,
        "note_every_gold_at_24": 0.9,
        "multi_gold_every_at_4": 0.4,
        "multi_gold_every_at_8": 0.7,
        "multi_gold_every_at_12": 0.8,
        "multi_gold_every_at_16": 0.8,
        "multi_gold_every_at_20": 0.8,
        "multi_gold_every_at_24": 0.8,
        "hit_tokens_2048": 0.9,
        "recall_tokens_2048": 0.8,
        "all_gold_tokens_2048": 0.7,
        "note_mrr_at_20": 0.8,
        "note_hit_at_5": 0.9,
    }
    lower = {**base, "condition": "lower_concentration", "note_mrr_at_20": 1.0}
    higher = {
        **base,
        "condition": "higher_concentration",
        "mean_all_gold_note_concentration": 0.6,
    }

    selected, _ = select_condition((lower, higher))

    assert selected == "higher_concentration"


def test_operating_points_select_minimum_last_gold_rank_independently() -> None:
    base = {
        "macro_hit_tokens_2048": 0.9,
        "macro_recall_tokens_2048": 0.8,
        "macro_all_gold_tokens_2048": 0.7,
        "macro_note_mrr_at_20": 0.8,
        "macro_note_hit_at_5": 0.9,
        "macro_all_gold_reachable": 1.0,
        "macro_mean_notes_to_all_gold": 5.0,
        "macro_multi_gold_mean_notes_to_all_gold": 6.0,
        "macro_mean_excess_notes_to_all_gold": 3.0,
        "macro_multi_gold_mean_excess_notes_to_all_gold": 4.0,
        "macro_note_every_gold_at_4": 0.5,
        "macro_note_every_gold_at_8": 0.8,
        "macro_note_every_gold_at_12": 0.85,
        "macro_note_every_gold_at_20": 0.9,
        "macro_note_every_gold_at_24": 0.9,
        "macro_all_gold_note_concentration": 0.5,
    }
    coverage = {**base, "condition": "coverage", "macro_hit_tokens_2048": 0.95}
    minimum = {
        **base,
        "condition": "minimum",
        "macro_mean_notes_to_all_gold": 4.0,
        "macro_multi_gold_mean_notes_to_all_gold": 5.0,
        # These deliberately move in the opposite direction to prove that the
        # operating point is selected by last-gold rank itself.
        "macro_mean_excess_notes_to_all_gold": 4.0,
        "macro_multi_gold_mean_excess_notes_to_all_gold": 5.0,
    }

    points = select_operating_points(
        (coverage, minimum), normalized_concentration="normalized"
    )

    assert points == {
        "coverage": "coverage",
        "minimum_last_gold_rank": "minimum",
        "normalized_concentration": "normalized",
    }


def test_gold_note_count_summary_groups_question_types() -> None:
    rows = (
        {
            "benchmark": "longmemeval_s_cleaned",
            "evaluation_split": "evaluation",
            "question_type": "multi-session",
            "evaluable": True,
            "gold_notes": 2,
        },
        {
            "benchmark": "longmemeval_s_cleaned",
            "evaluation_split": "evaluation",
            "question_type": "multi-session",
            "evaluable": True,
            "gold_notes": 4,
        },
    )

    summaries = summarize_gold_note_counts(rows)
    evaluation = next(
        row for row in summaries if row["evaluation_split"] == "evaluation"
    )

    assert evaluation["evaluable_queries"] == 2
    assert evaluation["mean_gold_notes"] == 3.0
    assert evaluation["median_gold_notes"] == 3.0
    assert evaluation["gold_note_count_distribution"] == "2:1|4:1"
