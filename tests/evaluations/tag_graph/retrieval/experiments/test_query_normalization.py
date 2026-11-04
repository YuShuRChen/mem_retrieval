from pathlib import Path

from src.benchmarks.contracts import (
    BenchmarkQuery,
    RelevanceAnnotation,
    RetrievedNote,
)
from src.evaluations.tag_graph.retrieval.experiments.query_normalization import (
    CandidateUnit,
    LoadedCaseUnits,
    _gold_evidence,
    summarize,
)


def test_summary_reports_paired_coverage_gain_and_candidate_cost() -> None:
    common = {
        "benchmark": "locomo",
        "split": "all",
        "candidate_unit": "session",
        "case_id": "case",
        "query_id": "query",
        "evaluable": True,
        "gold_recall": 0.0,
        "any_exact_evidence_note_reachable": False,
        "all_exact_evidence_notes_reachable": False,
        "exact_evidence_note_recall": 0.0,
        "total_units": 10,
        "candidate_fraction": 0.1,
        "removed_fraction": 0.9,
        "zero_candidates": False,
        "elapsed_seconds": 0.01,
    }
    rows = [
        {
            **common,
            "normalization": "exact",
            "candidate_units": 1,
            "any_gold_retained": False,
            "all_gold_retained": False,
        },
        {
            **common,
            "normalization": "plural",
            "candidate_units": 2,
            "candidate_fraction": 0.2,
            "removed_fraction": 0.8,
            "gold_recall": 1.0,
            "any_exact_evidence_note_reachable": True,
            "all_exact_evidence_notes_reachable": True,
            "exact_evidence_note_recall": 1.0,
            "any_gold_retained": True,
            "all_gold_retained": True,
        },
    ]

    by_name = {row["normalization"]: row for row in summarize(rows)}
    assert by_name["plural"]["any_gold_gained_vs_exact"] == 1
    assert by_name["plural"]["all_gold_gained_vs_exact"] == 1
    assert by_name["plural"]["mean_added_candidates_vs_exact"] == 1.0


def test_longmemeval_gold_is_exact_note_derived_not_whole_gold_session() -> None:
    evidence_note = RetrievedNote(
        filename="evidence.md",
        path=Path("evidence.md"),
        rank=1,
        score=0.0,
        text="evidence",
        source_id="gold-session",
        metadata={
            "interaction_id": "gold-session:role-v2:msg-0003",
            "session_id": "gold-session",
        },
    )
    unrelated_note = RetrievedNote(
        filename="unrelated.md",
        path=Path("unrelated.md"),
        rank=2,
        score=0.0,
        text="unrelated",
        source_id="gold-session",
        metadata={
            "interaction_id": "gold-session:role-v2:msg-0001",
            "session_id": "gold-session",
        },
    )
    loaded = LoadedCaseUnits(
        units=(
            CandidateUnit(
                "gold-session", "tag", (evidence_note, unrelated_note)
            ),
        ),
        source_ids=frozenset({"gold-session"}),
        indexed_session_ids=frozenset({"gold-session"}),
        interaction_ids=frozenset({
            "gold-session:role-v2:msg-0001",
            "gold-session:role-v2:msg-0003",
        }),
        candidate_by_interaction_id={
            "gold-session:role-v2:msg-0001": "gold-session",
            "gold-session:role-v2:msg-0003": "gold-session",
        },
    )
    query = BenchmarkQuery(
        benchmark="longmemeval",
        query_id="q",
        case_id="c",
        question="question",
        gold_answer="answer",
        relevance=RelevanceAnnotation(
            source_ids=("gold-session",),
            evidence_ids=("gold-session:role-v2:msg-0003",),
        ),
    )

    result = _gold_evidence(
        benchmark="longmemeval",
        query=query,
        loaded=loaded,
        adapter=None,
    )

    assert result.candidate_units == frozenset({"gold-session"})
    assert result.exact_note_ids == frozenset({
        "gold-session:role-v2:msg-0003"
    })
    assert "gold-session:role-v2:msg-0001" not in result.exact_note_ids


def test_longmemeval_note_candidates_use_only_exact_derived_note() -> None:
    evidence_note = RetrievedNote(
        filename="evidence.md",
        path=Path("evidence.md"),
        rank=1,
        score=0.0,
        text="evidence",
        source_id="gold-session",
        metadata={"interaction_id": "msg-3", "session_id": "gold-session"},
    )
    unrelated_note = RetrievedNote(
        filename="unrelated.md",
        path=Path("unrelated.md"),
        rank=2,
        score=0.0,
        text="unrelated",
        source_id="gold-session",
        metadata={"interaction_id": "msg-1", "session_id": "gold-session"},
    )
    loaded = LoadedCaseUnits(
        units=(
            CandidateUnit("evidence.md", "answer tag", (evidence_note,)),
            CandidateUnit("unrelated.md", "other tag", (unrelated_note,)),
        ),
        source_ids=frozenset({"gold-session"}),
        indexed_session_ids=frozenset({"gold-session"}),
        interaction_ids=frozenset({"msg-1", "msg-3"}),
        candidate_by_interaction_id={
            "msg-1": "unrelated.md",
            "msg-3": "evidence.md",
        },
        candidate_unit="note",
    )
    query = BenchmarkQuery(
        benchmark="longmemeval",
        query_id="q",
        case_id="c",
        question="question",
        gold_answer="answer",
        relevance=RelevanceAnnotation(
            source_ids=("gold-session",), evidence_ids=("msg-3",)
        ),
    )

    result = _gold_evidence(
        benchmark="longmemeval", query=query, loaded=loaded, adapter=None
    )

    assert result.candidate_units == frozenset({"evidence.md"})
    assert result.exact_note_ids == frozenset({"evidence.md"})
    assert result.candidate_by_exact_note_id == {"evidence.md": "evidence.md"}
