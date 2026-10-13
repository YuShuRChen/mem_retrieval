from src.benchmarks.contracts import BenchmarkCase, BenchmarkInteraction
from src.evaluations.tag_graph.retrieval.experiments.source_coverage import (
    _case_is_complete,
    _classify_issue,
    _literal_markers_cover,
    _note_body,
    _tokens_cover,
)
from datetime import date, datetime


def test_token_coverage_handles_formatting_without_claiming_semantic_aliases() -> None:
    assert _tokens_cover(("SafeRoad Academy",), "SafeRoad\nAcademy")
    assert _tokens_cover(("vegetables",), "a vegetable garden")
    assert _tokens_cover(("Wednesdays 7 PM",), "Wednesdays at 7 PM")
    assert not _tokens_cover(("HRT",), "hormone replacement therapy")


def test_content_audit_excludes_generated_tag_header() -> None:
    note = "#what:medical_treatment/hrt/start\n\n### User\nI started hormone replacement therapy."
    body = _note_body(note)

    assert "#what:" not in body
    assert not _literal_markers_cover(("HRT",), body)
    assert _literal_markers_cover(("hormone replacement therapy",), body)


def test_issue_classification_separates_annotation_and_ingestion_failures() -> None:
    assert (
        _classify_issue(
            gold_source_ids=frozenset({"missing"}),
            invalid_source_ids=frozenset({"missing"}),
            missing_indexed_source_ids=frozenset(),
            gold_count=1,
            strict_content_match=None,
            normalized_content_match=None,
        )
        == "invalid_gold_source_id"
    )
    assert (
        _classify_issue(
            gold_source_ids=frozenset({"valid"}),
            invalid_source_ids=frozenset(),
            missing_indexed_source_ids=frozenset({"valid"}),
            gold_count=1,
            strict_content_match=None,
            normalized_content_match=None,
        )
        == "gold_source_not_indexed"
    )


def test_s_cleaned_completion_requires_one_note_per_interaction(tmp_path) -> None:
    interaction = BenchmarkInteraction(
        interaction_id="i1",
        source_id="s1",
        user_text="u",
        assistant_text="a",
        occurred_at=datetime(2026, 1, 1),
        note_date=date(2026, 1, 1),
    )
    case = BenchmarkCase(
        benchmark="longmemeval",
        case_id="c1",
        display_name="c1",
        interactions=(interaction,),
    )

    assert not _case_is_complete("longmemeval_s_cleaned", case, tmp_path)
    (tmp_path / "note.md").write_text("note")
    assert _case_is_complete("longmemeval_s_cleaned", case, tmp_path)
    assert _case_is_complete("longmemeval", case, tmp_path)
