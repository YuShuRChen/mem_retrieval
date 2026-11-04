from src.benchmarks.contracts import (
    BenchmarkCase,
    BenchmarkInteraction,
    RetrievedNote,
)
from src.evaluations.evaluation.note_index import build_note_source_index
from src.evaluations.tag_graph.retrieval.experiments.source_coverage import (
    _audit_exact_evidence,
    _case_is_complete,
    _classify_issue,
    _literal_markers_cover,
    _longmemeval_answer_texts,
    _note_body,
    _tokens_cover,
)
from datetime import date, datetime
from src.ingestion.source_artifacts import build_source_exclusion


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


def test_s_cleaned_completion_accepts_audited_success_empty_exclusion(tmp_path) -> None:
    user_text = (
        "(I did not generate a response here, as the conversation is already "
        "concluded. The user has everything they need.)"
    )
    assistant_text = "This conversation has reached its natural conclusion."
    messages = [
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": assistant_text},
    ]
    interaction = BenchmarkInteraction(
        interaction_id="i1",
        source_id="s1",
        user_text=user_text,
        assistant_text=assistant_text,
        occurred_at=datetime(2026, 1, 1),
        note_date=date(2026, 1, 1),
        metadata={
            "has_answer": False,
            "source_message_indices": (10, 11),
            "source_exclusion": build_source_exclusion(
                policy_version="test_policy_v1",
                reason="synthetic_no_response",
                messages=messages,
                source_message_indices=(10, 11),
            ),
        },
    )
    case = BenchmarkCase(
        benchmark="longmemeval",
        case_id="c1",
        display_name="c1",
        interactions=(interaction,),
    )

    assert _case_is_complete("longmemeval_s_cleaned", case, tmp_path)


def test_longmemeval_answer_texts_select_only_marked_message() -> None:
    interaction = BenchmarkInteraction(
        interaction_id="s1:role-v2:msg-0001",
        source_id="s1",
        session_id="s1",
        user_text="Where did I travel?",
        assistant_text="You traveled to Kyoto.",
        occurred_at=datetime(2026, 1, 1),
        note_date=date(2026, 1, 1),
        note_ordinal=1,
        metadata={
            "original_turn_index": 0,
            "original_assistant_index": 1,
            "answer_message_indices": (1,),
            "has_answer": True,
            "message_normalization_version": "role_aware_messages_v2",
        },
    )

    assert _longmemeval_answer_texts(interaction) == ("You traveled to Kyoto.",)


def test_exact_evidence_audit_maps_longmemeval_message_to_one_note(tmp_path) -> None:
    interaction = BenchmarkInteraction(
        interaction_id="s1:role-v2:msg-0001",
        source_id="s1",
        session_id="s1",
        user_text="Where did I travel?",
        assistant_text="You traveled to Kyoto.",
        occurred_at=datetime(2026, 1, 1),
        note_date=date(2026, 1, 1),
        note_ordinal=1,
        metadata={
            "original_turn_index": 0,
            "original_assistant_index": 1,
            "answer_message_indices": (1,),
            "has_answer": True,
            "message_normalization_version": "role_aware_messages_v2",
        },
    )
    case = BenchmarkCase(
        benchmark="longmemeval",
        case_id="c1",
        display_name="c1",
        interactions=(interaction,),
    )
    filename = "2026-01-01-001-memory.md"
    text = "#what:travel/kyoto\n\n### Assistant\nYou traveled to Kyoto."
    path = tmp_path / filename
    path.write_text(text)
    note = RetrievedNote(filename, path, 1, 0.0, text, source_id="s1")
    index = build_note_source_index(
        case, note_identity_version="role_aware_messages_v2"
    )

    result = _audit_exact_evidence(
        benchmark="longmemeval",
        case=case,
        valid_gold_sources=frozenset({"s1"}),
        source_index=index,
        notes=(note,),
    )

    assert result["exact_evidence_basis"] == "message_has_answer"
    assert result["all_exact_evidence_notes_indexed"] is True
    assert result["all_exact_evidence_texts_literal_preserved"] is True
    assert result["exact_evidence_note_filenames"] == filename


def test_exact_evidence_audit_treats_locomo_turn_as_note_label(tmp_path) -> None:
    interaction = BenchmarkInteraction(
        interaction_id="D1:2",
        source_id="D1:2",
        session_id="session_1",
        user_text="Caroline adopted a dog named Poppy.",
        assistant_text="",
        occurred_at=datetime(2026, 1, 1),
        note_date=date(2026, 1, 1),
        note_ordinal=1,
    )
    case = BenchmarkCase(
        benchmark="locomo",
        case_id="c1",
        display_name="c1",
        interactions=(interaction,),
    )
    filename = "2026-01-01-001-memory.md"
    text = "#what:pets/adoption\n\nCaroline adopted a dog named Poppy."
    path = tmp_path / filename
    path.write_text(text)
    note = RetrievedNote(filename, path, 1, 0.0, text, source_id="D1:2")
    index = build_note_source_index(case, note_identity_version="compact_v0")

    result = _audit_exact_evidence(
        benchmark="locomo",
        case=case,
        valid_gold_sources=frozenset({"D1:2"}),
        source_index=index,
        notes=(note,),
    )

    assert result["exact_evidence_basis"] == "dialogue_turn_id"
    assert result["exact_evidence_note_recall"] == 1.0
    assert result["exact_evidence_text_normalized_recall"] == 1.0
