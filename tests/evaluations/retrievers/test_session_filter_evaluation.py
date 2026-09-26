from pathlib import Path

from src.evaluations.evaluate_session_filter import evaluate
from src.evaluations.retrieval.filtering.longmemeval_v6 import (
    cases_with_skipped_user_messages,
    load_v6_session_features,
    v6_note_session_index,
)


def _record(case_id: str, *, blank_assistant: bool = False) -> dict:
    messages = [
        {"role": "user", "content": "Maya adopted a dog"},
        {"role": "assistant", "content": "She adopted a pet"},
    ]
    if blank_assistant:
        messages.extend((
            {"role": "assistant", "content": ""},
            {"role": "user", "content": "A later user message"},
        ))
    return {
        "question_id": case_id,
        "question_type": "single-session-user",
        "question": "What pet did Maya adopt?",
        "answer_session_ids": ["session-one"],
        "haystack_session_ids": ["session-one"],
        "haystack_dates": ["2023/05/20 (Sat) 02:21"],
        "haystack_sessions": [messages],
    }


def _write_case(root: Path, case_id: str) -> None:
    case_dir = root / case_id
    case_dir.mkdir()
    (case_dir / "ingestion_manifest.json").write_text(
        '{"pipeline_version":"four_pass_hierarchical_v6",'
        '"note_identity_version":"reserved_slots_v1","model":"qwen3-small"}'
    )
    (case_dir / "2023-05-20-001-maya-pet.md").write_text(
        "#who:maya #what:pet/dog\n\nMaya adopted a dog\n"
    )


def test_v6_index_and_exclusion_preserve_source_roles() -> None:
    record = _record("skipped", blank_assistant=True)
    assert cases_with_skipped_user_messages([record]) == ("skipped",)
    assert v6_note_session_index(record) == {"2023-05-20-001-": "session-one"}


def test_evaluation_selects_on_development_and_scores_held_out(tmp_path: Path) -> None:
    records = [_record("case-a"), _record("case-b"), _record("skipped", blank_assistant=True)]
    for case_id in ("case-a", "case-b"):
        _write_case(tmp_path, case_id)
    features = load_v6_session_features(records[0], tmp_path / "case-a")
    assert len(features) == 1
    assert features[0].session_id == "session-one"
    assert "dog" in features[0].lexical_tokens
    assert "dog" in features[0].tag_tokens
    assert "pet/dog" in features[0].tag_paths
    assert "what:pet/dog" in features[0].faceted_tag_paths

    result = evaluate(
        records=records,
        corpus_root=tmp_path,
        target_recall=1.0,
        test_fraction=0.5,
        seed="test",
        max_overlap=2,
    )
    assert result["excluded_case_ids"] == ["skipped"]
    assert result["source_failures"] == []
    assert len(result["selected_rows"]) == 2
    assert all(row["all_gold_kept"] for row in result["selected_rows"])
    assert all(row["candidate_session_ids"] == ["session-one"] for row in result["selected_rows"])


def test_all_gold_metric_detects_a_missing_second_session(tmp_path: Path) -> None:
    first = _record("case-a")
    first["answer_session_ids"] = ["session-one", "session-two"]
    first["haystack_session_ids"].append("session-two")
    first["haystack_dates"].append("2023/05/21 (Sun) 02:21")
    first["haystack_sessions"].append([
        {"role": "user", "content": "Bob discussed weather"},
        {"role": "assistant", "content": "It may rain"},
    ])
    second = _record("case-b")
    _write_case(tmp_path, "case-a")
    _write_case(tmp_path, "case-b")
    (tmp_path / "case-a" / "2023-05-21-001-bob-weather.md").write_text(
        "#who:bob #what:weather/rain\n\nBob discussed weather\n"
    )

    result = evaluate(
        records=[first, second],
        corpus_root=tmp_path,
        target_recall=1.0,
        test_fraction=0.5,
        seed="test",
        max_overlap=1,
    )
    row = next(
        row for row in result["all_rows"]
        if row["case_id"] == "case-a" and row["mode"] == "union"
    )
    assert row["any_gold_kept"] is True
    assert row["all_gold_kept"] is False
    assert row["missing_gold_session_ids"] == ["session-two"]


def test_evaluation_can_compare_exact_and_shared_morphology(tmp_path: Path) -> None:
    record = _record("museum-case")
    record["question"] = "Which museums did I visit?"
    _write_case(tmp_path, "museum-case")
    (tmp_path / "museum-case" / "2023-05-20-001-maya-pet.md").write_text(
        "#where:location/museum\n\nA visit was recorded.\n"
    )

    def tag_row(normalization: str) -> dict:
        result = evaluate(
            records=[record], corpus_root=tmp_path, target_recall=1.0,
            test_fraction=1e-9, seed="test", max_overlap=1,
            normalization=normalization,
        )
        return next(row for row in result["all_rows"] if row["mode"] == "tags")

    assert tag_row("exact")["all_gold_kept"] is False
    assert tag_row("morphological")["all_gold_kept"] is True
