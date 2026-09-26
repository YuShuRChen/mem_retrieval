from pathlib import Path

from src.evaluations.evaluate_tag_candidates import evaluate


def test_tag_candidate_evaluation_separates_tags_from_session_expansion(tmp_path: Path) -> None:
    record = {
        "question_id": "tag-candidate-case",
        "question_type": "single-session-user",
        "question": "How do I use the Instant Pot?",
        "answer_session_ids": ["gold"],
        "haystack_session_ids": ["gold", "body-distractor"],
        "haystack_dates": ["2023/05/20 (Sat) 02:21", "2023/05/21 (Sun) 02:21"],
        "haystack_sessions": [
            [{"role": "user", "content": "Pressure cooker"}],
            [{"role": "user", "content": "Instant Pot"}],
        ],
    }
    case_dir = tmp_path / "tag-candidate-case"
    case_dir.mkdir()
    (case_dir / "ingestion_manifest.json").write_text(
        '{"pipeline_version":"four_pass_hierarchical_v6",'
        '"note_identity_version":"reserved_slots_v1","model":"qwen3-small"}'
    )
    (case_dir / "2023-05-20-001-gold.md").write_text(
        "#what:recommendation/instant_pot/chickpea_tagine\n\nPressure cooking.\n"
    )
    (case_dir / "2023-05-21-001-distractor.md").write_text(
        "#what:topic/kitchen_appliances\n\nInstant Pot overview.\n"
    )

    result = evaluate(
        records=[record], corpus_root=tmp_path, tag_budgets=(1,),
        bonuses=(0, 0.2), max_depth=3, test_fraction=1e-9,
    )
    fixed = [
        row for row in result["rows"]
        if row["strategy"] == "fixed_depth_2" and row["bonus"] == 0
    ][0]
    assert fixed["selected_tag_ids"] == ["what:recommendation/instant_pot"]
    assert fixed["tag_session_count"] == 1
    assert fixed["tag_all_gold"] is True
    assert fixed["combined_session_count"] == 2
    assert result["source_failures"] == []
    assert result["selected_rows"]
