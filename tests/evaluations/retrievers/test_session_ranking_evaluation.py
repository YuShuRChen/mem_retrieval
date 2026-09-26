from pathlib import Path

from src.evaluations.evaluate_session_ranking import evaluate


def test_same_ranker_can_benefit_from_a_smaller_filter(tmp_path: Path) -> None:
    record = {
        "question_id": "case-a",
        "question_type": "single-session-user",
        "question": "Which museums had paintings?",
        "answer_session_ids": ["gold"],
        "haystack_session_ids": ["gold", "distractor"],
        "haystack_dates": ["2023/05/20 (Sat) 02:21", "2023/05/21 (Sun) 02:21"],
        "haystack_sessions": [
            [{"role": "user", "content": "Museum visit"}],
            [{"role": "user", "content": "Paintings discussion"}],
        ],
    }
    case_dir = tmp_path / "case-a"
    case_dir.mkdir()
    (case_dir / "ingestion_manifest.json").write_text(
        '{"pipeline_version":"four_pass_hierarchical_v6",'
        '"note_identity_version":"reserved_slots_v1","model":"qwen3-small"}'
    )
    (case_dir / "2023-05-20-001-gold.md").write_text(
        "#where:location/museum\n\nA visit was recorded.\n"
    )
    (case_dir / "2023-05-21-001-distractor.md").write_text(
        "#what:unrelated\n\nMuseums had paintings.\n"
    )

    result = evaluate(records=[record], corpus_root=tmp_path, cutoffs=(1,))
    by_mode = {row["mode"]: row for row in result["rows"]}
    assert result["source_failures"] == []
    assert by_mode["all"]["topk_all_gold"] is False
    assert by_mode["tags"]["topk_all_gold"] is True
    assert by_mode["tags"]["candidate_count"] == 1
    assert by_mode["tags"]["candidate_all_gold"] is True

    record["answer_session_ids"] = ["gold", "distractor"]
    multi_gold = evaluate(records=[record], corpus_root=tmp_path, cutoffs=(1,))
    tag_row = next(row for row in multi_gold["rows"] if row["mode"] == "tags")
    assert tag_row["topk_any_gold"] is True
    assert tag_row["topk_all_gold"] is False
    assert tag_row["candidate_all_gold"] is False


def test_parent_expansion_can_restore_a_sibling_gold_session(tmp_path: Path) -> None:
    record = {
        "question_id": "parent-case",
        "question_type": "single-session-user",
        "question": "Which museums?",
        "answer_session_ids": ["gold"],
        "haystack_session_ids": ["seed", "gold"],
        "haystack_dates": ["2023/05/20 (Sat) 02:21", "2023/05/21 (Sun) 02:21"],
        "haystack_sessions": [
            [{"role": "user", "content": "Museum"}],
            [{"role": "user", "content": "Gallery"}],
        ],
    }
    case_dir = tmp_path / "parent-case"
    case_dir.mkdir()
    (case_dir / "ingestion_manifest.json").write_text(
        '{"pipeline_version":"four_pass_hierarchical_v6",'
        '"note_identity_version":"reserved_slots_v1","model":"qwen3-small"}'
    )
    (case_dir / "2023-05-20-001-seed.md").write_text(
        "#where:activity/travel/new_york/museum\n\nA visit.\n"
    )
    (case_dir / "2023-05-21-001-gold.md").write_text(
        "#where:activity/travel/new_york/gallery\n\nAnother visit.\n"
    )

    result = evaluate(
        records=[record], corpus_root=tmp_path, cutoffs=(2,), parent_hops=(0, 1, 2),
    )
    by_mode = {row["mode"]: row for row in result["rows"]}
    assert by_mode["tags"]["candidate_all_gold"] is False
    assert by_mode["tags_parent1"]["candidate_all_gold"] is True
    assert by_mode["tags_parent1"]["candidate_count"] == 2
    assert by_mode["tags_parent1"]["topk_all_gold"] is True
