from pathlib import Path

from src.evaluations.evaluate_tag_prior import evaluate


def test_tag_prior_keeps_union_candidates_and_can_change_top_rank(tmp_path: Path) -> None:
    record = {
        "question_id": "tag-prior-case",
        "question_type": "single-session-user",
        "question": "Which museums had paintings?",
        "answer_session_ids": ["gold"],
        "haystack_session_ids": ["gold", "distractor"],
        "haystack_dates": ["2023/05/20 (Sat) 02:21", "2023/05/21 (Sun) 02:21"],
        "haystack_sessions": [
            [{"role": "user", "content": "Museum"}],
            [{"role": "user", "content": "Paintings"}],
        ],
    }
    case_dir = tmp_path / "tag-prior-case"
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

    result = evaluate(
        records=[record], corpus_root=tmp_path, bonuses=(0, 0.8),
        cutoffs=(1, 5), test_fraction=1e-9,
    )
    at_one = {row["bonus"]: row for row in result["rows"] if row["k"] == 1}
    assert at_one[0]["candidate_count"] == at_one[0.8]["candidate_count"] == 2
    assert at_one[0]["tag_only_count"] == 1
    assert at_one[0]["body_only_count"] == 1
    assert at_one[0]["topk_all_gold"] is False
    assert at_one[0.8]["topk_all_gold"] is True
    assert at_one[0]["first_gold_rank"] == 2
    assert at_one[0]["reciprocal_rank_at_k"] == 0
    assert at_one[0]["reciprocal_rank_full"] == 0.5
    assert at_one[0.8]["first_gold_rank"] == 1
    assert at_one[0.8]["reciprocal_rank_at_k"] == 1
    assert result["selected_bonus"] == 0
