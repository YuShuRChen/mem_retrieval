import json
from dataclasses import replace
from pathlib import Path

import pytest

from src.benchmarks.longmemeval import LongMemEvalAdapter
from src.benchmarks.ingestion_profiles import LONGMEMEVAL_PROFILE
from src.ingestion.contracts import IngestionMessage
from src.ingestion.source_artifacts import source_exclusion_for_turn
from src.methods.tag_graph.ingestion.artifact_retention import (
    bundle_resume_state, hydrate_resume_bundles,
)
from src.methods.tag_graph.ingestion.decision_audit import (
    DecisionAuditError, decision_audit_path, load_decision_audit,
    quarantine_inconsistent_cases_for_resume, resume_case_issues,
)
from src.methods.tag_graph.ingestion.resume import build_resumable_work_plan
from src.methods.tag_graph.ingestion.runtime import FourPassCaseRunner
from tests.evaluations.benchmarking.test_ingestion_runner import FakePipeline, FakeStore


USER_PLACEHOLDER = (
    "(I did not generate a response here, as the conversation is already concluded. "
    "The user has thanked the assistant and indicated that they have everything they need.)"
)
ASSISTANT_PLACEHOLDER = (
    "This conversation has reached its natural conclusion. "
    "The user has expressed gratitude and indicated that they have all the necessary information. "
    "There's no need for further assistance or follow-up questions. "
    "The goal of providing helpful and informative responses has been achieved!"
)


def _case(user=USER_PLACEHOLDER, assistant=ASSISTANT_PLACEHOLDER, *, has_answer=False):
    record = {
        "question_id": "synthetic-case",
        "haystack_session_ids": ["s1"],
        "haystack_dates": ["2025/01/01 (Wed) 10:00"],
        "haystack_sessions": [[
            {"role": "user", "content": "I enjoy pottery."},
            {"role": "assistant", "content": "That sounds relaxing."},
            {"role": "user", "content": user, "has_answer": has_answer},
            {"role": "assistant", "content": assistant},
            {"role": "user", "content": "I also paint."},
            {"role": "assistant", "content": "What do you paint?"},
        ]],
    }
    adapter = LongMemEvalAdapter()
    parsed = adapter._parse_records([record])[0]
    prepared = LONGMEMEVAL_PROFILE.to_ingestion_inputs(
        (parsed,), rendering_mode="default", artifact_name_for=adapter.output_case_name,
    )[0]
    return parsed, prepared


@pytest.mark.parametrize("user,assistant,has_answer", [
    ("I did not generate a response here.", ASSISTANT_PLACEHOLDER, False),
    ("Please translate: " + USER_PLACEHOLDER, ASSISTANT_PLACEHOLDER, False),
    (USER_PLACEHOLDER + " I moved to Boston.", ASSISTANT_PLACEHOLDER, False),
    (USER_PLACEHOLDER, "I can help you again tomorrow.", False),
    (USER_PLACEHOLDER, ASSISTANT_PLACEHOLDER + " I moved yesterday.", False),
    (USER_PLACEHOLDER, ASSISTANT_PLACEHOLDER, True),
    ("Thanks, this conversation is concluded.", ASSISTANT_PLACEHOLDER, False),
])
def test_real_or_answer_bearing_messages_are_not_excluded(user, assistant, has_answer):
    _, case = _case(user, assistant, has_answer=has_answer)
    assert source_exclusion_for_turn(case.turns[1]) is None


def test_adapter_preserves_identity_indices_and_original_text():
    parsed, case = _case()
    _, ordinary = _case("Ordinary user message", "Ordinary assistant message")
    assert [t.turn_id for t in case.turns] == [t.turn_id for t in ordinary.turns]
    assert [t.ordinal for t in case.turns] == [1, 2, 3]
    assert parsed.interactions[1].user_text == USER_PLACEHOLDER
    exclusion = source_exclusion_for_turn(case.turns[1])
    assert exclusion["status"] == "success_empty"
    assert exclusion["reason"] == "synthetic_no_response"
    assert exclusion["source_message_indices"] == [2, 3]
    assert exclusion["messages"][0]["content"] == USER_PLACEHOLDER


def _runner(tmp_path):
    pipeline = FakePipeline()
    store = FakeStore(tmp_path)
    return FourPassCaseRunner(
        pipeline_factory=lambda **kwargs: pipeline,
        store_factory=lambda _: store,
    ), pipeline, store


def test_excluded_turn_has_audit_no_note_no_pipeline_call_and_resumes(tmp_path):
    _, case = _case()
    case_dir = tmp_path / case.artifact_name
    runner, pipeline, store = _runner(case_dir)
    result = runner.ingest_case(case, output_dir=case_dir)
    assert len(pipeline.calls) == len(store.remember_calls) == 2
    assert result.processed_count == 3
    assert result.interactions[1].note_path is None
    assert result.interactions[1].memory_worthy is False
    assert pipeline.calls[1]["turn"].history_context == "User: I enjoy pottery.\nAssistant: That sounds relaxing."
    assert not list(case_dir.glob("2025-01-01-002-*.md"))
    audit_path = decision_audit_path(case_dir, case.turns[1].turn_id)
    audit = json.loads(audit_path.read_text())
    assert audit["source_exclusion"]["messages"][1]["content"] == ASSISTANT_PLACEHOLDER
    assert audit["memory_worthy"] is False
    assert set(audit["stage_status"].values()) == {"skip"}
    assert resume_case_issues(case, case_dir) == ()
    plan = build_resumable_work_plan((case,), output_root=tmp_path)
    assert len(plan.completed_turns) == 3
    resumed = runner.ingest_case(case, output_dir=case_dir)
    assert resumed.skipped_count == 3
    assert len(pipeline.calls) == len(store.remember_calls) == 2
    # The no-note decision is durable across resume bundle publication/restoration.
    (case_dir / "ingestion_manifest.json").write_text("{}")
    bundle_resume_state(case_dir, completed=True)
    audit_path.unlink()
    hydrate_resume_bundles(tmp_path)
    assert resume_case_issues(case, case_dir) == ()


def test_source_exclusion_cannot_hide_an_ordinary_missing_note(tmp_path):
    _, case = _case()
    case_dir = tmp_path / case.artifact_name
    runner, _, _ = _runner(case_dir)
    runner.ingest_case(case, output_dir=case_dir)
    next(case_dir.glob("2025-01-01-001-*.md")).unlink()
    assert any("non_contiguous" in item for item in resume_case_issues(case, case_dir))
    with pytest.raises(RuntimeError, match="non-contiguous"):
        build_resumable_work_plan((case,), output_root=tmp_path)


def test_missing_exclusion_audit_with_later_note_requires_case_reset(tmp_path):
    _, case = _case()
    case_dir = tmp_path / case.artifact_name
    runner, _, _ = _runner(case_dir)
    runner.ingest_case(case, output_dir=case_dir)
    decision_audit_path(case_dir, case.turns[1].turn_id).unlink()
    assert any("non_contiguous" in issue for issue in resume_case_issues(case, case_dir))
    records = quarantine_inconsistent_cases_for_resume((case,), tmp_path)
    assert len(records) == 1
    assert not case_dir.exists()


def test_exclusion_rejects_mutated_source_and_corrupt_audit(tmp_path):
    _, case = _case()
    turn = case.turns[1]
    with pytest.raises(ValueError, match="current turn"):
        source_exclusion_for_turn(replace(
            turn, messages=(IngestionMessage(role="user", content="Real memory"),),
        ))
    case_dir = tmp_path / case.artifact_name
    runner, _, _ = _runner(case_dir)
    runner.ingest_case(case, output_dir=case_dir)
    path = decision_audit_path(case_dir, turn.turn_id)
    audit = json.loads(path.read_text())
    audit["source_exclusion"]["messages"][0]["content"] = "changed"
    path.write_text(json.dumps(audit))
    with pytest.raises(DecisionAuditError, match="hash"):
        load_decision_audit(
            path, expected_benchmark=case.source, expected_case_id=case.case_id,
            expected_interaction_id=turn.turn_id, expected_note_prefix="2025-01-01-002-",
        )
    assert any("invalid_source_exclusion_audit" in issue for issue in resume_case_issues(case, case_dir))


@pytest.mark.parametrize("changed", [{"memory_worthy": True}, {
    "stage_status": dict.fromkeys(
        ("user_concepts", "assistant_concepts", "mapping", "pruning"), "LIVE"
    ),
}])
def test_exclusion_audit_cannot_claim_memory_or_live_extraction(tmp_path, changed):
    _, case = _case()
    case_dir = tmp_path / case.artifact_name
    runner, _, _ = _runner(case_dir)
    runner.ingest_case(case, output_dir=case_dir)
    turn = case.turns[1]
    path = decision_audit_path(case_dir, turn.turn_id)
    audit = json.loads(path.read_text())
    audit.update(changed)
    path.write_text(json.dumps(audit))
    with pytest.raises(DecisionAuditError, match="Excluded source"):
        load_decision_audit(
            path, expected_benchmark=case.source, expected_case_id=case.case_id,
            expected_interaction_id=turn.turn_id, expected_note_prefix="2025-01-01-002-",
        )


def test_old_note_for_excluded_source_requires_whole_case_reset(tmp_path):
    _, case = _case()
    _, old_case = _case("Ordinary user message", "Ordinary assistant message")
    case_dir = tmp_path / case.artifact_name
    runner, _, _ = _runner(case_dir)
    runner.ingest_case(old_case, output_dir=case_dir)
    issues = resume_case_issues(case, case_dir)
    assert "excluded_source_has_note:interaction=2" in issues
    records = quarantine_inconsistent_cases_for_resume((case,), tmp_path)
    assert len(records) == 1
    assert not case_dir.exists()
    assert len(list(Path(records[0]["destination"]).glob("*.md"))) == 3


def test_audit_only_case_is_complete_without_any_note(tmp_path):
    _, case = _case()
    case = replace(case, turns=(case.turns[1],))
    runner, pipeline, store = _runner(tmp_path / case.artifact_name)
    runner.ingest_case(case, output_dir=tmp_path / case.artifact_name)
    assert not pipeline.calls and not store.remember_calls
    assert resume_case_issues(case, tmp_path / case.artifact_name) == ()
    assert len(build_resumable_work_plan((case,), output_root=tmp_path).completed_turns) == 1
