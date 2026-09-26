"""Replacement coverage for the deleted tests/methods/tag_graph/ingestion/
test_e2e_ingestion.py (git show HEAD:<path> confirms it was LongMemEval-
specific: it imported src.evaluations.longmemeval_runtime._process_one_case_impl
and loaded tests/fixtures/longmemeval_ingestion/minimal_cases.json -- both now
retired). That file's test_resume_and_partial_failure proved a property no
current test exercises for LongMemEval: after a mid-run crash, a resumed run
must skip the already-committed turn and correctly reconstruct that turn's
content into the NEXT turn's history context. This file provides equivalent
coverage against the current generic engine (FourPassCaseRunner) instead of
the retired _process_one_case_impl.

test_e2e_ingestion.py's test_golden_e2e_ingestion_success (multi-session
ontology-building content assertions) is NOT reproduced here -- see the
owner-facing report for why that one is reported as a still-open partial gap
rather than papered over with a superficial replacement.
"""

import shutil
import tempfile
from datetime import date, datetime
from pathlib import Path

import pytest

from src.benchmarks.contracts import BenchmarkCase, BenchmarkInteraction
from src.benchmarks.ingestion_profiles import LONGMEMEVAL_PROFILE
from src.methods.tag_graph.ingestion.circuit_breaker import StructuralFailureTracker
from src.methods.tag_graph.ingestion.contracts import FOUR_PASS_PIPELINE_VERSION
from src.methods.tag_graph.ingestion.pipeline_factory import create_case_ingestion_pipeline
from src.methods.tag_graph.ingestion.runtime import FourPassCaseRunner, FourPassIngestionConfig
from src.methods.tag_graph.ingestion.store import FileTagGraphStore


class _FakeResponse:
    def __init__(self, text):
        self.text = text
        self.date = "2026-07-22"
        self.prompt_tokens = 100
        self.completion_tokens = 50


class FakeRunner:
    def __init__(self, responses, fail_on_idx=None):
        self.responses = list(responses)
        self.idx = 0
        self.calls = []
        self.fail_on_idx = fail_on_idx
        self.model = "mock-model"

    def generate(self, prompt, **kwargs):
        self.calls.append({"prompt": prompt, "kwargs": kwargs})
        if self.fail_on_idx is not None and self.idx == self.fail_on_idx:
            self.idx += 1
            raise RuntimeError("Simulated LLM network crash")
        resp_text = self.responses[self.idx]
        self.idx += 1
        return _FakeResponse(resp_text)


def _make_case() -> BenchmarkCase:
    interactions = (
        BenchmarkInteraction(
            interaction_id="turn-1",
            source_id="turn-1",
            session_id="session-a",
            user_text="I bought a concert ticket to see Phoebe Bridgers.",
            assistant_text="Nice, when is the show?",
            occurred_at=datetime(2026, 7, 21, 10, 0),
            note_date=date(2026, 7, 21),
            note_ordinal=1,
        ),
        BenchmarkInteraction(
            interaction_id="turn-2",
            source_id="turn-2",
            session_id="session-b",
            user_text="I'm checking in for my flight to LA.",
            assistant_text="Safe travels!",
            occurred_at=datetime(2026, 7, 22, 9, 0),
            note_date=date(2026, 7, 22),
            note_ordinal=1,
        ),
    )
    return BenchmarkCase("longmemeval", "case-lme-resume-001", "case-lme-resume-001", interactions)


def _make_runner(client) -> FourPassCaseRunner:
    tracker = StructuralFailureTracker(failure_limit=8)
    pipeline_factory = lambda case_dir, log_fn: create_case_ingestion_pipeline(
        llm=client,
        case_dir=case_dir,
        log_fn=log_fn,
        structural_failure_tracker=tracker,
        no_cache=True,
        refresh_cache=False,
        provider_attempts=3,
        validation_attempts=3,
        provider="mock",
        model="mock-model",
        pipeline_version=FOUR_PASS_PIPELINE_VERSION,
        rendering_mode="default",
        model_context_limit=65536,
        model_output_limit=32768,
    )
    return FourPassCaseRunner(
        pipeline_factory=pipeline_factory,
        store_factory=lambda case_dir: FileTagGraphStore(case_dir),
        config=FourPassIngestionConfig(resume=True, candidate_free_tag="system/no_memory_worthy_content"),
    )


def test_assistant_only_message_is_ingested_without_a_user_pass():
    temp_dir = Path(tempfile.mkdtemp())
    try:
        case = BenchmarkCase(
            "longmemeval", "assistant-only", "assistant-only",
            (
                BenchmarkInteraction(
                    interaction_id="s:role-v2:msg-0001",
                    source_id="s",
                    session_id="s",
                    user_text="",
                    assistant_text="Hello there.",
                    occurred_at=datetime(2026, 7, 21, 10, 0),
                    note_date=date(2026, 7, 21),
                    note_ordinal=1,
                ),
            ),
        )
        normalized = LONGMEMEVAL_PROFILE.to_ingestion_inputs(
            (case,), rendering_mode=None, artifact_name_for=lambda c: c.case_id,
        )[0]
        client = FakeRunner([
            '{"concepts": [], "non_memory_tags": [{"tag": "generic_encouragement", "evidence": "Hello there."}]}',
        ])
        result = _make_runner(client).ingest_case(
            normalized, output_dir=temp_dir / case.case_id,
        )
        assert result.processed_count == 1
        assert result.interactions[0].stage_status["user_concepts"] == "skip"
        assert len(client.calls) == 1
        assert "Hello there." in client.calls[0]["prompt"]
        note = next((temp_dir / case.case_id).glob("2026-07-21-001-*.md"))
        assert "### Assistant\nHello there." in note.read_text(encoding="utf-8")
    finally:
        shutil.rmtree(temp_dir)


def test_resumed_run_reconstructs_committed_turn_history_and_skips_it():
    """Replacement for test_e2e_ingestion.py::test_resume_and_partial_failure's
    core, previously-unique assertion: after turn 1 commits and turn 2 crashes
    mid-run, a resumed run must (a) make zero LLM calls for the
    already-committed turn 1, and (b) build turn 2's history context from
    turn 1's actual content, not from an empty/reset history."""
    temp_dir = Path(tempfile.mkdtemp())
    try:
        case = _make_case()
        normalized_case = LONGMEMEVAL_PROFILE.to_ingestion_inputs(
            (case,),
            rendering_mode=None,
            artifact_name_for=lambda c: c.case_id,
        )[0]
        case_dir = temp_dir / "case-lme-resume-001"

        # Run 1: turn 1 succeeds (extract + map), turn 2 crashes on its first call.
        run1_responses = [
            '{"concepts": [{"type": "fact", "category": "what", "content": "bought a concert ticket to see Phoebe Bridgers", "evidence": "bought a concert ticket to see Phoebe Bridgers"}]}',
            '{"concepts": [], "non_memory_tags": [{"tag": "generic_encouragement", "evidence": "Nice, when is the show?"}]}',
            '{"mappings": [{"candidate_id": "u1", "tag": "concert/ticket_purchase"}]}',
        ]
        client_run1 = FakeRunner(run1_responses, fail_on_idx=3)
        runner1 = _make_runner(client_run1)

        with pytest.raises(RuntimeError, match="Simulated LLM network crash"):
            runner1.ingest_case(normalized_case, output_dir=case_dir)

        turn1_notes = list(case_dir.glob("2026-07-21-001-*.md"))
        assert len(turn1_notes) == 1, "turn 1 must be committed to disk before the crash on turn 2"
        turn2_notes_before_resume = list(case_dir.glob("2026-07-22-001-*.md"))
        assert len(turn2_notes_before_resume) == 0, "turn 2 must not exist yet -- it crashed before committing"

        # Run 2: resume. Should skip turn 1 (no LLM calls) and resume at turn 2.
        run2_responses = [
            '{"concepts": [{"type": "fact", "category": "what", "content": "checking in for flight to LA", "evidence": "checking in for my flight to LA"}]}',
            '{"concepts": [], "non_memory_tags": [{"tag": "generic_encouragement", "evidence": "Safe travels!"}]}',
            '{"mappings": [{"candidate_id": "u1", "tag": "travel/flight_checkin"}]}',
        ]
        client_run2 = FakeRunner(run2_responses)
        runner2 = _make_runner(client_run2)

        result = runner2.ingest_case(normalized_case, output_dir=case_dir)

        assert result.processed_count == 2
        assert result.skipped_count == 1

        turn2_notes = list(case_dir.glob("2026-07-22-001-*.md"))
        assert len(turn2_notes) == 1

        # The critical property: turn 2's FIRST call must carry turn 1's
        # actual content in its history context, proving the resumed run
        # reconstructed history from the skipped (not re-processed) turn
        # rather than starting turn 2 with empty/"None" history.
        first_prompt = client_run2.calls[0]["prompt"]
        assert "bought a concert ticket to see Phoebe Bridgers" in first_prompt, (
            "resumed turn's history context must contain the committed prior "
            "turn's content -- it did not, so history reconstruction across "
            "a resume boundary is broken for this benchmark/profile"
        )
    finally:
        shutil.rmtree(temp_dir)
