import unittest
from tests.ingestion_helpers import normalize_benchmark_case
import tempfile
import shutil
import json
import hashlib
from pathlib import Path
from datetime import date, datetime
from unittest.mock import MagicMock

from src.benchmarks.locomo import LocomoAdapter
from src.benchmarks.ingestion_profiles import LOCOMO_PROFILE
from src.benchmarks.contracts import BenchmarkCase, BenchmarkInteraction, RetrievedNote, RelevanceAnnotation
from src.methods.tag_graph.ingestion.runtime import FourPassCaseRunner, FourPassIngestionConfig
from src.methods.tag_graph.ingestion.pipeline_factory import create_case_ingestion_pipeline
from src.methods.tag_graph.ingestion.store import FileTagGraphStore
from src.methods.tag_graph.ingestion.manifest import validate_and_write_ingestion_manifest
from src.methods.tag_graph.ingestion.identity import extraction_prompt_hashes
from src.methods.tag_graph.ingestion.contracts import FOUR_PASS_PIPELINE_VERSION
from src.ingestion.progress import StandardIngestionProgressReporter

def make_locomo_pipeline_factory(llm, structural_failure_tracker, no_cache=False, refresh_cache=False, provider_attempts=3, validation_attempts=3, provider=None, rendering_mode="speaker_caption", sleep_fn=None, *, model_context_limit, model_output_limit):
    return lambda case_dir, log_fn: create_case_ingestion_pipeline(
        llm=llm, case_dir=case_dir, log_fn=log_fn, structural_failure_tracker=structural_failure_tracker,
        no_cache=no_cache, refresh_cache=refresh_cache, provider_attempts=provider_attempts, validation_attempts=validation_attempts,
        provider=provider, model=getattr(llm, "model_name", getattr(llm, "model", "unknown")),
        pipeline_version=FOUR_PASS_PIPELINE_VERSION, rendering_mode=rendering_mode, sleep_fn=sleep_fn,
        model_context_limit=model_context_limit, model_output_limit=model_output_limit
    )

def make_locomo_store_factory(output=None):
    return lambda case_dir: FileTagGraphStore(case_dir, output=output)

def get_locomo_four_pass_hashes():
    return extraction_prompt_hashes()

def validate_and_write_locomo_manifest(case_dir, case_id, rendering_mode="speaker_caption", resume=True, prompt_hashes=None, provider=None, model=None, *, model_context_limit, model_output_limit):
    return validate_and_write_ingestion_manifest(
        case_dir=case_dir, case_id=case_id, benchmark="locomo", ingestion_mode="four-pass",
        pipeline_version=FOUR_PASS_PIPELINE_VERSION, prompt_hashes=prompt_hashes or extraction_prompt_hashes(),
        rendering_mode=rendering_mode, input_modality="multimodal", note_identity_version="compact_v0",
        provider=provider, model=model, resume=resume, model_context_limit=model_context_limit,
        model_output_limit=model_output_limit
    )
from src.benchmarks.locomo_rendering import LocomoInteractionRenderer
from src.methods.tag_graph.ingestion.contracts import StageStatus, TurnIngestionResult
from src.methods.tag_graph.ingestion.circuit_breaker import StructuralFailureTracker
from src.llm.errors import LLMRateLimitError
from src.methods.tag_graph.ingestion.decision_audit import DecisionAuditError


class FakeRunner:
    def __init__(self, responses, fail_on_idx=None, fail_exc=None):
        self.responses = list(responses)
        self.idx = 0
        self.calls = []
        self.fail_on_idx = fail_on_idx
        self.fail_exc = fail_exc
        self.fail_count = 0
        self.model = "mock-model"

    def generate(self, prompt, **kwargs):
        self.calls.append({"prompt": prompt, "kwargs": kwargs})
        if self.fail_on_idx is not None and self.idx == self.fail_on_idx and self.fail_count < 1:
            self.fail_count += 1
            raise self.fail_exc
            
        resp_text = self.responses[self.idx]
        self.idx += 1
        class FakeResponse:
            text = resp_text
            date = "2026-07-22"
            prompt_tokens = 100
            completion_tokens = 50
        return FakeResponse()


class TestLocomoFourPassSystem(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.repo_root = Path(__file__).resolve().parent.parent.parent.parent
        self.fixture_path = self.repo_root / "tests/fixtures/benchmarks/locomo/minimal.json"
        self.adapter = LocomoAdapter()

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_progress_reporter_uses_hierarchical_dashboard_format(self):
        interactions = (
            BenchmarkInteraction(
                interaction_id="D1:1",
                source_id="D1:1",
                session_id="session_1",
                user_text="First",
                assistant_text="",
                occurred_at=datetime.now(),
                note_date=date.today(),
                note_ordinal=1,
            ),
            BenchmarkInteraction(
                interaction_id="D1:2",
                source_id="D1:2",
                session_id="session_1",
                user_text="Second",
                assistant_text="",
                occurred_at=datetime.now(),
                note_date=date.today(),
                note_ordinal=2,
            ),
            BenchmarkInteraction(
                interaction_id="D2:1",
                source_id="D2:1",
                session_id="session_2",
                user_text="Third",
                assistant_text="",
                occurred_at=datetime.now(),
                note_date=date.today(),
                note_ordinal=3,
            ),
        )
        case = BenchmarkCase(
            "locomo",
            "conv-26",
            "conv-26",
            interactions,
        )
        output = MagicMock()
        normalized_case = LOCOMO_PROFILE.to_ingestion_inputs(
            (case,),
            rendering_mode="speaker_caption",
            artifact_name_for=lambda _case: "conv-26",
        )[0]
        reporter = StandardIngestionProgressReporter(
            case_idx=1,
            total_cases=10,
            worker_id=0,
            log_fn=lambda _message: None,
            output=output,
            case=normalized_case,
        )

        reporter.case_started(normalized_case)
        reporter.turn_started(normalized_case, normalized_case.turns[1], 1, 3)
        output.worker_status.assert_called_with(0, "[1/10] Case conv-26 - Interaction 2/3")

    def test_four_pass_clean_system_golden_comparison(self):
        # 1. Load cases
        cases = self.adapter.load_cases(self.fixture_path)
        self.assertEqual(len(cases), 1)
        case = cases[0]

        # 2. Load expected calls & responses
        golden_dir = self.repo_root / "tests/fixtures/benchmarks/locomo/expected_four_pass_ingestion"
        with open(golden_dir / "expected_calls.json", "r", encoding="utf-8") as f:
            expected_calls = json.load(f)

        responses = [c["response"] for c in expected_calls]
        client = FakeRunner(responses)

        from src.ingestion.runtime import run_ingestion
        from src.ingestion.contracts import IngestionRunConfig
        from src.methods.tag_graph.ingestion.method import FourPassIngestionMethod
        from src.methods.tag_graph.ingestion.settings import FourPassIngestionSettings
        from src.ingestion.contracts import CacheMode
        from src.ingestion.output import NullIngestionOutput
        from src.ingestion.deferred_runtime import DeferredRetryConfig

        normalized_cases = LOCOMO_PROFILE.to_ingestion_inputs(
            (case,),
            rendering_mode="speaker_caption",
            artifact_name_for=self.adapter.output_case_name,
        )
        settings = FourPassIngestionSettings(
            provider="mock",
            model="gpt-4o",
            cache_mode=CacheMode.DISABLED,
            provider_attempts=3,
            validation_attempts=3,
            model_context_limit=65536,
            model_output_limit=32768,
            source_identity={
                "rendering_mode": "speaker_caption",
                "input_modality": "caption-augmented-text",
                "note_identity_version": LOCOMO_PROFILE.source_normalization_version,
            },
        )
        context = IngestionRunConfig(
            source="locomo",
            cases=normalized_cases,
            output_root=self.temp_dir,
            workers_per_slot=1,
            total_workers=1,
            authentication_slot_count=1,
            case_attempts=3,
            create_worker_client=lambda _worker_id: client,
            output=NullIngestionOutput(),
            retry_failed_cases_until_complete=False,
            deferred_retry_config=DeferredRetryConfig(),
        )
        run_ingestion(context, method=FourPassIngestionMethod(settings=settings))

        # 3. Check call count parity against the fixture, and that every
        # recorded golden response was actually consumed (no leftover,
        # never-reached entries left unaccounted for).
        self.assertEqual(len(client.calls), len(expected_calls))
        self.assertEqual(client.idx, len(client.responses))



        # 4. Check output directory files against committed golden fixtures
        case_dir = self.temp_dir / "000_conv-30"
        expected_case_dir = golden_dir / "conv-30"

        # Compare manifest key fields
        manifest_file = "ingestion_manifest.json"
        self.assertTrue((case_dir / manifest_file).exists())
        generated_manifest = json.loads((case_dir / manifest_file).read_text(encoding="utf-8"))
        expected_manifest = json.loads((expected_case_dir / manifest_file).read_text(encoding="utf-8"))
        for k in ["benchmark", "case_id", "ingestion_mode"]:
            if k in expected_manifest:
                self.assertEqual(generated_manifest.get(k), expected_manifest[k])
        self.assertEqual(generated_manifest.get("prompt_hashes"), extraction_prompt_hashes())

        # Compare ontology
        self.assertTrue((case_dir / "ontology.md").exists())
        self.assertEqual(
            (case_dir / "ontology.md").read_text(encoding="utf-8").strip(),
            (expected_case_dir / "ontology.md").read_text(encoding="utf-8").strip()
        )

        # Compare notes
        for note_file in case_dir.glob("*.md"):
            if note_file.name == "ontology.md":
                continue
            expected_note = expected_case_dir / note_file.name
            self.assertTrue(expected_note.exists(), f"Missing golden note: {note_file.name}")
            self.assertEqual(
                note_file.read_text(encoding="utf-8").strip(),
                expected_note.read_text(encoding="utf-8").strip()
            )

    def test_four_pass_clean_system_golden_per_call_prompt_parity(self):
        """Restores exact per-call prompt parity (owner-mandated, item 5):
        len(client.calls) == N alone can hide a prompt-content regression
        that a golden hash comparison would catch. Compares every actual
        call's exact prompt string AND its sha256[:16] hash against the
        recorded golden fixture, using the same
        hashlib.sha256(call["prompt"].encode("utf-8")).hexdigest()[:16]
        pattern the pre-reorg test used. Does not replace or remove the
        existing call-count assertion in test_four_pass_clean_system_golden_comparison.
        """
        cases = self.adapter.load_cases(self.fixture_path)
        case = cases[0]

        golden_dir = self.repo_root / "tests/fixtures/benchmarks/locomo/expected_four_pass_ingestion"
        with open(golden_dir / "expected_calls.json", "r", encoding="utf-8") as f:
            expected_calls = json.load(f)

        responses = [c["response"] for c in expected_calls]
        client = FakeRunner(responses)

        from src.ingestion.runtime import run_ingestion
        from src.ingestion.contracts import IngestionRunConfig
        from src.methods.tag_graph.ingestion.method import FourPassIngestionMethod
        from src.methods.tag_graph.ingestion.settings import FourPassIngestionSettings
        from src.ingestion.contracts import CacheMode
        from src.ingestion.output import NullIngestionOutput
        from src.ingestion.deferred_runtime import DeferredRetryConfig

        normalized_cases = LOCOMO_PROFILE.to_ingestion_inputs(
            (case,),
            rendering_mode="speaker_caption",
            artifact_name_for=self.adapter.output_case_name,
        )
        settings = FourPassIngestionSettings(
            provider="mock",
            model="gpt-4o",
            cache_mode=CacheMode.DISABLED,
            provider_attempts=3,
            validation_attempts=3,
            model_context_limit=65536,
            model_output_limit=32768,
            source_identity={
                "rendering_mode": "speaker_caption",
                "input_modality": "caption-augmented-text",
                "note_identity_version": LOCOMO_PROFILE.source_normalization_version,
            },
        )
        context = IngestionRunConfig(
            source="locomo",
            cases=normalized_cases,
            output_root=self.temp_dir,
            workers_per_slot=1,
            total_workers=1,
            authentication_slot_count=1,
            case_attempts=3,
            create_worker_client=lambda _worker_id: client,
            output=NullIngestionOutput(),
            retry_failed_cases_until_complete=False,
            deferred_retry_config=DeferredRetryConfig(),
        )
        run_ingestion(context, method=FourPassIngestionMethod(settings=settings))

        mismatches = []
        for i, actual_call in enumerate(client.calls):
            if i >= len(expected_calls):
                mismatches.append(f"call[{i}]: no golden entry recorded (actual call has no counterpart)")
                continue
            expected = expected_calls[i]
            actual_prompt = actual_call["prompt"]
            actual_hash = hashlib.sha256(actual_prompt.encode("utf-8")).hexdigest()[:16]
            if actual_prompt != expected["prompt"]:
                mismatches.append(
                    f"call[{i}]: prompt text differs "
                    f"(expected hash {expected['hash']}, actual hash {actual_hash})"
                )
            elif actual_hash != expected["hash"]:
                mismatches.append(
                    f"call[{i}]: prompt text matches but hash differs "
                    f"(expected {expected['hash']}, actual {actual_hash}) -- hash function or encoding drifted"
                )

        if mismatches:
            self.fail(
                f"{len(mismatches)} of {len(client.calls)} calls mismatched the golden fixture:\n"
                + "\n".join(mismatches)
            )

    def test_resume_skip_behavior(self):
        cases = self.adapter.load_cases(self.fixture_path)
        case = cases[0]

        golden_dir = self.repo_root / "tests/fixtures/benchmarks/locomo/expected_four_pass_ingestion"
        with open(golden_dir / "expected_calls.json", "r", encoding="utf-8") as f:
            expected_calls = json.load(f)

        responses = [c["response"] for c in expected_calls]
        client = FakeRunner(responses)

        tracker = StructuralFailureTracker(failure_limit=8)
        case_dir = self.temp_dir / "conv-30"
        case_dir.mkdir()

        # Copy existing notes and manifest to simulate resume condition
        expected_case_dir = golden_dir / "conv-30"
        for f in expected_case_dir.glob("*"):
            shutil.copy(f, case_dir / f.name)

        # Populate valid matching audit sidecars for existing notes
        from src.benchmarks.note_identity import format_note_prefix, resolve_note_ordinal
        audit_dir = case_dir / ".ingestion_audit"
        audit_dir.mkdir(parents=True, exist_ok=True)
        day_counters = {}
        for interaction in case.interactions:
            ordinal = resolve_note_ordinal(interaction, day_counters)
            prefix = format_note_prefix(interaction.note_date, ordinal)
            h = hashlib.sha256(interaction.interaction_id.encode("utf-8")).hexdigest()
            audit_data = {
                "schema_version": "canonical_reuse_audit_v1",
                "pipeline_version": FOUR_PASS_PIPELINE_VERSION,
                "benchmark": case.benchmark,
                "case_id": case.case_id,
                "interaction_id": interaction.interaction_id,
                "note_prefix": prefix,
                "memory_worthy": True,
                "stage_status": {
                    "user_concepts": "LIVE",
                    "assistant_concepts": "LIVE",
                    "mapping": "LIVE",
                    "pruning": "LIVE",
                },
                "metrics": {
                    "mapping": {
                        "proposed": 2,
                        "retained": 2,
                        "discarded": 0,
                        "expected_candidates": 2,
                        "lost_candidates": 0,
                        "lost_candidate_ids": [],
                        "canonical_root_rewrites": 0,
                    },
                    "pruning": {
                        "proposed": 2,
                        "retained": 2,
                        "discarded": 0,
                        "proposed_tags": 2,
                        "resolution_groups": 1,
                        "deterministic_groups": 0,
                        "model_resolved_groups": 1,
                        "final_tags": 1,
                        "merged": 1,
                        "reused_existing": 1,
                        "created_new": 0,
                        "resolution_decisions": [
                            {
                                "group_key": "8f8c0b6f9c5d36b2e6a779f46c05e11d25b8a5c1044751b2c501f11788f22f94",
                                "candidate_ids": ["u1", "u2"],
                                "proposed_tags": ["activity/pottery_calming"],
                                "existing_alternatives": ["activity/pottery_relaxing"],
                                "model_checked": True,
                                "outcome": "reuse_existing",
                                "final_tag": "activity/pottery_relaxing",
                                "reason": "Both describe pottery.",
                            }
                        ],
                    },
                },
            }
            canonical_bytes = json.dumps(
                audit_data,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8") + b"\n"
            (audit_dir / f"{h}.json").write_bytes(canonical_bytes)

        renderer = LocomoInteractionRenderer(mode="speaker_caption")
        runner = FourPassCaseRunner(
            pipeline_factory=make_locomo_pipeline_factory(client, tracker, no_cache=True, model_context_limit=65536, model_output_limit=32768),
            store_factory=make_locomo_store_factory(),
            config=FourPassIngestionConfig(resume=True, candidate_free_tag="system/no_memory_worthy_content")
        )

        # Re-run: should skip all 7 interactions because notes and sidecars already exist
        result = runner.ingest_case(
            normalize_benchmark_case(case, renderer=renderer),
            output_dir=case_dir,
        )
        self.assertEqual(result.processed_count, 7)
        self.assertEqual(result.skipped_count, 7)
        self.assertEqual(len(client.calls), 0)  # No LLM requests made

    def test_resume_fails_closed_when_sidecar_missing(self):
        cases = self.adapter.load_cases(self.fixture_path)
        case = cases[0]

        golden_dir = self.repo_root / "tests/fixtures/benchmarks/locomo/expected_four_pass_ingestion"
        case_dir = self.temp_dir / "conv-30-missing-sidecar"
        case_dir.mkdir()

        # Copy existing notes only without sidecars
        expected_case_dir = golden_dir / "conv-30"
        orig_notes_bytes = {}
        for f in expected_case_dir.glob("*.md"):
            dest_f = case_dir / f.name
            shutil.copy(f, dest_f)
            orig_notes_bytes[f.name] = dest_f.read_bytes()

        client = FakeRunner([])
        tracker = StructuralFailureTracker(failure_limit=8)
        renderer = LocomoInteractionRenderer(mode="speaker_caption")
        runner = FourPassCaseRunner(
            pipeline_factory=make_locomo_pipeline_factory(client, tracker, no_cache=True, model_context_limit=65536, model_output_limit=32768),
            store_factory=make_locomo_store_factory(),
            config=FourPassIngestionConfig(resume=True),
        )

        with self.assertRaises(DecisionAuditError):
            runner.ingest_case(
                normalize_benchmark_case(case, renderer=renderer),
                output_dir=case_dir,
            )

        # Assert zero LLM calls
        self.assertEqual(len(client.calls), 0)
        # Assert notes remain byte-identical
        for name, orig_bytes in orig_notes_bytes.items():
            self.assertEqual((case_dir / name).read_bytes(), orig_bytes)
        # Assert no audit directory or sidecar was created
        self.assertFalse((case_dir / ".ingestion_audit").exists())

    def test_validation_error_and_rate_limit_retry(self):
        # Validation failure then success, and Rate Limit error recovery
        cases = self.adapter.load_cases(self.fixture_path)
        case = cases[0]

        # For Turn 1, Pass 1:
        # 1st call: validation failure (empty concepts)
        # 2nd call: rate limit error
        # 3rd call: success
        responses = [
            '{"concepts": []}',  # Try 1: Invalid coverage/empty
            '{"concepts": [{"type": "entity", "category": "who", "content": "Gina", "evidence": "Gina"}, {"type": "entity", "category": "who", "content": "Jon", "evidence": "Jon"}]}', # Try 2 (throws on index 1, retries and succeeds)
            '{"mappings": [{"candidate_id": "u1", "tag": "people/gina"}, {"candidate_id": "u2", "tag": "people/jon"}]}',
        ]
        
        # Turn 2..7 mock responses (stubbed)
        for _ in range(6):
            responses.extend([
                '{"concepts": [{"type": "entity", "category": "who", "content": "Jon", "evidence": "Jon"}]}',
                '{"mappings": [{"candidate_id": "u1", "tag": "people/jon"}]}',
            ])

        client = FakeRunner(responses, fail_on_idx=1, fail_exc=LLMRateLimitError("rate limit exceeded"))
        tracker = StructuralFailureTracker(failure_limit=8)
        case_dir = self.temp_dir / "conv-30"
        case_dir.mkdir()

        renderer = LocomoInteractionRenderer(mode="speaker_caption")
        runner = FourPassCaseRunner(
            pipeline_factory=make_locomo_pipeline_factory(client, tracker, no_cache=True, model_context_limit=65536, model_output_limit=32768),
            store_factory=make_locomo_store_factory(),
            config=FourPassIngestionConfig(resume=True, candidate_free_tag="system/no_memory_worthy_content")
        )

        result = runner.ingest_case(
            normalize_benchmark_case(case, renderer=renderer),
            output_dir=case_dir,
        )
        self.assertEqual(result.processed_count, 7)

    def test_retrieval_evaluation_runner_metrics(self):
        # 42. Compare retrieval evaluation output on the generated directory with the legacy baseline
        from src.evaluations.evaluation.runner import BenchmarkEvaluationRunner
        
        cases = self.adapter.load_cases(self.fixture_path)
        queries = self.adapter.load_queries(self.fixture_path)
        self.assertEqual(len(queries), 2)

        # Copy expected notes to temp dir to run evaluation on them
        golden_dir = self.repo_root / "tests/fixtures/benchmarks/locomo/expected_four_pass_ingestion"
        case_dir = self.temp_dir / "conv-30"
        case_dir.mkdir()
        for f in (golden_dir / "conv-30").glob("*"):
            shutil.copy(f, case_dir / f.name)

        # Mock retriever factory returning Gina note for Gina destress query
        class FakeRetriever:
            def search(self, query_text, depth=None):
                # Return Gina turn 5 note for destress
                if "Gina" in query_text or "destress" in query_text:
                    p = case_dir / "2023-01-20-005-dancing-stress_relief-d4163b.md"
                    return [RetrievedNote(filename=p.name, path=p, rank=1, score=1.0, text="")]
                # Return Jon banker turn 2 note for banking query
                p = case_dir / "2023-01-20-002-banker-start-440205.md"
                return [RetrievedNote(filename=p.name, path=p, rank=1, score=1.0, text="")]

        def ret_factory(case_dir):
            return FakeRetriever()

        from src.evaluations.evaluation.runner import EvaluationConfig
        config = EvaluationConfig(
            retrieval_depth=5,
            result_limit=None,
            metric_cutoffs=(1, 3, 5),
            deduplicate_by_source_id=False,
            answer_context_limit=5
        )

        eval_runner = BenchmarkEvaluationRunner(
            adapter=self.adapter,
            retriever_factory=ret_factory,
            answer_generator=None,
            answer_scorer=None,
            config=config
        )

        res = eval_runner.evaluate_case(case=cases[0], queries=queries, case_dir=case_dir)
        self.assertEqual(res.case_id, "conv-30")
        self.assertEqual(len(res.queries), 2)

        # Query 1: banker query. Evidence: ["D1:2"]. FakeRetriever returned D1:2 at rank 1. Recall@1 should be 1.0!
        q1 = res.queries[0]
        self.assertEqual(q1.recall_at[1], 1.0)

        # Query 2: destress query. Evidence: ["D1:7", "D1:6"]. FakeRetriever returned D1:7 at rank 1. Recall@1 should be 0.5 (1/2 matched)!
        q2 = res.queries[1]
        self.assertEqual(q2.recall_at[1], 0.5)
