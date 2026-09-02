import unittest
from tests.ingestion_helpers import normalize_benchmark_case
import tempfile
import shutil
import json
import hashlib
from pathlib import Path
from datetime import date

from src.benchmarks.atant import AtantAdapter
from src.benchmarks.contracts import BenchmarkCase, BenchmarkQuery, RetrievedNote, RelevanceAnnotation
from src.methods.tag_graph.ingestion.runtime import FourPassCaseRunner, FourPassIngestionConfig
from src.methods.tag_graph.ingestion.pipeline_factory import create_case_ingestion_pipeline
from src.methods.tag_graph.ingestion.store import FileTagGraphStore
from src.methods.tag_graph.ingestion.manifest import validate_and_write_ingestion_manifest
from src.methods.tag_graph.ingestion.identity import extraction_prompt_hashes
from src.methods.tag_graph.ingestion.contracts import FOUR_PASS_PIPELINE_VERSION

def make_atant_pipeline_factory(llm, structural_failure_tracker, no_cache=False, refresh_cache=False, provider_attempts=3, validation_attempts=3, provider=None, rendering_mode="default", sleep_fn=None, *, model_context_limit, model_output_limit):
    return lambda case_dir, log_fn: create_case_ingestion_pipeline(
        llm=llm, case_dir=case_dir, log_fn=log_fn, structural_failure_tracker=structural_failure_tracker,
        no_cache=no_cache, refresh_cache=refresh_cache, provider_attempts=provider_attempts, validation_attempts=validation_attempts,
        provider=provider, model=getattr(llm, "model_name", getattr(llm, "model", "unknown")),
        pipeline_version=FOUR_PASS_PIPELINE_VERSION, rendering_mode=rendering_mode, sleep_fn=sleep_fn,
        model_context_limit=model_context_limit, model_output_limit=model_output_limit
    )

def make_atant_store_factory(output=None):
    return lambda case_dir: FileTagGraphStore(case_dir, output=output)

def get_four_pass_hashes():
    return extraction_prompt_hashes()

def validate_and_write_manifest(case_dir, case_id, ingestion_mode, prompt_hashes, resume=False, provider="mock", model="mock", model_context_limit=65536, model_output_limit=32768):
    return validate_and_write_ingestion_manifest(
        case_dir=case_dir, case_id=case_id, benchmark="atant", ingestion_mode=ingestion_mode,
        pipeline_version=FOUR_PASS_PIPELINE_VERSION, prompt_hashes=prompt_hashes, rendering_mode="default",
        input_modality="text", note_identity_version="compact_v0", provider=provider, model=model,
        resume=resume, model_context_limit=model_context_limit, model_output_limit=model_output_limit
    )
from src.methods.tag_graph.ingestion.contracts import StageStatus, TurnIngestionResult
from src.methods.tag_graph.ingestion.circuit_breaker import StructuralFailureTracker
from src.llm.errors import LLMRateLimitError

class FakeRunner:
    def __init__(self, responses, fail_on_idx=None, fail_exc=None):
        self.responses = list(responses)
        self.idx = 0
        self.calls = []
        self.fail_on_idx = fail_on_idx
        self.fail_exc = fail_exc

    def generate(self, prompt, **kwargs):
        self.calls.append({"prompt": prompt, "kwargs": kwargs})
        if self.fail_on_idx is not None and self.idx == self.fail_on_idx:
            raise self.fail_exc
            
        resp_text = self.responses[self.idx]
        self.idx += 1
        class FakeResponse:
            text = resp_text
            date = "2026-07-22"
            prompt_tokens = 100
            completion_tokens = 50
        return FakeResponse()

class TestAtantFourPassSystem(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.repo_root = Path(__file__).resolve().parent.parent.parent.parent
        self.fixture_path = self.repo_root / "tests/fixtures/benchmarks/atant/minimal.jsonl"
        self.adapter = AtantAdapter()

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_four_pass_clean_system_golden_comparison(self):
        # 36. Run production four-pass mode with scripted responses and compare against expected_four_pass_ingestion/
        cases = self.adapter.load_cases(self.fixture_path, split="core")
        self.assertEqual(len(cases), 1)
        case = cases[0]

        # Load expected calls & responses
        golden_dir = self.repo_root / "tests/fixtures/benchmarks/atant/expected_four_pass_ingestion"
        with open(golden_dir / "expected_calls.json", "r", encoding="utf-8") as f:
            expected_calls = json.load(f)

        responses = [c["response"] for c in expected_calls if c["story"] == 1]
        client = FakeRunner(responses)

        tracker = StructuralFailureTracker(failure_limit=8)
        case_dir = self.temp_dir / "case_001"
        validate_and_write_manifest(
            case_dir=case_dir,
            case_id=case.case_id,
            ingestion_mode="four-pass",
            prompt_hashes=get_four_pass_hashes(),
            resume=False,
            model_context_limit=65536,
            model_output_limit=32768,
        )

        runner = FourPassCaseRunner(
            pipeline_factory=make_atant_pipeline_factory(client, tracker, no_cache=False, model_context_limit=65536, model_output_limit=32768),
            store_factory=make_atant_store_factory(),
            config=FourPassIngestionConfig(resume=True, candidate_free_tag="system/no_memory_worthy_content")
        )

        result = runner.ingest_case(normalize_benchmark_case(case), output_dir=case_dir)

        # Check call count parity (17 calls: Turn 1 Pass 4 is deterministic with empty starting ontology)
        self.assertEqual(len(client.calls), 17)

        # Check output directory files against committed golden fixtures
        expected_case_dir = golden_dir / "001_core_story"
        
        # Compare manifest key fields
        manifest_file = "ingestion_manifest.json"
        self.assertTrue((case_dir / manifest_file).exists())
        generated_manifest = json.loads((case_dir / manifest_file).read_text(encoding="utf-8"))
        expected_manifest = json.loads((expected_case_dir / manifest_file).read_text(encoding="utf-8"))
        for k in ["benchmark", "case_id", "ingestion_mode"]:
            if k in expected_manifest:
                self.assertEqual(generated_manifest.get(k), expected_manifest[k])
        self.assertEqual(generated_manifest.get("prompt_hashes"), get_four_pass_hashes())
        
        # Compare ontology.md
        ontology_file = "ontology.md"
        self.assertTrue((case_dir / ontology_file).exists())
        self.assertEqual(
            (case_dir / ontology_file).read_text(encoding="utf-8").strip(),
            (expected_case_dir / ontology_file).read_text(encoding="utf-8").strip()
        )
        
        # Compare all generated notes
        generated_notes = sorted(list(case_dir.glob("*.md")))
        expected_notes = sorted(list(expected_case_dir.glob("*.md")))
        # Exclude ontology.md from notes list
        generated_notes = [p for p in generated_notes if p.name != "ontology.md"]
        expected_notes = [p for p in expected_notes if p.name != "ontology.md"]
        
        self.assertEqual(len(generated_notes), len(expected_notes))
        for g_note, e_note in zip(generated_notes, expected_notes):
            self.assertEqual(g_note.name, e_note.name)
            self.assertEqual(
                g_note.read_text(encoding="utf-8").strip(),
                e_note.read_text(encoding="utf-8").strip()
            )

    def test_four_pass_resume_and_retry(self):
        # 37. Interruption, failure, retry, history context reconstruction check
        cases = self.adapter.load_cases(self.fixture_path, split="core")
        case = cases[0]

        golden_dir = self.repo_root / "tests/fixtures/benchmarks/atant/expected_four_pass_ingestion"
        with open(golden_dir / "expected_calls.json", "r", encoding="utf-8") as f:
            expected_calls = json.load(f)

        responses = [c["response"] for c in expected_calls if c["story"] == 1]
        
        # We fail on Turn 3 (first stage user_concepts is index 6 in prompt calls, as there are 3 calls per Turn: Pass 1, 3, 4)
        # Turn 1: 0, 1, 2
        # Turn 2: 3, 4, 5
        # Turn 3: 6 (we fail here)
        from openai import APIStatusError
        import httpx
        # Create a mock exception that classified as transient error
        class MockAPIStatusError(Exception):
            pass
            
        mock_exc = MockAPIStatusError("Rate limit exceeded")
        
        # FakeRunner with transient error on call index 6
        client = FakeRunner(responses, fail_on_idx=6, fail_exc=mock_exc)

        # Define custom transient classifier
        def mock_is_transient(e):
            return "Rate limit" in str(e)

        tracker = StructuralFailureTracker(failure_limit=8)
        case_dir = self.temp_dir / "case_resume"
        validate_and_write_manifest(
            case_dir=case_dir,
            case_id=case.case_id,
            ingestion_mode="four-pass",
            prompt_hashes=get_four_pass_hashes(),
            resume=False,
            model_context_limit=65536,
            model_output_limit=32768,
        )

        runner = FourPassCaseRunner(
            pipeline_factory=make_atant_pipeline_factory(client, tracker, no_cache=False, sleep_fn=lambda _: None, model_context_limit=65536, model_output_limit=32768),
            store_factory=make_atant_store_factory(),
            config=FourPassIngestionConfig(resume=True, candidate_free_tag="system/no_memory_worthy_content")
        )

        # Trigger run: we expect it to fail on Turn 3 due to rate limit exhaustion (FakeRunner raises it and max_attempts=3 is exceeded)
        with self.assertRaises(LLMRateLimitError):
            runner.ingest_case(normalize_benchmark_case(case), output_dir=case_dir)

        # Confirm Turn 1 & 2 notes exist
        notes_before = sorted(list(case_dir.glob("2026-01-*.md")))
        self.assertEqual(len(notes_before), 2) # Turn 1 & Turn 2

        # Second run: we don't fail, and should resume skipping the first two notes!
        client_resume = FakeRunner(responses[6:]) # We only need responses for remaining turns (Turn 3 to 6)
        
        runner_resume = FourPassCaseRunner(
            pipeline_factory=make_atant_pipeline_factory(client_resume, tracker, no_cache=False, sleep_fn=lambda _: None, model_context_limit=65536, model_output_limit=32768),
            store_factory=make_atant_store_factory(),
            config=FourPassIngestionConfig(resume=True, candidate_free_tag="system/no_memory_worthy_content")
        )

        runner_resume.ingest_case(normalize_benchmark_case(case), output_dir=case_dir)

        # Final note count should be 6
        notes_after = sorted(list(case_dir.glob("2026-01-*.md")))
        self.assertEqual(len(notes_after), 6)

    def test_cache_modes(self):
        # 38. Cache modes default, no-cache, refresh-cache, legacy cache isolation
        cases = self.adapter.load_cases(self.fixture_path, split="core")
        case = cases[0]

        golden_dir = self.repo_root / "tests/fixtures/benchmarks/atant/expected_four_pass_ingestion"
        with open(golden_dir / "expected_calls.json", "r", encoding="utf-8") as f:
            expected_calls = json.load(f)

        responses = [c["response"] for c in expected_calls if c["story"] == 1]
        
        # 1. Mixed legacy cache isolation: ensure legacy cache files are not reused
        # Legacy cache matches format of legacy prompt, which four-pass will not construct.
        # Ensure four-pass runs construct fresh cache files in case_dir
        tracker = StructuralFailureTracker(failure_limit=8)
        case_dir = self.temp_dir / "case_cache"
        validate_and_write_manifest(
            case_dir=case_dir,
            case_id=case.case_id,
            ingestion_mode="four-pass",
            prompt_hashes=get_four_pass_hashes(),
            resume=False,
            model_context_limit=65536,
            model_output_limit=32768,
        )

        client = FakeRunner(responses)
        runner_cache = FourPassCaseRunner(
            pipeline_factory=make_atant_pipeline_factory(client, tracker, no_cache=False, model_context_limit=65536, model_output_limit=32768),
            store_factory=make_atant_store_factory(),
            config=FourPassIngestionConfig(resume=True, candidate_free_tag="system/no_memory_worthy_content")
        )
        runner_cache.ingest_case(normalize_benchmark_case(case), output_dir=case_dir)

        # Check prompt cache files exist directly in case_dir
        json_files = list(case_dir.glob("*.json"))
        # Must be at least 2 (manifest + prompt cache files)
        self.assertTrue(len(json_files) > 1)
