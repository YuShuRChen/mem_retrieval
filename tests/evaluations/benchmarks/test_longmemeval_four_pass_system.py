"""Provider-free LongMemEval golden four-pass test, following the LoCoMo/ATANT
four-pass-system naming convention. Exercises the current generic engine
(FourPassCaseRunner via run_ingestion) against the existing multi-session
fixtures under tests/fixtures/benchmarks/longmemeval/expected_ingestion/.

Honest status (verified, not assumed): this fixture set has the SAME
staleness as the LoCoMo golden fixture investigated separately -- the
recorded expected_calls.json assumes Pass 4 needs a real LLM call for every
multi-candidate turn, but the current (and HEAD) engine resolves Pass 4
deterministically for this fixture's candidates, so fewer real calls happen
than golden entries exist. This test proves that precisely rather than
hiding it behind a weaker assertion. It also cannot compare manifest or
.ingestion_audit sidecar content against this fixture set: the per-case JSON
files here are OLD raw-response-cache entries ({"text", "date",
"prompt_tokens", "completion_tokens"}), not decision-audit sidecars or a
recorded ingestion_manifest.json -- this fixture set predates that
persistence contract entirely. No manifest/audit fixture exists to compare
against, so that property is not exercised here; see the owner-facing report
for this gap.
"""

import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from src.benchmarks.longmemeval import LongMemEvalAdapter
from src.benchmarks.ingestion_profiles import LONGMEMEVAL_PROFILE
from src.ingestion.contracts import CacheMode, IngestionRunConfig
from src.ingestion.deferred_runtime import DeferredRetryConfig
from src.ingestion.output import NullIngestionOutput
from src.ingestion.runtime import run_ingestion
from src.methods.tag_graph.ingestion.method import FourPassIngestionMethod
from src.methods.tag_graph.ingestion.settings import FourPassIngestionSettings


class _FakeResponse:
    def __init__(self, text):
        self.text = text
        self.date = "2026-07-22"
        self.prompt_tokens = 100
        self.completion_tokens = 50


class FakeRunner:
    def __init__(self, responses):
        self.responses = list(responses)
        self.idx = 0
        self.calls = []
        self.model = "mock-model"

    def generate(self, prompt, **kwargs):
        self.calls.append({"prompt": prompt, "kwargs": kwargs})
        resp_text = self.responses[self.idx]
        self.idx += 1
        return _FakeResponse(resp_text)


class TestLongMemEvalFourPassSystem(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.repo_root = Path(__file__).resolve().parent.parent.parent.parent
        self.fixture_path = self.repo_root / "tests/fixtures/benchmarks/longmemeval/minimal.json"
        self.golden_dir = self.repo_root / "tests/fixtures/benchmarks/longmemeval/expected_ingestion"
        self.adapter = LongMemEvalAdapter()

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_case_lme_001_is_genuinely_multi_session(self):
        """Confirms this fixture models real multi-session structure (owner's
        first requirement) before relying on it for anything else."""
        cases = self.adapter.load_cases(self.fixture_path)
        case = next(c for c in cases if c.case_id == "case-lme-001")
        session_ids = {i.session_id for i in case.interactions}
        self.assertGreaterEqual(
            len(session_ids), 2,
            "case-lme-001 must span multiple sessions for this to be a genuine multi-session test",
        )

    def test_case_lme_001_exact_call_order_and_hash_parity(self):
        """Restores real per-call prompt/hash parity (no call-count shortcut).

        Honest expectation: this is RED today, for the same reason as the
        LoCoMo golden fixture -- expected_calls.json over-counts calls
        because it assumes Pass 4 needs an LLM call every multi-candidate
        turn, but the engine resolves it deterministically here. Verified by
        running this exact scenario: 14 real calls vs. 15 golden entries.
        """
        cases = self.adapter.load_cases(self.fixture_path)
        case = next(c for c in cases if c.case_id == "case-lme-001")

        with open(self.golden_dir / "expected_calls.json", "r", encoding="utf-8") as f:
            expected_calls_all = json.load(f)
        expected_calls = [c for c in expected_calls_all if c["case"] == "case-lme-001"]
        responses = [c["response"] for c in expected_calls]
        client = FakeRunner(responses)

        normalized_cases = LONGMEMEVAL_PROFILE.to_ingestion_inputs(
            (case,), rendering_mode=None, artifact_name_for=lambda c: c.case_id,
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
                "rendering_mode": "default",
                "input_modality": "text",
                "note_identity_version": LONGMEMEVAL_PROFILE.source_normalization_version,
            },
        )
        context = IngestionRunConfig(
            source="longmemeval",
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

        self.assertEqual(
            len(client.calls), len(expected_calls),
            f"call count mismatch: {len(client.calls)} real calls vs "
            f"{len(expected_calls)} golden entries -- see module docstring",
        )
        for i, (actual_call, expected) in enumerate(zip(client.calls, expected_calls)):
            actual_hash = hashlib.sha256(actual_call["prompt"].encode("utf-8")).hexdigest()[:16]
            self.assertEqual(
                actual_call["prompt"], expected["prompt"],
                f"call[{i}] prompt text differs (expected hash {expected['hash']}, actual {actual_hash})",
            )
            self.assertEqual(actual_hash, expected["hash"], f"call[{i}] hash differs")

    def test_manifest_and_audit_sidecar_fixtures_do_not_exist_for_this_benchmark(self):
        """Documents, precisely, a real fixture-support gap rather than
        skipping it silently: unlike LoCoMo's fixture (which has
        ingestion_manifest.json + case dir contents matching the current
        engine's V2+ persistence contract), this LongMemEval fixture set has
        no manifest fixture and no .ingestion_audit/ sidecar fixtures at
        all -- only old raw-response-cache JSON files predating that
        contract. There is nothing to compare the current engine's
        manifest/sidecar output against for this benchmark."""
        case_dir = self.golden_dir / "case-lme-001"
        self.assertFalse(
            (case_dir / "ingestion_manifest.json").exists(),
            "if this ever starts existing, the manifest-comparison property "
            "requested for this test can finally be implemented for real",
        )
        self.assertFalse((case_dir / ".ingestion_audit").exists())
        cache_shaped_jsons = [
            p for p in case_dir.glob("*.json")
            if set(json.loads(p.read_text(encoding="utf-8")).keys()) == {"text", "date", "prompt_tokens", "completion_tokens"}
        ]
        self.assertGreater(
            len(cache_shaped_jsons), 0,
            "expected the per-case JSON files here to be old raw-response "
            "cache entries, not decision-audit sidecars",
        )
