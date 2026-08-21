import unittest
import tempfile
import shutil
import json
from pathlib import Path

from src.llm.errors import LLMRateLimitError, LLMTimeoutError, LLMConnectionError
from src.evaluations.ingestion.retry import is_transient_exception
from src.evaluations.benchmarking.errors import (
    UnknownBenchmarkAdapterError,
    BenchmarkDataError,
    UnsupportedBenchmarkOperation,
)
from src.evaluations.benchmarking.registry import get_adapter
from src.evaluations.atant_runtime import validate_and_write_manifest
from src.methods.tag_graph.ingestion.circuit_breaker import StructuralFailureTracker, FatalRunError


class TestExceptionBoundaries(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_transient_provider_failures(self):
        # Verify transient errors classification
        self.assertTrue(is_transient_exception(LLMRateLimitError("rate limit exceeded")))
        self.assertTrue(is_transient_exception(LLMTimeoutError("timeout exceeded")))
        self.assertTrue(is_transient_exception(LLMConnectionError("connection error failed")))
        self.assertTrue(is_transient_exception(IOError("io failure connection error")))

    def test_semantic_failures_not_transient(self):
        # Semantic mapping/pruning validation errors are not transient
        self.assertFalse(is_transient_exception(TypeError("type check failed")))
        self.assertFalse(is_transient_exception(ValueError("invalid tag path format")))

    def test_rendering_failures_not_transient(self):
        # Rendering exceptions are code failures, not provider transient issues
        self.assertFalse(is_transient_exception(KeyError("missing prompt context key")))

    def test_manifest_mismatch_fails_before_llm(self):
        case_dir = self.temp_dir / "case-123"
        case_dir.mkdir()
        
        # Write dummy legacy manifest
        manifest_path = case_dir / "ingestion_manifest.json"
        manifest_path.write_text(json.dumps({"ingestion_mode": "legacy"}), encoding="utf-8")
        (case_dir / "dummy.md").write_text("dummy", encoding="utf-8")

        # Calling validation with "four-pass" and resume=True must raise ValueError immediately
        with self.assertRaises(ValueError) as ctx:
            validate_and_write_manifest(
                case_dir=case_dir,
                case_id="case-123",
                ingestion_mode="four-pass",
                prompt_hashes={"mapping": "h1"},
                resume=True,
                model_context_limit=65536,
                model_output_limit=32768,
            )
        self.assertIn("Resume rejected", str(ctx.exception))

    def test_unknown_benchmark_lists_available(self):
        # Trigger bootstrap adapter registration
        from src.evaluations.benchmark_bootstrap import register_builtin_adapters
        register_builtin_adapters()
        with self.assertRaises(UnknownBenchmarkAdapterError) as ctx:
            get_adapter("non_existent_benchmark")
        msg = str(ctx.exception)
        self.assertIn("atant", msg)
        self.assertIn("locomo", msg)
        self.assertIn("longmemeval", msg)

    def test_fatal_breaker_remains_fatal(self):
        tracker = StructuralFailureTracker(failure_limit=3)
        # Trip it
        for _ in range(2):
            tracker.record_structural_failure("concepts")
        self.assertFalse(tracker.is_fatal)
        
        with self.assertRaises(FatalRunError):
            tracker.record_structural_failure("concepts")
        self.assertTrue(tracker.is_fatal)
