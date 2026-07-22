import unittest
import ast
from pathlib import Path
from src.evaluations.benchmarking.runtime_contracts import (
    CaseRunSummary,
    LegacyCaseRunSummary,
    canonicalize_case_run_summary
)


class TestRuntimeContracts(unittest.TestCase):
    def test_canonical_construction_and_defaults(self):
        summary = CaseRunSummary(
            total_cases=10,
            succeeded_cases=8,
            failed_cases=2,
            skipped_interactions=3,
            processed_interactions=15,
            metrics={"foo": "bar"}
        )
        self.assertEqual(summary.total_cases, 10)
        self.assertEqual(summary.succeeded_cases, 8)
        self.assertEqual(summary.failed_cases, 2)
        self.assertEqual(summary.skipped_interactions, 3)
        self.assertEqual(summary.processed_interactions, 15)
        self.assertEqual(summary.metrics["foo"], "bar")

    def test_metric_default_isolation(self):
        # Verify metrics dict isolation
        summary1 = CaseRunSummary(10, 8, 2, 3, 15)
        summary2 = CaseRunSummary(10, 8, 2, 3, 15)
        self.assertIsNot(summary1.metrics, summary2.metrics)

    def test_immutable_fields(self):
        summary = CaseRunSummary(10, 8, 2, 3, 15)
        with self.assertRaises(AttributeError):
            summary.total_cases = 11  # type: ignore

    def test_legacy_conversion(self):
        legacy = LegacyCaseRunSummary(
            processed_count=5,
            success_count=4,
            failed_count=1,
            skipped_interactions=2,
            processed_interactions=10
        )
        canonical = canonicalize_case_run_summary(legacy)
        self.assertEqual(canonical.total_cases, 5)
        self.assertEqual(canonical.succeeded_cases, 4)
        self.assertEqual(canonical.failed_cases, 1)
        self.assertEqual(canonical.skipped_interactions, 2)
        self.assertEqual(canonical.processed_interactions, 10)

    def test_unknown_structure_rejection(self):
        with self.assertRaises(TypeError):
            canonicalize_case_run_summary("not a legacy summary")  # type: ignore

    def test_ast_runtime_hasattr_check(self):
        # AST check proving runtime modules do not contain old summary-shape branches
        repo_root = Path(__file__).resolve().parent.parent.parent.parent
        runtime_files = [
            repo_root / "src/evaluations/locomo_runtime.py",
            repo_root / "src/evaluations/atant_runtime.py",
            repo_root / "src/evaluations/longmemeval_runtime.py",
            repo_root / "src/evaluations/atant_legacy_runtime.py",
            repo_root / "src/evaluations/ingestion_runtime.py",
        ]

        forbidden_attributes = {"successful", "success_count", "processed_count", "failed_count"}

        for p in runtime_files:
            if not p.exists():
                continue
            content = p.read_text(encoding="utf-8")
            tree = ast.parse(content, filename=str(p))

            for node in ast.walk(tree):
                # Search for: hasattr(obj, 'successful'), hasattr(obj, 'success_count'), etc.
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    if node.func.id in ("hasattr", "getattr"):
                        if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
                            attr_val = node.args[1].value
                            if attr_val in forbidden_attributes:
                                self.fail(
                                    f"Forbidden dynamic checking found in {p.name}: "
                                    f"{node.func.id} check for '{attr_val}'."
                                )
