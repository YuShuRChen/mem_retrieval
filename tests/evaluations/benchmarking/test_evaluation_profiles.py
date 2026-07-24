import unittest
import ast
from pathlib import Path

from src.evaluations.benchmarking.evaluation_profiles import (
    BenchmarkEvaluationProfile,
    EvaluationProfile,
    longmemeval_evaluation_profile,
    atant_evaluation_profile,
    locomo_evaluation_profile,
)
from src.evaluations.evaluation.runner import EvaluationConfig


class TestEvaluationProfiles(unittest.TestCase):
    def test_deprecated_profile_alias_is_direct(self):
        self.assertIs(BenchmarkEvaluationProfile, EvaluationProfile)

    def test_configurations(self):
        # 1. LongMemEval profile configuration
        lme = longmemeval_evaluation_profile()
        self.assertEqual(lme.benchmark, "longmemeval")
        self.assertEqual(lme.retrieval_depth, 40)
        self.assertTrue(lme.deduplicate_by_source_id)
        self.assertEqual(lme.metric_cutoffs, (1, 3, 5))
        self.assertIn("question_category", lme.output_columns)

        # 2. ATANT profile configuration
        atant = atant_evaluation_profile()
        self.assertEqual(atant.benchmark, "atant")
        self.assertFalse(atant.deduplicate_by_source_id)

        # 3. LoCoMo profile configuration
        locomo = locomo_evaluation_profile()
        self.assertEqual(locomo.benchmark, "locomo")
        self.assertFalse(locomo.deduplicate_by_source_id)

    def test_conversion_to_config(self):
        lme = longmemeval_evaluation_profile()
        config = lme.to_evaluation_config()
        self.assertTrue(isinstance(config, EvaluationConfig))
        self.assertEqual(config.retrieval_depth, 40)
        self.assertTrue(config.deduplicate_by_source_id)

    def test_dependency_boundaries(self):
        # Ensure profiles file has no concrete retriever imports or model names
        target_file = Path(__file__).resolve().parent.parent.parent.parent / "src/evaluations/benchmarking/evaluation_profiles.py"
        with open(target_file, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read())

        forbidden = (
            "src.evaluations.evaluation.retrievers",
            "src.methods.tag_graph",
            "src.methods.adaptive_graph",
            "src.methods.openclaw",
        )

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name, forbidden)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    self.assertNotIn(node.module, forbidden)
