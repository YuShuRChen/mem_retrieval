import unittest
import sys
import subprocess
from pathlib import Path


class TestPublicAPI(unittest.TestCase):
    def test_evaluations_benchmarking_exports(self):
        from src.evaluations import benchmarking
        expected = {
            "BenchmarkAdapter",
            "BenchmarkCase",
            "BenchmarkInteraction",
            "BenchmarkQuery",
            "RelevanceAnnotation",
            "RetrievedNote",
            "BenchmarkIngestionRunner",
            "BenchmarkEvaluationRunner",
            "InteractionRenderer",
            "DefaultInteractionRenderer",
            "CaseRunSummary",
        }
        self.assertEqual(set(benchmarking.__all__), expected)

    def test_evaluations_benchmarks_exports(self):
        from src.evaluations import benchmarks
        expected = {
            "LongMemEvalAdapter",
            "AtantAdapter",
            "LocomoAdapter",
        }
        self.assertEqual(set(benchmarks.__all__), expected)

    def test_evaluations_retrievers_exports(self):
        from src.evaluations import retrievers
        expected = {
            "TagGraphRetriever",
            "AdaptiveGraphRetriever",
            "OpenClawRetriever",
            "CallableRetriever",
        }
        self.assertEqual(set(retrievers.__all__), expected)

    def test_no_side_effects_on_import(self):
        # Run a subprocess that imports the modules and returns immediately.
        # It must complete cleanly with exit code 0, without requiring API keys, datasets, or DB connection.
        cmd = [
            sys.executable,
            "-c",
            "import src.evaluations.benchmarking; import src.evaluations.benchmarks; import src.evaluations.retrievers; print('OK')"
        ]
        
        repo_root = Path(__file__).resolve().parent.parent.parent
        res = subprocess.run(
            cmd,
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True
        )
        self.assertEqual(res.stdout.strip(), "OK")
