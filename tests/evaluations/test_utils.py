import unittest
import sys
import tempfile
import shutil
import random
from pathlib import Path

# Ensure project root is in sys.path
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.benchmarks.longmemeval import (
    LongMemEvalAdapter,
    map_notes_to_sessions_canonical,
)


class TestEvalUtils(unittest.TestCase):
    def test_map_notes_to_sessions_with_benchmark_data(self):
        # 1. Load the real benchmark dataset, fall back to minimal fixture if missing
        dataset_path = _ROOT / "benchmark/longmemeval/longmemeval_s_cleaned.json"
        if not dataset_path.exists():
            dataset_path = _ROOT / "tests/fixtures/benchmarks/longmemeval/minimal.json"
        self.assertTrue(dataset_path.exists(), f"Dataset not found at {dataset_path}")
        
        cases = LongMemEvalAdapter().load_cases(dataset_path)
        self.assertTrue(len(cases) > 0, "No cases loaded from dataset")

        # 2. Pick a random selection of cases deterministically
        random.seed(42)
        selected_cases = random.sample(cases, min(5, len(cases)))

        for case in selected_cases:
            # Create a fresh temporary directory for each case
            temp_dir = Path(tempfile.mkdtemp())
            try:
                # 3. Simulate note generation matching the exact ingested prefix logic
                expected_mapping = {}

                for interaction in case.interactions:
                    prefix = (
                        f"{interaction.note_date.isoformat()}-"
                        f"{interaction.note_ordinal:03d}-"
                    )
                    filename = f"{prefix}mock_topic_hash.md"
                    expected_mapping[filename] = interaction.session_id
                    (temp_dir / filename).write_text(
                        "content",
                        encoding="utf-8",
                    )

                # Add ontology.md and ensure it's ignored
                (temp_dir / "ontology.md").write_text("ontology content", encoding="utf-8")

                # 4. Execute the mapping function
                mapping = map_notes_to_sessions_canonical(case, temp_dir)

                # 5. Assert the mapped result matches our simulation exactly
                self.assertEqual(mapping, expected_mapping)

            finally:
                # Clean up the temp directory
                shutil.rmtree(temp_dir)


if __name__ == "__main__":
    unittest.main()
