import unittest
from pathlib import Path
from datetime import date

import json
from src.benchmarks.atant import AtantAdapter, parse_atant_offset, slug
from src.benchmarks.contracts import RetrievedNote, BenchmarkQuery, RelevanceAnnotation
from src.benchmarks.registry import register_adapter, get_adapter, clear_registry, available_adapters

def _load_raw_stories(path: Path, split: str | None = None):
    stories = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                if split is None or item.get("split") == split:
                    stories.append(item)
    return stories

class TestAtantAdapterParity(unittest.TestCase):
    def setUp(self):
        self.repo_root = Path(__file__).resolve().parent.parent.parent.parent
        self.fixture_path = self.repo_root / "tests/fixtures/benchmarks/atant/minimal.jsonl"
        self.adapter = AtantAdapter()

    def test_adapter_to_legacy_parity(self):
        # 33. Parity comparison of case parsing
        legacy_stories = _load_raw_stories(self.fixture_path, split=None)
        canonical_cases = self.adapter.load_cases(self.fixture_path, split=None)

        self.assertEqual(len(canonical_cases), len(legacy_stories))

        for case, story in zip(canonical_cases, legacy_stories):
            self.assertEqual(case.case_id, str(story["story_id"]))
            self.assertEqual(case.metadata["story_name"], story["story_name"])
            self.assertEqual(case.metadata["split"], story["split"])
            self.assertEqual(case.metadata["stress_category"], story["category"])

            # output name slug parity
            legacy_slug_name = f"{story['story_id']:03d}_{slug(story['story_name'])}"
            adapter_slug_name = self.adapter.output_case_name(case)
            self.assertEqual(adapter_slug_name, legacy_slug_name)

            # Batches processing parity (filtering user input empty turns)
            legacy_batches = [b for b in story["batches"] if (b.get("user_input") or "").strip()]
            self.assertEqual(len(case.interactions), len(legacy_batches))

            for inter, batch in zip(case.interactions, legacy_batches):
                self.assertEqual(inter.user_text, batch["user_input"].strip())
                self.assertEqual(inter.assistant_text, "")

    def test_legacy_filename_parity(self):
        # 34. expected prefixes parity check
        canonical_cases = self.adapter.load_cases(self.fixture_path, split="core")
        self.assertEqual(len(canonical_cases), 1)
        case = canonical_cases[0]

        from src.benchmarks.note_identity import format_note_prefix
        
        # Turn 1: Monday 9:00 AM -> date 2026-01-05, ordinal 1 -> prefix 2026-01-05-001-
        inter1 = case.interactions[0]
        self.assertEqual(
            format_note_prefix(inter1.note_date, inter1.note_ordinal),
            "2026-01-05-001-"
        )

        # Turn 2 (corresponds to third batch, Week 2 Tuesday -> date 2026-01-13, ordinal 1 -> prefix 2026-01-13-001-)
        inter2 = case.interactions[1]
        self.assertEqual(
            format_note_prefix(inter2.note_date, inter2.note_ordinal),
            "2026-01-13-001-"
        )

    def test_relevance_parity(self):
        # 35. Relevance matching parity check
        legacy_stories = _load_raw_stories(self.fixture_path, split="core")
        story = legacy_stories[0]
        question = story["questions"][0] # expect contains 'chess'

        query = BenchmarkQuery(
            benchmark="atant",
            query_id=question["question_id"],
            case_id=str(story["story_id"]),
            question=question["question"],
            gold_answer=question["expected_contains"][0],
            relevance=RelevanceAnnotation(expected_substrings=tuple(question["expected_contains"]))
        )

        note_match = RetrievedNote(
            filename="1.md", path=Path("1.md"), rank=1, score=0.9,
            text="I played some chess today."
        )
        note_miss = RetrievedNote(
            filename="2.md", path=Path("2.md"), rank=2, score=0.8,
            text="I played checkers."
        )

        self.assertTrue(self.adapter.is_relevant(query, note_match))
        self.assertFalse(self.adapter.is_relevant(query, note_miss))

    def test_registry_integration(self):
        # 36. Registry integration checks
        clear_registry()
        
        from src.benchmarks.longmemeval import LongMemEvalAdapter
        
        register_adapter(self.adapter)
        register_adapter(LongMemEvalAdapter())

        self.assertEqual(available_adapters(), ("atant", "longmemeval"))
        clear_registry()
