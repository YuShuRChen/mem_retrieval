import unittest
from pathlib import Path
from datetime import date, timedelta
from src.evaluations.benchmarks.atant import parse_atant_offset, _BASE
from src.evaluations.atant_legacy_runtime import load_stories

class TestBaselineAtant(unittest.TestCase):
    def setUp(self):
        self.fixture_path = Path(__file__).resolve().parent.parent.parent / "fixtures/benchmarks/atant/minimal.jsonl"

    def test_jsonl_loading_and_split_filtering(self):
        # Load all stories
        all_stories = load_stories(self.fixture_path, split=None)
        self.assertEqual(len(all_stories), 2)
        self.assertEqual(all_stories[0]["story_id"], 1)
        self.assertEqual(all_stories[0]["story_name"], "Core Story")
        self.assertEqual(all_stories[1]["story_id"], 2)
        self.assertEqual(all_stories[1]["story_name"], "Stress Story")

        # Load Core split only
        core_stories = load_stories(self.fixture_path, split="core")
        self.assertEqual(len(core_stories), 1)
        self.assertEqual(core_stories[0]["story_name"], "Core Story")

        # Load Stress split only
        stress_stories = load_stories(self.fixture_path, split="stress")
        self.assertEqual(len(stress_stories), 1)
        self.assertEqual(stress_stories[0]["story_name"], "Stress Story")

    def test_date_synthesis_and_monotonicity_nondecreasing(self):
        stories = load_stories(self.fixture_path, split="core")
        story = stories[0]
        batches = story["batches"]

        expected_offsets = [
            ("Monday 9:00 AM", 0),  # monday offset 0
            ("Monday 2:00 PM", 0),  # monday offset 0
            ("Week 2 Tuesday 10:00 AM", 8), # week 1 offset 7 + tuesday offset 1 = 8
            ("second week Wednesday 11:00 AM", 9), # second week offset 7 + wednesday offset 2 = 9
            ("Day 4", 3), # day 4 parses to 3
            ("next Friday 8:00 PM", 11), # next offset 7 + friday offset 4 = 11
            ("an unknown or unsupported relative-time string", None) # fails to parse
        ]

        # 1. Verify individual parsing offsets
        for t_str, expected in expected_offsets:
            self.assertEqual(parse_atant_offset(t_str), expected)

        # 2. Verify absolute date synthesis monotonic nondecreasing clamp logic verbatim from atant_to_taggraph.py
        last_off = 0
        synthesized_dates = []
        for b in batches:
            batch_time = b.get("time")
            off = parse_atant_offset(batch_time)
            
            if off is None:
                off = last_off
            off = max(off, last_off)
            last_off = off
            file_date = _BASE + timedelta(days=off)
            synthesized_dates.append(file_date.isoformat())

        # Expected synthesized dates sequence:
        # Batch 1 (Monday 9:00 AM) -> off=0 -> 2026-01-05
        # Batch 2 (Monday 2:00 PM) -> off=0 -> 2026-01-05 (Note: user_input is empty, but date synthesis runs)
        # Batch 3 (Week 2 Tuesday) -> off=8 -> 2026-01-13
        # Batch 4 (second week Wed) -> off=9 -> 2026-01-14
        # Batch 5 (Day 4) -> off=3 -> max(3, 9) -> 9 -> 2026-01-14 (retains previous date!)
        # Batch 6 (next Friday) -> off=11 -> 2026-01-16
        # Batch 7 (unknown) -> off=None -> off=11 -> 2026-01-16 (retains previous date!)
        self.assertEqual(synthesized_dates, [
            "2026-01-05",
            "2026-01-05",
            "2026-01-13",
            "2026-01-14",
            "2026-01-14",
            "2026-01-16",
            "2026-01-16"
        ])

    def test_query_and_substring_extraction(self):
        stories = load_stories(self.fixture_path, split="core")
        story = stories[0]
        questions = story["questions"]

        self.assertEqual(len(questions), 2)
        self.assertEqual(questions[0]["question_id"], "1_q1")
        self.assertEqual(questions[0]["question"], "What hobby did I start?")
        self.assertEqual(questions[0]["expected_contains"], ["chess"])

        self.assertEqual(questions[1]["question_id"], "1_q2")
        self.assertEqual(questions[1]["question"], "Who did I play chess with?")
        self.assertEqual(questions[1]["expected_contains"], ["Bob"])
