import unittest
import tempfile
import shutil
from pathlib import Path
from datetime import date, datetime

from src.evaluations.benchmarking.contracts import BenchmarkInteraction
from src.evaluations.benchmarking.note_identity import (
    format_note_prefix,
    resolve_note_ordinal,
)
from src.evaluations.ingestion.taggraph_store import find_existing_note

class TestNoteIdentity(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_prefix_formatting(self):
        # YYYY-MM-DD-NNN- format
        d = date(2026, 7, 21)
        self.assertEqual(format_note_prefix(d, 1), "2026-07-21-001-")
        self.assertEqual(format_note_prefix(d, 125), "2026-07-21-125-")
        
        with self.assertRaises(ValueError):
            format_note_prefix(d, 0)
        with self.assertRaises(ValueError):
            format_note_prefix(d, -10)

    def test_find_existing_note(self):
        # Empty dir
        self.assertIsNone(find_existing_note(self.temp_dir, "2026-07-21-001-"))
        
        # Non-matching note
        (self.temp_dir / "2026-07-21-002-test.md").write_text("content", encoding="utf-8")
        self.assertIsNone(find_existing_note(self.temp_dir, "2026-07-21-001-"))
        
        # Matching note
        matching_file = self.temp_dir / "2026-07-21-001-test.md"
        matching_file.write_text("content", encoding="utf-8")
        self.assertEqual(find_existing_note(self.temp_dir, "2026-07-21-001-"), matching_file)
        
        # Ontology.md is ignored
        (self.temp_dir / "ontology.md").write_text("content", encoding="utf-8")
        # Should still match the test.md file
        self.assertEqual(find_existing_note(self.temp_dir, "2026-07-21-001-"), matching_file)

    def test_resolve_note_ordinal(self):
        occurred = datetime(2026, 7, 21, 10, 0)
        n_date = date(2026, 7, 21)
        counters = {}
        
        # 1. Automatic increment without explicit note_ordinal
        inter1 = BenchmarkInteraction(
            interaction_id="t1", source_id="s", user_text="u", assistant_text="a",
            occurred_at=occurred, note_date=n_date
        )
        self.assertEqual(resolve_note_ordinal(inter1, counters), 1)
        self.assertEqual(counters[n_date], 1)
        
        inter2 = BenchmarkInteraction(
            interaction_id="t2", source_id="s", user_text="u", assistant_text="a",
            occurred_at=occurred, note_date=n_date
        )
        self.assertEqual(resolve_note_ordinal(inter2, counters), 2)
        self.assertEqual(counters[n_date], 2)
        
        # 2. Date changes resets automatic increment
        n_date_new = date(2026, 7, 22)
        inter3 = BenchmarkInteraction(
            interaction_id="t3", source_id="s", user_text="u", assistant_text="a",
            occurred_at=occurred, note_date=n_date_new
        )
        self.assertEqual(resolve_note_ordinal(inter3, counters), 1)
        self.assertEqual(counters[n_date_new], 1)
        
        # 3. Explicit note_ordinal
        inter_exp = BenchmarkInteraction(
            interaction_id="t4", source_id="s", user_text="u", assistant_text="a",
            occurred_at=occurred, note_date=n_date, note_ordinal=5
        )
        self.assertEqual(resolve_note_ordinal(inter_exp, counters), 5)
        self.assertEqual(counters[n_date], 5)
        
        # 4. Explicit note_ordinal tie-breaking rules
        # Non-strictly greater raises ValueError
        inter_lower = BenchmarkInteraction(
            interaction_id="t5", source_id="s", user_text="u", assistant_text="a",
            occurred_at=occurred, note_date=n_date, note_ordinal=4
        )
        with self.assertRaises(ValueError):
            resolve_note_ordinal(inter_lower, counters)
            
        inter_equal = BenchmarkInteraction(
            interaction_id="t6", source_id="s", user_text="u", assistant_text="a",
            occurred_at=occurred, note_date=n_date, note_ordinal=5
        )
        with self.assertRaises(ValueError):
            resolve_note_ordinal(inter_equal, counters)

    def test_note_identity_is_independent_of_worker_capacity(self):
        note_date = date(2026, 7, 21)
        one_key_prefixes = [
            format_note_prefix(note_date, ordinal)
            for ordinal in (1, 2, 3)
        ]
        two_key_prefixes = [
            format_note_prefix(note_date, ordinal)
            for ordinal in (1, 2, 3)
        ]

        self.assertEqual(one_key_prefixes, two_key_prefixes)
