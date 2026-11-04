import unittest
from datetime import date

from src.benchmarks.contracts import BenchmarkCase, BenchmarkInteraction
from src.evaluations.evaluation.note_index import build_note_source_index


class TestNoteIndex(unittest.TestCase):
    def test_single_interaction(self):
        case = BenchmarkCase(
            benchmark="longmemeval",
            case_id="case-1",
            display_name="Case 1",
            interactions=(
                BenchmarkInteraction(
                    interaction_id="i1",
                    source_id="session-a",
                    user_text="hi",
                    assistant_text="hello",
                    occurred_at=date(2023, 1, 1),  # datetime is needed, but we pass date just for test (or datetime)
                    note_date=date(2023, 1, 1),
                    session_id="session-a",
                    note_ordinal=None
                ),
            )
        )
        idx = build_note_source_index(case)
        self.assertEqual(len(idx.entries), 1)
        entry = idx.entries[0]
        self.assertEqual(entry.prefix, "2023-01-01-001-")
        self.assertEqual(entry.note_ordinal, 1)
        self.assertEqual(idx.resolve_filename("2023-01-01-001-test.md").interaction_id, "i1")

    def test_multiple_interactions_and_dates(self):
        case = BenchmarkCase(
            benchmark="longmemeval",
            case_id="case-1",
            display_name="Case 1",
            interactions=(
                BenchmarkInteraction(
                    interaction_id="i1",
                    source_id="session-a",
                    user_text="t1",
                    assistant_text="",
                    occurred_at=date(2023, 1, 1),
                    note_date=date(2023, 1, 1),
                    session_id="session-a",
                    note_ordinal=None
                ),
                BenchmarkInteraction(
                    interaction_id="i2",
                    source_id="session-a",
                    user_text="t2",
                    assistant_text="",
                    occurred_at=date(2023, 1, 1),
                    note_date=date(2023, 1, 1),
                    session_id="session-a",
                    note_ordinal=None
                ),
                BenchmarkInteraction(
                    interaction_id="i3",
                    source_id="session-b",
                    user_text="t3",
                    assistant_text="",
                    occurred_at=date(2023, 1, 2),
                    note_date=date(2023, 1, 2),
                    session_id="session-b",
                    note_ordinal=None
                ),
            )
        )
        idx = build_note_source_index(case)
        self.assertEqual(len(idx.entries), 3)
        self.assertEqual(idx.entries[0].prefix, "2023-01-01-001-")
        self.assertEqual(idx.entries[1].prefix, "2023-01-01-002-")
        self.assertEqual(idx.entries[2].prefix, "2023-01-02-001-")

    def test_explicit_ordinals_and_gaps(self):
        case = BenchmarkCase(
            benchmark="longmemeval",
            case_id="case-1",
            display_name="Case 1",
            interactions=(
                BenchmarkInteraction(
                    interaction_id="i1",
                    source_id="s1",
                    user_text="",
                    assistant_text="",
                    occurred_at=date(2023, 1, 1),
                    note_date=date(2023, 1, 1),
                    note_ordinal=5
                ),
                # Auto-resolves next one to 6
                BenchmarkInteraction(
                    interaction_id="i2",
                    source_id="s2",
                    user_text="",
                    assistant_text="",
                    occurred_at=date(2023, 1, 1),
                    note_date=date(2023, 1, 1),
                    note_ordinal=None
                ),
            )
        )
        idx = build_note_source_index(case)
        self.assertEqual(idx.entries[0].note_ordinal, 5)
        self.assertEqual(idx.entries[1].note_ordinal, 6)

    def test_repeated_session_source_ids_and_diagnostics(self):
        case = BenchmarkCase(
            benchmark="longmemeval",
            case_id="case-1",
            display_name="Case 1",
            interactions=(
                BenchmarkInteraction(
                    interaction_id="i1",
                    source_id="session-a",
                    user_text="",
                    assistant_text="",
                    occurred_at=date(2023, 1, 1),
                    note_date=date(2023, 1, 1),
                    session_id="session-a",
                ),
                # LongMemEval style: multiple prefixes map to same session ID
                BenchmarkInteraction(
                    interaction_id="i2",
                    source_id="session-a",
                    user_text="",
                    assistant_text="",
                    occurred_at=date(2023, 1, 1),
                    note_date=date(2023, 1, 1),
                    session_id="session-a",
                ),
            )
        )
        idx = build_note_source_index(case)
        self.assertEqual(idx.entries[0].source_id, "session-a")
        self.assertEqual(idx.entries[1].source_id, "session-a")

    def test_filename_exclusions_and_unknowns(self):
        case = BenchmarkCase(
            benchmark="longmemeval",
            case_id="case-1",
            display_name="Case 1",
            interactions=(
                BenchmarkInteraction(
                    interaction_id="i1",
                    source_id="s1",
                    user_text="",
                    assistant_text="",
                    occurred_at=date(2023, 1, 1),
                    note_date=date(2023, 1, 1),
                ),
            )
        )
        idx = build_note_source_index(case)
        # Excludes ontology.md, readme, hidden files, manifest
        self.assertIsNone(idx.resolve_filename("ontology.md"))
        self.assertIsNone(idx.resolve_filename("README.md"))
        self.assertIsNone(idx.resolve_filename("manifest.json"))
        self.assertIsNone(idx.resolve_filename(".hidden.md"))
        # Invalid format
        self.assertIsNone(idx.resolve_filename("2023-01-01-abc-test.md"))
        # Unknown prefix
        self.assertIsNone(idx.resolve_filename("2023-01-02-001-unknown.md"))
        # Valid prefix match
        self.assertEqual(idx.resolve_filename("2023-01-01-001-something.md").interaction_id, "i1")
        self.assertEqual(
            idx.resolve_filename("2023-01-01-001-manifesting-goals.md").interaction_id,
            "i1",
        )

    def test_prefix_collision(self):
        case = BenchmarkCase(
            benchmark="longmemeval",
            case_id="case-1",
            display_name="Case 1",
            interactions=(
                BenchmarkInteraction(
                    interaction_id="i1",
                    source_id="s1",
                    user_text="",
                    assistant_text="",
                    occurred_at=date(2023, 1, 1),
                    note_date=date(2023, 1, 1),
                    note_ordinal=1
                ),
                BenchmarkInteraction(
                    interaction_id="i2",
                    source_id="s2",
                    user_text="",
                    assistant_text="",
                    occurred_at=date(2023, 1, 1),
                    note_date=date(2023, 1, 1),
                    note_ordinal=1  # Collision!
                ),
            )
        )
        with self.assertRaises(ValueError) as ctx:
            build_note_source_index(case)
        msg = str(ctx.exception).lower()
        self.assertTrue("collision" in msg or "strictly greater than" in msg)

    def test_duplicate_interaction_id(self):
        case = BenchmarkCase(
            benchmark="longmemeval",
            case_id="case-1",
            display_name="Case 1",
            interactions=(
                BenchmarkInteraction(
                    interaction_id="i1",
                    source_id="s1",
                    user_text="",
                    assistant_text="",
                    occurred_at=date(2023, 1, 1),
                    note_date=date(2023, 1, 1),
                ),
                BenchmarkInteraction(
                    interaction_id="i1",  # Duplicate!
                    source_id="s2",
                    user_text="",
                    assistant_text="",
                    occurred_at=date(2023, 1, 2),
                    note_date=date(2023, 1, 2),
                ),
            )
        )
        with self.assertRaises(ValueError) as ctx:
            build_note_source_index(case)
        self.assertIn("duplicate", str(ctx.exception).lower())
