import tempfile
import unittest
from pathlib import Path

from notes import load_notes


class TestLoadNotes(unittest.TestCase):
    def test_parses_5w_tags_and_date(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "2026-04-28-meeting.md").write_text(
                "#who/alice #what/meeting #where/office\n\nDiscussion about Q2."
            )
            notes = load_notes(tmp_path)
            self.assertEqual(len(notes), 1)
            self.assertEqual(notes[0].path, "2026-04-28-meeting.md")
            # 5W tags are canonicalized on load -> #cat/Title_Case
            self.assertEqual(
                set(notes[0].tags),
                {"#who/Alice", "#what/Meeting", "#where/Office"},
            )
            self.assertIsNotNone(notes[0].date)
            self.assertEqual(notes[0].date.isoformat(), "2026-04-28")

    def test_skips_non_md(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "ignore.txt").write_text("not markdown")
            (tmp_path / "ignore.pdf").write_bytes(b"%PDF-")
            self.assertEqual(load_notes(tmp_path), [])

    def test_missing_dir_returns_empty(self):
        self.assertEqual(load_notes(Path("/nonexistent-graph-memory-dir")), [])

    def test_filename_without_date_keeps_note_with_none_date(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "no-date.md").write_text("#what/note\nbody")
            notes = load_notes(tmp_path)
            self.assertEqual(len(notes), 1)
            self.assertIsNone(notes[0].date)

    def test_sorted_by_filename(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "2026-04-28-b.md").write_text("#what/b")
            (tmp_path / "2026-04-27-a.md").write_text("#what/a")
            paths = [n.path for n in load_notes(tmp_path)]
            self.assertEqual(paths, ["2026-04-27-a.md", "2026-04-28-b.md"])


if __name__ == "__main__":
    unittest.main()
