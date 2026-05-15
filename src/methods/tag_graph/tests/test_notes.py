import unittest
from src.methods.tag_graph.notes import *


class TestNotes(unittest.TestCase):
    def test_parse_note_with_roles(self):
        raw = {
            "path": "2026-05-12-test.md",
            "content": "#who:person/michael #where:company/apple #meeting\n\nBody content"
        }
        note = parse_note(raw)
        # Check that we capture (role, entity) tuples
        self.assertIn(("who", "person/michael"), note.tags)
        self.assertIn(("where", "company/apple"), note.tags)
        self.assertIn(("extra", "meeting"), note.tags)

    def test_parse_note_invalid_date(self):
        raw = {"path": "invalid-date.md", "content": "#tag:entity\n\nbody"}
        with self.assertRaisesRegex(ValueError, "invalid date format"):
            parse_note(raw)


if __name__ == "__main__":
    unittest.main()
