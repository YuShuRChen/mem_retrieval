import unittest
import sys
from pathlib import Path
from datetime import date
# Ensure project root is in sys.path
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.methods.tag_graph.notes import parse_note

class TestNotes(unittest.TestCase):
    def test_parse_note_with_roles(self):
        raw = {
            "path": "2026-05-12-test.md",
            "content": "#who:person/michael #where:company/apple #what:n/a #when:n/a #why:n/a #meeting\n\nBody content"
        }
        note = parse_note(raw)
        # Check that we capture (role, entity) tuples
        self.assertIn(("who", "person/michael"), note.tags)
        self.assertIn(("where", "company/apple"), note.tags)
        self.assertIn(("extra", "meeting"), note.tags)

    def test_strict_validation(self):
        # Missing 'why' category
        raw = {
            "path": "2026-05-12-test.md",
            "content": "#who:me #what:test #when:now #where:here\n\nbody"
        }
        with self.assertRaisesRegex(ValueError, "No why tags"):
            parse_note(raw)

    def test_content_extraction(self):
        content = "#who:me #what:test #when:now #where:here #why:duty\n\nLine 1\nLine 2\n\nLine 3"
        raw = {"path": "2026-05-12-test.md", "content": content}
        note = parse_note(raw)
        
        # Should preserve multi-line structure and skip header
        self.assertEqual(note.content, "Line 1\nLine 2\n\nLine 3")

    def test_formatting_roundtrip(self):
        from src.methods.tag_graph.models import FiveWs, NA
        from src.methods.tag_graph.notes import to_note, to_filename
        
        tags = [("who", "me"), ("what", "coding"), ("when", NA), ("where", NA), ("why", NA)]
        fws = FiveWs(who=["me"], what=["coding"], when=[NA], where=[NA], why=[NA])
        
        # Test to_note
        formatted = to_note(tags, "Hello World")
        self.assertTrue(formatted.startswith("#who:me #what:coding"))
        self.assertIn("Hello World", formatted)
        
        # Test to_filename
        fname = to_filename(date(2026, 5, 20), fws)
        self.assertTrue(fname.startswith("2026-05-20-"))
        self.assertTrue(fname.endswith(".md"))
        self.assertIn("coding", fname)

    def test_parse_note_invalid_date(self):
        raw = {"path": "invalid-date.md", "content": "#who:me #what:test #when:now #where:here #why:duty\n\nbody"}
        with self.assertRaisesRegex(ValueError, "invalid date format"):
            parse_note(raw)


if __name__ == "__main__":
    unittest.main()
