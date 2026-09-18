import unittest
import tempfile
import shutil
from pathlib import Path
from datetime import date

from src.methods.tag_graph.ingestion.store import FileTagGraphStore
from src.methods.tag_graph.ingestion.runtime_protocols import TagGraphStore
from src.methods.tag_graph.graph import TagGraph

class TestTagGraphStore(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.case_dir = self.temp_dir / "case-store-test"
        self.case_dir.mkdir()

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_store_interface_and_creation(self):
        store = FileTagGraphStore(self.case_dir)
        self.assertTrue(isinstance(store, TagGraphStore))
        self.assertEqual(store.current_tags(), [])
        
        # Test existing ontology refresh
        # Write an ontology file to case directory manually
        (self.case_dir / "ontology.md").write_text("- topic\n    - hobby\n", encoding="utf-8")
        
        # Instantiate store again
        store2 = FileTagGraphStore(self.case_dir)
        # Should populate ontology from disk
        self.assertEqual(store2.current_tags(), ["topic", "topic/hobby"])

    def test_remember_turn_and_path_resolution(self):
        store = FileTagGraphStore(self.case_dir)
        
        conversation_text = "### User\nHello\n\n---\n\n### Assistant\nHi"
        response_json = '{"who": [], "what": ["topic/hobby"], "when": [], "where": [], "why": [], "extra": [], "summary": ""}'
        note_date = date(2026, 7, 21)
        
        # Call remember_turn which wraps tg.remember
        note_path = store.remember_turn(
            conversation_text=conversation_text,
            response_json=response_json,
            note_date=note_date
        )
        
        # Verify path returned
        self.assertIsNotNone(note_path)
        self.assertTrue(note_path.exists())
        self.assertEqual(note_path.parent, self.case_dir)
        self.assertTrue(note_path.name.startswith("2026-07-21-001-"))
        
        # Verify note contents
        content = note_path.read_text(encoding="utf-8")
        self.assertIn("Hello", content)
        self.assertIn("Hi", content)
        
        # Verify current tags updated in store
        self.assertEqual(store.current_tags(), ["topic", "topic/hobby"])

        # A fresh store must resolve every emitted tag from the persisted
        # ontology, not only from the in-memory graph that wrote the note.
        reloaded = FileTagGraphStore(self.case_dir)
        self.assertIn("topic/hobby", reloaded.current_tags())
