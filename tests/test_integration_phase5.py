"""Phase 5 sanity: notes.py output flows into GraphEngine and retrieve().

Locks the integration seam between filesystem loading and the graph engine
before phase 6 wires this into main.py.
"""

import tempfile
import unittest
from pathlib import Path

from graph import GraphEngine
from notes import load_notes
from retrieval import retrieve


ONTOLOGY_MD = (
    "- #what\n"
    "  - #what/secret\n"
    "  - #what/code\n"
    "  - #what/animal\n"
    "  - #what/pet\n"
)


class TestPhase5Integration(unittest.TestCase):
    def test_load_then_build_then_retrieve_secret_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            notes_dir = Path(tmp)
            (notes_dir / "2026-04-28-pets.md").write_text(
                "#what/animal #what/pet\n\nThe user has a pangolin called Mochi."
            )
            (notes_dir / "2026-04-27-codes.md").write_text(
                "#what/secret #what/code\n\nSecret code: BANANA-CAKE-99."
            )

            engine = GraphEngine()
            engine.build(load_notes(notes_dir), ONTOLOGY_MD)

            hits = retrieve(engine.kg, "what is my secret code?", engine.ontology, k=3)
            paths = [h.path for h in hits]
            self.assertIn("2026-04-27-codes.md", paths)

    def test_animal_query_finds_pets_note(self):
        with tempfile.TemporaryDirectory() as tmp:
            notes_dir = Path(tmp)
            (notes_dir / "2026-04-28-pets.md").write_text(
                "#what/animal #what/pet\n\nThe user has a pangolin called Mochi."
            )
            (notes_dir / "2026-04-27-codes.md").write_text(
                "#what/secret #what/code\n\nSecret code: BANANA-CAKE-99."
            )

            engine = GraphEngine()
            engine.build(load_notes(notes_dir), ONTOLOGY_MD)

            hits = retrieve(engine.kg, "what animal does the user have?", engine.ontology, k=3)
            paths = [h.path for h in hits]
            self.assertIn("2026-04-28-pets.md", paths)


if __name__ == "__main__":
    unittest.main()
