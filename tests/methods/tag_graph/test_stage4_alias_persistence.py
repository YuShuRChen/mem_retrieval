"""Unit tests for Stage 4 persistence of ontology aliases through TagGraph.remember()."""

import tempfile
import unittest
from datetime import date
from pathlib import Path

from src.methods.tag_graph.graph import TagGraph


class TestStage4AliasPersistence(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.storage_dir = Path(self.temp_dir.name)
        self.backend = TagGraph(str(self.storage_dir))

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_1_new_canonical_and_alias_persisted(self):
        fields = {
            "prompt": "Visited AutoCare Plus.",
            "response": '{"who": "organization/autocare_plus", "summary": "Visited AutoCare Plus."}',
            "file_date": date(2026, 1, 10),
            "aliases": {
                "organization/autocare_plus": ["AutoCare Plus"]
            },
        }
        self.backend.remember(fields)

        aliases = self.backend.engine.ontology.get_aliases("organization/autocare_plus")
        self.assertEqual(aliases, ["AutoCare Plus"])
        self.assertEqual(
            self.backend.engine.ontology.resolve("AutoCare Plus"),
            ["organization/autocare_plus"],
        )

    def test_2_existing_canonical_new_alias(self):
        fields1 = {
            "prompt": "Visited shop.",
            "response": '{"who": "organization/autocare_plus", "summary": "Visited shop."}',
            "file_date": date(2026, 1, 10),
        }
        self.backend.remember(fields1)
        self.assertEqual(self.backend.engine.ontology.get_aliases("organization/autocare_plus"), [])

        fields2 = {
            "prompt": "Called Auto Care Plus.",
            "response": '{"who": "organization/autocare_plus", "summary": "Called Auto Care Plus."}',
            "file_date": date(2026, 1, 11),
            "aliases": {
                "organization/autocare_plus": ["Auto Care Plus"]
            },
        }
        self.backend.remember(fields2)

        aliases = self.backend.engine.ontology.get_aliases("organization/autocare_plus")
        self.assertEqual(aliases, ["Auto Care Plus"])

    def test_3_idempotent_repeated_ingestion(self):
        fields = {
            "prompt": "Visited AutoCare Plus.",
            "response": '{"who": "organization/autocare_plus", "summary": "Visited AutoCare Plus."}',
            "file_date": date(2026, 1, 10),
            "aliases": {
                "organization/autocare_plus": ["AutoCare Plus"]
            },
        }
        self.backend.remember(fields)
        onto_md_1 = (self.storage_dir / "ontology.md").read_text()

        # Call remember again with same alias
        fields2 = {
            "prompt": "Visited AutoCare Plus again.",
            "response": '{"who": "organization/autocare_plus", "summary": "Visited AutoCare Plus again."}',
            "file_date": date(2026, 1, 11),
            "aliases": {
                "organization/autocare_plus": ["AutoCare Plus"]
            },
        }
        self.backend.remember(fields2)
        onto_md_2 = (self.storage_dir / "ontology.md").read_text()

        self.assertEqual(onto_md_1, onto_md_2)

    def test_4_note_remains_canonical_only(self):
        fields = {
            "prompt": "Visited AutoCare Plus.",
            "response": '{"who": "organization/autocare_plus", "summary": "Visited AutoCare Plus."}',
            "file_date": date(2026, 1, 10),
            "aliases": {
                "organization/autocare_plus": ["AutoCare Plus"]
            },
        }
        self.backend.remember(fields)

        note_files = [p for p in self.storage_dir.glob("*.md") if p.name != "ontology.md"]
        self.assertEqual(len(note_files), 1)

        note_content = note_files[0].read_text()
        self.assertIn("#who:organization/autocare_plus", note_content)
        self.assertNotIn("#who:AutoCare Plus", note_content)

    def test_5_alias_only_ontology_mutation_persisted(self):
        # Initial canonical tag
        fields1 = {
            "prompt": "Initial turn.",
            "response": '{"who": "organization/autocare_plus", "summary": "Initial turn."}',
            "file_date": date(2026, 1, 10),
        }
        self.backend.remember(fields1)
        onto1 = (self.storage_dir / "ontology.md").read_text()

        # Turn adding alias only
        fields2 = {
            "prompt": "Second turn.",
            "response": '{"who": "organization/autocare_plus", "summary": "Second turn."}',
            "file_date": date(2026, 1, 11),
            "aliases": {
                "organization/autocare_plus": ["AutoCare Plus"]
            },
        }
        self.backend.remember(fields2)
        onto2 = (self.storage_dir / "ontology.md").read_text()

        self.assertNotEqual(onto1, onto2)
        self.assertIn("- @alias AutoCare Plus", onto2)

    def test_6_invalid_target_rejected(self):
        fields = {
            "prompt": "Turn with invalid alias target.",
            "response": '{"who": "organization/autocare_plus", "summary": "Turn with invalid alias target."}',
            "file_date": date(2026, 1, 10),
            "aliases": {
                "organization/nonexistent_target": ["Some Name"]
            },
        }
        with self.assertRaises(ValueError):
            self.backend.remember(fields)

    def test_7_ambiguous_alias(self):
        fields1 = {
            "prompt": "Bought an Apple laptop.",
            "response": '{"who": "company/apple", "summary": "Bought an Apple laptop."}',
            "file_date": date(2026, 1, 10),
            "aliases": {
                "company/apple": ["Apple"]
            },
        }
        self.backend.remember(fields1)

        fields2 = {
            "prompt": "Ate an apple.",
            "response": '{"what": "fruit/apple", "summary": "Ate an apple."}',
            "file_date": date(2026, 1, 11),
            "aliases": {
                "fruit/apple": ["Apple"]
            },
        }
        self.backend.remember(fields2)

        resolved = set(self.backend.engine.ontology.resolve_alias("Apple"))
        self.assertEqual(resolved, {"company/apple", "fruit/apple"})

    def test_8_parse_reload_from_disk(self):
        fields = {
            "prompt": "Visited AutoCare Plus.",
            "response": '{"who": "organization/autocare_plus", "summary": "Visited AutoCare Plus."}',
            "file_date": date(2026, 1, 10),
            "aliases": {
                "organization/autocare_plus": ["AutoCare Plus"]
            },
        }
        self.backend.remember(fields)

        # Reload backend from disk
        backend2 = TagGraph(str(self.storage_dir))
        backend2._refresh_engine()
        self.assertEqual(
            backend2.engine.ontology.resolve("AutoCare Plus"),
            ["organization/autocare_plus"],
        )

    def test_9_retrieval_remains_unchanged(self):
        fields1 = {
            "prompt": "Visited workshop.",
            "response": '{"what": "event/workshop", "summary": "Visited workshop."}',
            "file_date": date(2026, 1, 10),
        }
        self.backend.remember(fields1)

        hits_before = self.backend.query("workshop")

        # Adding an alias to an existing tag does not change retrieval scores/results
        self.backend.engine.ontology.add_alias("event/workshop", "Training Workshop")
        self.backend._write_note("ontology.md", self.backend.engine.ontology.to_markdown())
        self.backend._dirty = True

        hits_after = self.backend.query("workshop")

        self.assertEqual(
            [h["content"] for h in hits_before],
            [h["content"] for h in hits_after],
        )

    def test_stage_4_completion_criterion(self):
        fields = {
            "prompt": "Visited AutoCare Plus.",
            "response": '{"who": "organization/autocare_plus", "summary": "Visited AutoCare Plus."}',
            "file_date": date(2026, 1, 10),
            "aliases": {
                "organization/autocare_plus": ["AutoCare Plus"]
            },
        }
        self.backend.remember(fields)

        self.assertEqual(
            self.backend.engine.ontology.resolve("AutoCare Plus"),
            ["organization/autocare_plus"],
        )

        # Reload from disk
        backend2 = TagGraph(str(self.storage_dir))
        backend2._refresh_engine()

        self.assertEqual(
            backend2.engine.ontology.resolve("AutoCare Plus"),
            ["organization/autocare_plus"],
        )

        note_files = [p for p in self.storage_dir.glob("*.md") if p.name != "ontology.md"]
        note_header = note_files[0].read_text().split("\n\n")[0]
        self.assertNotIn("AutoCare Plus", note_header)

        ctx = backend2.engine.get_retrieval_context()
        self.assertTrue(
            all(not backend2.engine.ontology.is_alias(tag) for tag in ctx.tag_pool)
        )


if __name__ == "__main__":
    unittest.main()
