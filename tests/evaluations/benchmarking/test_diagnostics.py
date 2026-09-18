import unittest
import tempfile
import shutil
from pathlib import Path

from src.methods.tag_graph.ingestion.diagnostics import (
    tag_depth,
    analyze_tags,
    collect_note_tags,
    get_ontology_roots_count,
    analyze_case_directory,
)

class TestDiagnostics(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_empty_tags(self):
        diag = analyze_tags([])
        self.assertEqual(diag.pct_depth_ge_2, 0.0)
        self.assertEqual(diag.avg_depth, 0.0)
        self.assertEqual(diag.flat_tags_count, 0)
        self.assertEqual(diag.extraction_failures_count, 0)
        self.assertEqual(diag.num_top_level_parents, 0)

    def test_helpers(self):
        from src.methods.tag_graph.ingestion.diagnostics import is_system_tag
        self.assertEqual(tag_depth("a/b/c"), 3)
        self.assertEqual(tag_depth("a"), 1)
        self.assertTrue(is_system_tag("system/extraction_failed"))
        self.assertFalse(is_system_tag("topic/hobby"))

    def test_analyze_tags_depths_and_duplicates(self):
        # topic/hobby has depth 2
        # item has depth 1
        # duplicated tags should be deduplicated
        tags = ["topic/hobby", "item", "topic/hobby"]
        diag = analyze_tags(tags)
        
        # Deduplicated tags: {"topic/hobby", "item"} (total=2)
        # "topic/hobby" is depth 2 (hierarchical). "item" is depth 1 (flat).
        self.assertEqual(diag.pct_depth_ge_2, 50.0)
        self.assertEqual(diag.avg_depth, 1.5)
        self.assertEqual(diag.flat_tags_count, 1)

    def test_collect_note_tags_exclusions_and_failures(self):
        # Create some notes with tags and markers
        note1 = self.temp_dir / "note1.md"
        note1.write_text("""
Some text here.
#what:topic/hobby
#who:n/a
#who:me
#extra:system/no_memory_worthy_content
""", encoding="utf-8")
        
        note2 = self.temp_dir / "note2.md"
        note2.write_text("""
#when:time/morning
#extra:system/extraction_failed
""", encoding="utf-8")
        
        tags, ext_fails = collect_note_tags(self.temp_dir)
        
        # Ignored: n/a, me, system/no_memory_worthy_content, system/extraction_failed
        # Retained: topic/hobby, time/morning
        self.assertEqual(sorted(tags), ["time/morning", "topic/hobby"])
        self.assertEqual(ext_fails, 1)

    def test_ontology_roots_count(self):
        # empty or missing ontology
        self.assertEqual(get_ontology_roots_count(self.temp_dir), 0)
        
        # Write valid ontology
        (self.temp_dir / "ontology.md").write_text("""
- company
    - tech
        - apple
- person
    - michael
""", encoding="utf-8")
        
        # Roots should be: company, person (total=2)
        self.assertEqual(get_ontology_roots_count(self.temp_dir), 2)

    def test_analyze_case_directory(self):
        # Empty case directory
        diag = analyze_case_directory(self.temp_dir)
        self.assertEqual(diag.pct_depth_ge_2, 0.0)
        
        # Populate case directory
        (self.temp_dir / "note1.md").write_text("#what:company/tech/apple", encoding="utf-8")
        (self.temp_dir / "ontology.md").write_text("- company\n    - tech\n        - apple", encoding="utf-8")
        
        diag = analyze_case_directory(self.temp_dir)
        self.assertEqual(diag.avg_depth, 3.0) # company/tech/apple has depth 3
        self.assertEqual(diag.pct_depth_ge_2, 100.0)
        self.assertEqual(diag.num_top_level_parents, 1) # company
