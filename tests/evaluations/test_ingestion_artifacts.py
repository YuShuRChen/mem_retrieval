import unittest
import json
import tempfile
import shutil
from pathlib import Path
from unittest.mock import patch
from src.methods.tag_graph.ingestion.artifacts import IngestionArtifactWriter

class TestIngestionArtifacts(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.writer = IngestionArtifactWriter(self.temp_dir, time_ns_fn=lambda: 123456789)

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_expected_filename_and_content(self):
        cache_path = self.temp_dir / "abc123.json"
        failed_path = self.writer.save_failed_response(
            cache_path=cache_path,
            attempt=2,
            text="Raw LLM failure response text"
        )
        
        expected_filename = "abc123.json.failed-2-123456789.txt"
        self.assertEqual(failed_path.name, expected_filename)
        self.assertEqual(failed_path.parent, self.temp_dir)
        self.assertEqual(failed_path.read_text(encoding="utf-8"), "Raw LLM failure response text")

    def test_multiple_failures_distinct_files(self):
        timestamps = [1000, 2000]
        clock_index = 0
        def fake_clock():
            nonlocal clock_index
            t = timestamps[clock_index]
            clock_index += 1
            return t

        writer = IngestionArtifactWriter(self.temp_dir, time_ns_fn=fake_clock)
        cache_path = self.temp_dir / "abc.json"
        
        p1 = writer.save_failed_response(cache_path=cache_path, attempt=1, text="error 1")
        p2 = writer.save_failed_response(cache_path=cache_path, attempt=2, text="error 2")
        
        self.assertNotEqual(p1, p2)
        self.assertTrue(p1.exists())
        self.assertTrue(p2.exists())

    def test_unicode(self):
        cache_path = self.temp_dir / "abc.json"
        failed_path = self.writer.save_failed_response(
            cache_path=cache_path,
            attempt=1,
            text="café — 東京"
        )
        self.assertEqual(failed_path.read_text(encoding="utf-8"), "café — 東京")

    def test_extraction_diagnostic_is_separate_structured_artifact(self):
        path = self.writer.save_extraction_diagnostic(
            pass_identity="pass 1/user",
            attempt=2,
            kind="candidate repair",
            payload={"temporary_id": "r2", "status": "unsupported"},
        )

        self.assertEqual(
            path.name,
            "extraction-pass_1_user-candidate_repair-2-123456789.json",
        )
        self.assertEqual(path.parent.name, "_diagnostics")
        self.assertEqual(
            json.loads(path.read_text(encoding="utf-8")),
            {"temporary_id": "r2", "status": "unsupported"},
        )

    def test_missing_directory_created(self):
        nested_dir = self.temp_dir / "nested" / "dir"
        # Directory does not exist yet
        writer = IngestionArtifactWriter(nested_dir, time_ns_fn=lambda: 999)
        
        cache_path = nested_dir / "abc.json"
        failed_path = writer.save_failed_response(cache_path=cache_path, attempt=1, text="content")
        self.assertTrue(failed_path.exists())

    def test_write_failure_raises(self):
        cache_path = self.temp_dir / "abc.json"
        with patch.object(Path, "write_text", side_effect=IOError("Disk Full")):
            with self.assertRaises(IOError):
                self.writer.save_failed_response(cache_path=cache_path, attempt=1, text="content")
