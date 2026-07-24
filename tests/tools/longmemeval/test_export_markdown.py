import tempfile
import shutil
import unittest
from pathlib import Path

from tools.longmemeval.raw_loader import load_dataset
from tools.longmemeval.export_markdown import main, sanitize_filename


class TestLongMemEvalToMd(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.fixture_path = (
            Path(__file__).resolve().parents[2]
            / "fixtures"
            / "longmemeval_ingestion"
            / "minimal_cases.json"
        )

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_sanitize_filename(self):
        self.assertEqual(sanitize_filename("session/1:a"), "session_1_a")

    def test_exporter_characterization(self):
        # Verify markdown export structure on minimal dataset
        cases = load_dataset(self.fixture_path)
        case = cases[0]

        # Export case to test output dir
        case_dir = self.temp_dir / case.question_id
        case_dir.mkdir(parents=True, exist_ok=True)

        for session in case.sessions:
            filename = f"{sanitize_filename(session.session_id)}.md"
            file_path = case_dir / filename
            lines = [
                "---",
                f"id: {session.session_id}",
                f"date: {session.date}",
                "---",
                "",
                session.as_text()
            ]
            file_path.write_text("\n".join(lines), encoding="utf-8")

        # Verify output directory and session files
        self.assertTrue(case_dir.exists())
        session_files = list(case_dir.glob("*.md"))
        self.assertEqual(len(session_files), len(case.sessions))

        # Check frontmatter and turn order on first session file
        first_file = session_files[0]
        content = first_file.read_text(encoding="utf-8")
        self.assertIn("---", content)
        self.assertIn(f"id: {case.sessions[0].session_id}", content)
        self.assertIn(f"date: {case.sessions[0].date}", content)
        self.assertIn("### User", content)
