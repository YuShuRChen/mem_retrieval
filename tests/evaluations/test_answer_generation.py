import unittest
from pathlib import Path
from unittest.mock import MagicMock

from src.evaluations.benchmarking.contracts import BenchmarkQuery, RetrievedNote
from src.evaluations.evaluation.answer_generation import build_answer_prompt, PromptedAnswerGenerator


class TestAnswerGeneration(unittest.TestCase):
    def test_build_answer_prompt(self):
        notes = [
            RetrievedNote(
                filename="2026-07-21-001-notes.md",
                path=Path("2026-07-21-001-notes.md"),
                rank=1,
                score=0.99,
                text="# 2026-07-21\nActual segment body here\nwith multiple lines.",
                source_id="s1"
            )
        ]
        prompt = build_answer_prompt(question="What is the segment?", notes=notes)
        
        # Verify first line is stripped
        self.assertNotIn("# 2026-07-21", prompt)
        self.assertIn("Actual segment body here", prompt)
        self.assertIn("Question: What is the segment?", prompt)
        self.assertTrue(prompt.endswith("Answer:"))

    def test_answer_generator_stripping(self):
        mock_llm = MagicMock()
        mock_resp = MagicMock()
        mock_resp.text = "   This is the answer.   \n"
        mock_llm.generate.return_value = mock_resp

        gen = PromptedAnswerGenerator(llm=mock_llm)
        query = BenchmarkQuery(
            benchmark="longmemeval",
            query_id="q1",
            case_id="c1",
            question="What?",
            gold_answer="A"
        )
        
        ans = gen.generate(query=query, retrieved_notes=[])
        self.assertEqual(ans, "This is the answer.")
        mock_llm.generate.assert_called_once()
