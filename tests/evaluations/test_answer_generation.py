import unittest
from pathlib import Path
from unittest.mock import MagicMock

from src.benchmarks.contracts import BenchmarkQuery, RetrievedNote
from src.evaluations.evaluation.answer_generation import (
    PromptedAnswerGenerator,
    build_answer_prompt,
    build_atant_prompt,
    build_locomo_prompt,
    build_longmemeval_prompt,
    get_answer_generation_settings,
)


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

    def test_longmemeval_prompt_has_dates_json_and_no_tag_header(self):
        note = RetrievedNote(
            filename="2024-01-02-001-note.md",
            path=Path("note.md"),
            rank=1,
            score=1.0,
            text="#who: Alice #what: trip\nAlice booked a trip to Kyoto.",
            source_id="session-1",
            metadata={"note_date": "2024-01-02", "session_id": "session-1"},
        )
        query = BenchmarkQuery(
            benchmark="longmemeval",
            query_id="q1",
            case_id="q1",
            question="Where is Alice going?",
            gold_answer="Kyoto",
            metadata={"question_date": "2024-03-01"},
        )

        prompt = build_longmemeval_prompt(query=query, notes=[note])

        self.assertIn('"recorded_date": "2024-01-02"', prompt)
        self.assertIn("Current Date: 2024-03-01", prompt)
        self.assertIn("Alice booked a trip to Kyoto.", prompt)
        self.assertNotIn("#who", prompt)
        self.assertEqual(
            get_answer_generation_settings("longmemeval").max_tokens,
            800,
        )

    def test_locomo_and_atant_prompts_are_category_aware(self):
        locomo = BenchmarkQuery(
            benchmark="locomo",
            query_id="q2",
            case_id="c1",
            question="When did it happen?",
            gold_answer="May 2024",
            question_type="2",
            metadata={"question_category": 2},
        )
        atant = BenchmarkQuery(
            benchmark="atant",
            query_id="q3",
            case_id="c2",
            question="What was the code?",
            gold_answer="ZX-4",
        )

        self.assertIn("approximate date", build_locomo_prompt(query=locomo, notes=[]))
        self.assertIn("exact names, numbers, and phrases", build_atant_prompt(query=atant, notes=[]))

        adversarial = BenchmarkQuery(
            benchmark="locomo",
            query_id="q5",
            case_id="c1",
            question="What did Alice decide?",
            gold_answer="",
            question_type="5",
            metadata={
                "question_category": 5,
                "adversarial_answer": "move to Kyoto",
            },
        )
        adversarial_prompt = build_locomo_prompt(query=adversarial, notes=[])
        self.assertIn("Not mentioned in the conversation", adversarial_prompt)
        self.assertIn("move to Kyoto", adversarial_prompt)
