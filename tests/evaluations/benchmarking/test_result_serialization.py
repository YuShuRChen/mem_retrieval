import unittest
from pathlib import Path
import json
import csv

from src.benchmarks.contracts import (
    QueryEvaluationResult,
    RetrievedNote,
)
from src.evaluations.evaluation.serialization import (
    query_result_to_row,
    write_result_csv,
    write_result_json,
)


class TestResultSerialization(unittest.TestCase):
    def test_longmemeval_row_serialization(self):
        note1 = RetrievedNote(filename="2023-01-01-001-a.md", path=Path("a.md"), rank=1, score=0.99, text="", source_id="s1")
        res = QueryEvaluationResult(
            benchmark="longmemeval",
            case_id="case-1",
            query_id="q1",
            question_type="single-session",
            question="What?",
            gold_answer="A",
            predicted_answer="B",
            reciprocal_rank=1.0,
            hit_at={1: 1.0, 3: 1.0, 5: 1.0},
            recall_at={1: 1.0, 3: 1.0, 5: 1.0},
            answer_f1=0.8,
            answer_exact_match=0.0,
            answer_primary_score=1.0,
            retrieved_notes=(note1,),
            relevance_flags=(True,),
            error=None,
            metadata={"source_index": 0}
        )

        row = query_result_to_row(res, k=2)

        self.assertEqual(row["question_id"], "q1")
        self.assertEqual(row["question_category"], "single-session")
        self.assertEqual(row["predicted"], "B")
        self.assertEqual(row["recall_at_1"], 1.0)
        self.assertEqual(row["answer_f1"], 0.8)
        self.assertEqual(row["answer_score"], 1.0)
        self.assertEqual(row["file_1"], "2023-01-01-001-a.md")
        self.assertEqual(row["score_1"], "0.9900")
        self.assertEqual(row["session_1"], "s1")
        self.assertEqual(row["file_2"], "")
        self.assertEqual(row["score_2"], "")
        self.assertEqual(row["session_2"], "")

    def test_atant_row_with_none_recall(self):
        res = QueryEvaluationResult(
            benchmark="atant",
            case_id="case-1",
            query_id="q1",
            question_type="daily",
            question="What?",
            gold_answer="A",
            predicted_answer="",
            reciprocal_rank=0.0,
            hit_at={1: 0.0, 3: 0.0, 5: 0.0},
            recall_at={1: None, 3: None, 5: None},
            answer_f1=None,
            answer_exact_match=None,
            retrieved_notes=(),
            relevance_flags=(),
            error="MissingNoteError",
            metadata={}
        )

        row = query_result_to_row(res, k=1)
        self.assertEqual(row["recall_at_1"], "")
        self.assertEqual(row["answer_f1"], "")
        self.assertEqual(row["error"], "MissingNoteError")

    def test_metadata_collision_prevention(self):
        res = QueryEvaluationResult(
            benchmark="longmemeval",
            case_id="case-1",
            query_id="q1",
            question_type="single-session",
            question="What?",
            gold_answer="A",
            predicted_answer="B",
            reciprocal_rank=1.0,
            hit_at={1: 1.0},
            recall_at={1: 1.0},
            retrieved_notes=(),
            relevance_flags=(),
            # metadata has query_id which is a forbidden base field
            metadata={"query_id": "malicious_overwrite", "custom_key": 42}
        )

        row = query_result_to_row(res, k=1)
        # Verify query_id is NOT overwritten by metadata
        self.assertEqual(row["question_id"], "q1")
        self.assertEqual(row["custom_key"], 42)
