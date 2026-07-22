import unittest
from pathlib import Path

from src.evaluations.benchmarking.contracts import RetrievedNote
from src.evaluations.benchmarking.retrieval_metrics import (
    reciprocal_rank,
    hit_at_k,
    recall_at_k,
    calculate_retrieval_metrics,
)


class TestRetrievalMetrics(unittest.TestCase):
    def test_reciprocal_rank(self):
        self.assertEqual(reciprocal_rank([True, False, False]), 1.0)
        self.assertEqual(reciprocal_rank([False, True, False]), 0.5)
        self.assertEqual(reciprocal_rank([False, False, False]), 0.0)
        self.assertEqual(reciprocal_rank([]), 0.0)

    def test_hit_at_k(self):
        flags = [False, True, False]
        self.assertEqual(hit_at_k(flags, 1), 0.0)
        self.assertEqual(hit_at_k(flags, 2), 1.0)
        self.assertEqual(hit_at_k(flags, 3), 1.0)
        self.assertEqual(hit_at_k(flags, 5), 1.0)
        self.assertEqual(hit_at_k(flags, 0), 0.0)
        self.assertEqual(hit_at_k([], 3), 0.0)

    def test_recall_at_k_various_gold_counts(self):
        notes = (
            RetrievedNote(filename="n1.md", path=Path("n1.md"), rank=1, score=0.9, source_id="s1", text=""),
            RetrievedNote(filename="n2.md", path=Path("n2.md"), rank=2, score=0.8, source_id="s2", text=""),
            RetrievedNote(filename="n3.md", path=Path("n3.md"), rank=3, score=0.7, source_id="s1", text=""), # Duplicate source_id!
        )
        flags = [True, True, True]

        # gold_relevance_count=None returns None (ATANT)
        self.assertIsNone(recall_at_k(notes, flags, k=3, gold_relevance_count=None))

        # gold_relevance_count=0 returns 0.0
        self.assertEqual(recall_at_k(notes, flags, k=3, gold_relevance_count=0), 0.0)

        # 1 gold unit, 1 retrieved
        self.assertEqual(recall_at_k(notes, flags, k=1, gold_relevance_count=1), 1.0)

        # 2 gold units, 2 retrieved (at k=2)
        self.assertEqual(recall_at_k(notes, flags, k=2, gold_relevance_count=2), 1.0)

        # At k=3, duplicate source_id 's1' is not counted twice, so count is still 2 unique units
        self.assertEqual(recall_at_k(notes, flags, k=3, gold_relevance_count=2), 1.0)
        self.assertEqual(recall_at_k(notes, flags, k=3, gold_relevance_count=4), 0.5)

    def test_recall_unresolved_source(self):
        notes = (
            RetrievedNote(filename="n1.md", path=Path("n1.md"), rank=1, score=0.9, source_id=None, text=""),
            RetrievedNote(filename="n2.md", path=Path("n2.md"), rank=2, score=0.8, source_id=None, text=""),
        )
        flags = [True, True]
        # Falls back to filename when source_id is None
        self.assertEqual(recall_at_k(notes, flags, k=2, gold_relevance_count=2), 1.0)

    def test_calculate_retrieval_metrics(self):
        notes = (
            RetrievedNote(filename="n1.md", path=Path("n1.md"), rank=1, score=0.9, source_id="s1", text=""),
            RetrievedNote(filename="n2.md", path=Path("n2.md"), rank=2, score=0.8, source_id="s2", text=""),
        )
        flags = [False, True]

        metrics = calculate_retrieval_metrics(
            notes,
            flags,
            cutoffs=(1, 2, 5),
            gold_relevance_count=2
        )
        # Deterministic output keys
        self.assertEqual(list(metrics.keys()), ["mrr", "hit_at_1", "recall_at_1", "hit_at_2", "recall_at_2", "hit_at_5", "recall_at_5"])
        self.assertEqual(metrics["mrr"], 0.5)
        self.assertEqual(metrics["hit_at_1"], 0.0)
        self.assertEqual(metrics["hit_at_2"], 1.0)
        self.assertEqual(metrics["hit_at_5"], 1.0)
        self.assertEqual(metrics["recall_at_1"], 0.0)
        self.assertEqual(metrics["recall_at_2"], 0.5)
        self.assertEqual(metrics["recall_at_5"], 0.5)

        # Mismatched lengths raises ValueError
        with self.assertRaises(ValueError):
            calculate_retrieval_metrics(notes, [True], cutoffs=(1,), gold_relevance_count=1)
