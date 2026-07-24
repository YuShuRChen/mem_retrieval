import unittest

from src.evaluations.evaluation.answer_metrics import (
    exact_match,
    token_f1,
    DefaultAnswerScorer,
)


class TestAnswerMetrics(unittest.TestCase):
    def test_answer_metrics_scoring(self):
        cases = [
            ("exact match", "exact match", 1.0, 1.0),
            ("Case Match", "case match", 1.0, 1.0),
            ("A simple answer.", "simple answer", 1.0, 1.0),
            ("The exact same thing!", "Exact same thing", 1.0, 1.0),
            ("no overlap", "different words", 0.0, 0.0),
            ("", "", 1.0, 1.0),
            ("pred", "", 0.0, 0.0),
            ("", "gold", 0.0, 0.0),
            ("12345", "12345", 1.0, 1.0),
        ]

        scorer = DefaultAnswerScorer()

        for pred, gold, expected_em, expected_f1 in cases:
            em = exact_match(pred, gold)
            f1 = token_f1(pred, gold)
            self.assertEqual(em, expected_em, f"EM mismatch for '{pred}' and '{gold}'")
            self.assertEqual(f1, expected_f1, f"F1 mismatch for '{pred}' and '{gold}'")

            scores = scorer.score(predicted=pred, gold=gold)
            self.assertEqual(scores["answer_f1"], f1)
            self.assertEqual(scores["answer_exact_match"], em)
