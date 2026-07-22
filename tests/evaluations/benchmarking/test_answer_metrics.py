import unittest

from src.evaluations.metrics import (
    exact_match as original_em,
    token_f1 as original_f1,
)
from src.evaluations.benchmarking.answer_metrics import (
    exact_match,
    token_f1,
    DefaultAnswerScorer,
)


class TestAnswerMetrics(unittest.TestCase):
    def test_answer_metrics_parity(self):
        cases = [
            ("exact match", "exact match"),
            ("Case Match", "case match"),
            ("A simple answer.", "simple answer"),
            ("The exact same thing!", "Exact same thing"),
            ("no overlap", "different words"),
            ("", ""),
            ("pred", ""),
            ("", "gold"),
            ("Unicode \u2605 star", "unicode star"),
            ("12345", "12345"),
            ("multi\nline\ntext", "multi line text"),
        ]

        scorer = DefaultAnswerScorer()

        for pred, gold in cases:
            # Check parity with original metrics
            orig_em = original_em(pred, gold)
            new_em = exact_match(pred, gold)
            self.assertEqual(orig_em, new_em, f"EM mismatch for '{pred}' and '{gold}'")

            orig_f1 = original_f1(pred, gold)
            new_f1 = token_f1(pred, gold)
            self.assertEqual(orig_f1, new_f1, f"F1 mismatch for '{pred}' and '{gold}'")

            # Check DefaultAnswerScorer wrapper
            scores = scorer.score(predicted=pred, gold=gold)
            self.assertEqual(scores["answer_f1"], new_f1)
            self.assertEqual(scores["answer_exact_match"], new_em)
