import unittest
from types import SimpleNamespace

from src.benchmarks.contracts import BenchmarkQuery, RelevanceAnnotation
from src.evaluations.evaluation.answer_metrics import (
    AtantAnswerScorer,
    exact_match,
    LocomoAnswerScorer,
    LongMemEvalJudgeScorer,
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

    def test_atant_requires_every_expected_substring(self):
        query = BenchmarkQuery(
            benchmark="atant",
            query_id="q1",
            case_id="c1",
            question="What changed?",
            gold_answer="Alice moved to Kyoto",
            relevance=RelevanceAnnotation(expected_substrings=("Alice", "Kyoto")),
        )
        scorer = AtantAnswerScorer()
        self.assertEqual(
            scorer.score(predicted="Alice moved to KYOTO", gold=query.gold_answer, query=query)["answer_primary_score"],
            1.0,
        )
        self.assertEqual(
            scorer.score(predicted="Alice moved", gold=query.gold_answer, query=query)["answer_primary_score"],
            0.0,
        )

    def test_locomo_uses_category_aware_f1(self):
        query = BenchmarkQuery(
            benchmark="locomo",
            query_id="q2",
            case_id="c1",
            question="What hobbies?",
            gold_answer="running, painting",
            question_type="1",
            metadata={"question_category": 1},
        )
        score = LocomoAnswerScorer().score(
            predicted="painted, runs",
            gold=query.gold_answer,
            query=query,
        )
        self.assertEqual(score["answer_primary_score"], 1.0)

    def test_longmemeval_uses_binary_judge(self):
        class YesJudge:
            def generate(self, prompt, **kwargs):
                self.prompt = prompt
                self.kwargs = kwargs
                return SimpleNamespace(text="yes")

        query = BenchmarkQuery(
            benchmark="longmemeval",
            query_id="q3",
            case_id="q3",
            question="Where?",
            gold_answer="Kyoto",
            question_type="single-session-user",
        )
        judge = YesJudge()
        score = LongMemEvalJudgeScorer(judge_llm=judge).score(
            predicted="Kyoto",
            gold="Kyoto",
            query=query,
        )
        self.assertEqual(score["answer_primary_score"], 1.0)
        self.assertEqual(judge.kwargs, {"max_tokens": 10, "temperature": 0.0})
