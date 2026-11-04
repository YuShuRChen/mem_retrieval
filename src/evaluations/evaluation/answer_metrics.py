"""Benchmark-specific downstream answer scoring protocols."""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Any, Mapping

from nltk.stem import PorterStemmer

from src.benchmarks.contracts import BenchmarkQuery


_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_PORTER = PorterStemmer()


def _normalize_answer(value: str) -> str:
    value = str(value).lower()
    value = re.sub(r"\b(a|an|the)\b", " ", value)
    value = value.translate(_PUNCT_TABLE)
    return re.sub(r"\s+", " ", value).strip()


def exact_match(pred: str, gold: str) -> float:
    return float(_normalize_answer(pred) == _normalize_answer(gold))


def token_f1(pred: str, gold: str) -> float:
    pred_tokens = _normalize_answer(pred).split()
    gold_tokens = _normalize_answer(gold).split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    common = Counter(pred_tokens) & Counter(gold_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def _locomo_normalize(value: str) -> str:
    value = str(value).replace(",", "").lower()
    value = re.sub(r"\b(a|an|the|and)\b", " ", value)
    value = "".join(ch for ch in value if ch not in set(string.punctuation))
    return " ".join(value.split())


def _locomo_single_f1(predicted: str, gold: str) -> float:
    pred_tokens = [_PORTER.stem(word) for word in _locomo_normalize(predicted).split()]
    gold_tokens = [_PORTER.stem(word) for word in _locomo_normalize(gold).split()]
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    overlap = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def locomo_f1(predicted: str, gold: str, category: str | int) -> float:
    """Reproduce LoCoMo's category-aware QA metric."""

    category_str = str(category)
    if category_str == "5":
        lowered = predicted.lower()
        return float(
            "no information available" in lowered or "not mentioned" in lowered
        )
    if category_str == "1":
        predictions = [item.strip() for item in predicted.split(",")]
        gold_items = [item.strip() for item in gold.split(",")]
        if not gold_items:
            return 0.0
        return sum(
            max(_locomo_single_f1(candidate, expected) for candidate in predictions)
            for expected in gold_items
        ) / len(gold_items)
    return _locomo_single_f1(predicted, gold)


def atant_substring_pass(predicted: str, expected: tuple[str, ...]) -> float:
    """Apply ATANT's case-insensitive all-required-substrings rule."""

    if not expected:
        return 0.0
    lowered = predicted.casefold()
    return float(all(marker.casefold() in lowered for marker in expected))


def build_longmemeval_judge_prompt(
    *,
    query: BenchmarkQuery,
    predicted: str,
    gold: str,
) -> str:
    """Reproduce the official task-specific LongMemEval judge instructions."""

    question = query.question
    task = query.question_type
    if query.query_id.endswith("_abs"):
        return f"""I will give you an unanswerable question, an explanation, and a response from a model. Answer yes if the model correctly identifies the question as unanswerable. The model may say that the information is incomplete, or that the asked information is not available.

Question: {question}

Explanation: {gold}

Model Response: {predicted}

Does the model correctly identify the question as unanswerable? Answer yes or no only."""

    common = (
        "I will give you a question, a correct answer, and a response from a "
        "model. Answer yes if the response contains the correct answer. Also "
        "answer yes when the response is equivalent to the correct answer or "
        "contains all intermediate steps needed to obtain it. Answer no when "
        "the response contains only a subset of the required information."
    )
    if task == "temporal-reasoning":
        common += (
            " Do not penalize an off-by-one error in a requested number of "
            "days, weeks, or months."
        )
    elif task == "knowledge-update":
        common = (
            "I will give you a question, a correct answer, and a response from "
            "a model. Answer yes if the response contains the correct updated "
            "answer. If it also mentions previous information, still answer yes "
            "as long as the required updated answer is present."
        )
    elif task == "single-session-preference":
        return f"""I will give you a question, a rubric for a desired personalized response, and a response from a model. Answer yes if the response satisfies the desired response. The response need not reflect every rubric point; it is correct if it recalls and uses the user's personal information correctly.

Question: {question}

Rubric: {gold}

Model Response: {predicted}

Is the model response correct? Answer yes or no only."""

    return f"""{common}

Question: {question}

Correct Answer: {gold}

Model Response: {predicted}

Is the model response correct? Answer yes or no only."""


class DefaultAnswerScorer:
    """Calculate generic SQuAD-style diagnostics."""

    def score(
        self,
        *,
        predicted: str,
        gold: str,
        query: BenchmarkQuery | None = None,
    ) -> Mapping[str, float | None]:
        return {
            "answer_f1": token_f1(predicted, gold),
            "answer_exact_match": exact_match(predicted, gold),
            "answer_primary_score": token_f1(predicted, gold),
        }


class LocomoAnswerScorer:
    """Apply LoCoMo's released category-aware F1 implementation."""

    def score(
        self,
        *,
        predicted: str,
        gold: str,
        query: BenchmarkQuery | None = None,
    ) -> Mapping[str, float | None]:
        if query is None:
            raise ValueError("LoCoMo scoring requires the benchmark query")
        category = query.metadata.get("question_category", query.question_type)
        official_f1 = locomo_f1(predicted, gold, category)
        return {
            "answer_f1": official_f1,
            "answer_exact_match": exact_match(predicted, gold),
            "answer_primary_score": official_f1,
        }


class AtantAnswerScorer:
    """Apply ATANT's deterministic CP8 substring pass rule."""

    def score(
        self,
        *,
        predicted: str,
        gold: str,
        query: BenchmarkQuery | None = None,
    ) -> Mapping[str, float | None]:
        if query is None:
            raise ValueError("ATANT scoring requires the benchmark query")
        passed = atant_substring_pass(
            predicted,
            query.relevance.expected_substrings,
        )
        return {
            "answer_f1": token_f1(predicted, gold),
            "answer_exact_match": exact_match(predicted, gold),
            "answer_primary_score": passed,
        }


class LongMemEvalJudgeScorer:
    """Use LongMemEval's official binary LLM-judge protocol."""

    def __init__(self, *, judge_llm: Any):
        self.judge_llm = judge_llm

    def score(
        self,
        *,
        predicted: str,
        gold: str,
        query: BenchmarkQuery | None = None,
    ) -> Mapping[str, float | None]:
        if query is None:
            raise ValueError("LongMemEval judging requires the benchmark query")
        prompt = build_longmemeval_judge_prompt(
            query=query,
            predicted=predicted,
            gold=gold,
        )
        response = self.judge_llm.generate(
            prompt,
            max_tokens=10,
            temperature=0.0,
        )
        official_accuracy = float(
            re.match(r"^\s*yes\b", response.text, re.IGNORECASE) is not None
        )
        return {
            "answer_f1": token_f1(predicted, gold),
            "answer_exact_match": exact_match(predicted, gold),
            "answer_primary_score": official_accuracy,
        }


def get_answer_scorer(
    benchmark: str,
    *,
    judge_llm: Any | None = None,
):
    """Resolve the benchmark's official scorer."""

    benchmark_norm = benchmark.strip().lower()
    if benchmark_norm == "longmemeval":
        if judge_llm is None:
            raise ValueError(
                "LongMemEval official scoring requires a judge LLM"
            )
        return LongMemEvalJudgeScorer(judge_llm=judge_llm)
    if benchmark_norm == "locomo":
        return LocomoAnswerScorer()
    if benchmark_norm == "atant":
        return AtantAnswerScorer()
    return DefaultAnswerScorer()
