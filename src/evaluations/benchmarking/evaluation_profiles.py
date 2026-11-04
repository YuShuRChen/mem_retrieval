from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class EvaluationProfile:
    benchmark: str
    retrieval_depth: int
    result_limit: Optional[int]
    metric_cutoffs: Tuple[int, ...]
    deduplicate_by_source_id: bool
    answer_context_limit: int
    error_policy: str
    missing_file_policy: str
    output_columns: Tuple[str, ...]

    def to_evaluation_config(self) -> "src.evaluations.evaluation.runner.EvaluationConfig":
        from src.evaluations.evaluation.runner import EvaluationConfig
        return EvaluationConfig(
            retrieval_depth=self.retrieval_depth,
            result_limit=self.result_limit,
            metric_cutoffs=self.metric_cutoffs,
            deduplicate_by_source_id=self.deduplicate_by_source_id,
            answer_context_limit=self.answer_context_limit,
            error_policy=self.error_policy,
            missing_file_policy=self.missing_file_policy,
        )


# Deprecated compatibility alias retained through the paper reproduction cycle.
# Canonical: src.evaluations.benchmarking.evaluation_profiles.EvaluationProfile
BenchmarkEvaluationProfile = EvaluationProfile


def longmemeval_evaluation_profile() -> EvaluationProfile:
    return EvaluationProfile(
        benchmark="longmemeval",
        retrieval_depth=40,
        result_limit=None,
        metric_cutoffs=(1, 3, 5),
        # LongMemEval note relevance is message-level. Several notes can share
        # one source session, so session deduplication can discard the actual
        # answer-bearing note before scoring or context assembly.
        deduplicate_by_source_id=False,
        answer_context_limit=5,
        error_policy="record",
        missing_file_policy="skip",
        output_columns=(
            "question_id",
            "question_type",
            "question_category",
            "question",
            "predicted",
            "gold",
            "recall_at_1",
            "recall_at_3",
            "recall_at_5",
            "mrr",
            "answer_f1",
            "answer_em",
            "answer_score",
        )
    )


def atant_evaluation_profile() -> EvaluationProfile:
    return EvaluationProfile(
        benchmark="atant",
        retrieval_depth=5,
        result_limit=None,
        metric_cutoffs=(1, 3, 5),
        deduplicate_by_source_id=False,
        answer_context_limit=5,
        error_policy="record",
        missing_file_policy="skip",
        output_columns=(
            "question_id",
            "question",
            "predicted",
            "gold",
            "recall_at_1",
            "recall_at_3",
            "recall_at_5",
            "mrr",
            "answer_f1",
            "answer_em",
            "answer_score",
        )
    )


def locomo_evaluation_profile() -> EvaluationProfile:
    return EvaluationProfile(
        benchmark="locomo",
        retrieval_depth=5,
        result_limit=None,
        metric_cutoffs=(1, 3, 5),
        deduplicate_by_source_id=False,
        answer_context_limit=5,
        error_policy="record",
        missing_file_policy="skip",
        output_columns=(
            "question_id",
            "question",
            "predicted",
            "gold",
            "recall_at_1",
            "recall_at_3",
            "recall_at_5",
            "mrr",
            "answer_f1",
            "answer_em",
            "answer_score",
        )
    )


def get_profile(benchmark: str) -> EvaluationProfile:
    benchmark_norm = benchmark.strip().lower()
    if benchmark_norm == "longmemeval":
        return longmemeval_evaluation_profile()
    elif benchmark_norm == "atant":
        return atant_evaluation_profile()
    elif benchmark_norm == "locomo":
        return locomo_evaluation_profile()
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")


def get_evaluation_profile(benchmark: str) -> EvaluationProfile:
    return get_profile(benchmark)


def available_evaluation_profiles() -> Tuple[str, ...]:
    return ("atant", "locomo", "longmemeval")
