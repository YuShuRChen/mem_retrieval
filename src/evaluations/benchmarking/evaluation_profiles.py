from dataclasses import dataclass
from typing import Optional, Tuple, List


@dataclass(frozen=True)
class BenchmarkCapabilities:
    benchmark: str
    ingestion_modes: Tuple[str, ...]
    default_ingestion_mode: Optional[str]
    supports_production_ingestion: bool
    supports_retrieval_evaluation: bool
    supports_answer_evaluation: bool
    rendering_modes: Tuple[str, ...] = ()
    default_rendering_mode: Optional[str] = None
    limitations: Tuple[str, ...] = ()


@dataclass(frozen=True)
class BenchmarkEvaluationProfile:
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


def longmemeval_evaluation_profile() -> BenchmarkEvaluationProfile:
    return BenchmarkEvaluationProfile(
        benchmark="longmemeval",
        retrieval_depth=40,
        result_limit=None,
        metric_cutoffs=(1, 3, 5),
        deduplicate_by_source_id=True,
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
        )
    )


def atant_evaluation_profile() -> BenchmarkEvaluationProfile:
    return BenchmarkEvaluationProfile(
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
        )
    )


def locomo_evaluation_profile() -> BenchmarkEvaluationProfile:
    return BenchmarkEvaluationProfile(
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
        )
    )


def get_profile(benchmark: str) -> BenchmarkEvaluationProfile:
    benchmark_norm = benchmark.strip().lower()
    if benchmark_norm == "longmemeval":
        return longmemeval_evaluation_profile()
    elif benchmark_norm == "atant":
        return atant_evaluation_profile()
    elif benchmark_norm == "locomo":
        return locomo_evaluation_profile()
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")


def get_evaluation_profile(benchmark: str) -> BenchmarkEvaluationProfile:
    return get_profile(benchmark)


def available_evaluation_profiles() -> Tuple[str, ...]:
    return ("atant", "locomo", "longmemeval")


def get_benchmark_capabilities(benchmark: str) -> BenchmarkCapabilities:
    benchmark_norm = benchmark.strip().lower()
    if benchmark_norm == "longmemeval":
        return BenchmarkCapabilities(
            benchmark="longmemeval",
            ingestion_modes=("four-pass",),
            default_ingestion_mode="four-pass",
            supports_production_ingestion=True,
            supports_retrieval_evaluation=True,
            supports_answer_evaluation=True,
            rendering_modes=("default",),
            default_rendering_mode="default",
        )
    elif benchmark_norm == "atant":
        return BenchmarkCapabilities(
            benchmark="atant",
            ingestion_modes=("four-pass", "legacy"),
            default_ingestion_mode="four-pass",
            supports_production_ingestion=True,
            supports_retrieval_evaluation=True,
            supports_answer_evaluation=False,
            rendering_modes=("default",),
            default_rendering_mode="default",
        )
    elif benchmark_norm == "locomo":
        return BenchmarkCapabilities(
            benchmark="locomo",
            ingestion_modes=("four-pass",),
            default_ingestion_mode="four-pass",
            supports_production_ingestion=True,
            supports_retrieval_evaluation=True,
            supports_answer_evaluation=False,
            rendering_modes=("raw_text", "speaker_text", "speaker_caption"),
            default_rendering_mode="speaker_caption",
        )
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")
