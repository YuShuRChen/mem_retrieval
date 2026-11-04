from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from src.benchmarks.registry import get_adapter, register_adapter, has_adapter
from src.benchmarks.contracts import BenchmarkCase, BenchmarkQuery, EvaluationCaseResult
from src.evaluations.benchmarking.evaluation_profiles import get_profile
from src.evaluations.evaluation.runner import BenchmarkEvaluationRunner
from src.evaluations.evaluation.retriever_factory import create_retriever_factory
from src.evaluations.evaluation.answer_generation import (
    PromptedAnswerGenerator,
    get_answer_generation_settings,
    get_answer_prompt_builder,
)
from src.benchmarks.bootstrap import register_builtin_adapters


def group_queries_by_case(
    queries: Sequence[BenchmarkQuery],
) -> Dict[str, List[BenchmarkQuery]]:
    """Groups a sequence of BenchmarkQuery objects by their case_id."""
    grouped = {}
    for q in queries:
        grouped.setdefault(q.case_id, []).append(q)
    return grouped


def resolve_case_directory(
    preextracted_root: Path,
    case: BenchmarkCase,
    adapter: "BenchmarkAdapter",
) -> Path:
    """Resolves the pre-extracted case directory path from the root."""
    case_name = adapter.output_case_name(case)
    path = preextracted_root / case_name
    if not path.is_dir():
        # Check metadata legacy names
        legacy_names = case.metadata.get("legacy_output_names") or ()
        for l_name in legacy_names:
            legacy_path = preextracted_root / l_name
            if legacy_path.is_dir():
                return legacy_path
    return path


def evaluate_selected_cases(
    *,
    benchmark: str,
    dataset_path: Path,
    preextracted_root: Path,
    method: str,
    method_options: Optional[Mapping[str, Any]] = None,
    limit: Optional[int] = None,
    split: Optional[str] = None,
    llm: Any = None,
    judge_llm: Any = None,
    reading_method: str | None = None,
    note_identity_version: Optional[str] = None,
) -> List[EvaluationCaseResult]:
    """Orchestrates case loading, query grouping, runner initialization, and case evaluations."""
    # 1. Register builtin adapters
    register_builtin_adapters()

    # 2. Get adapter and profile
    adapter = get_adapter(benchmark)
    profile = get_profile(benchmark)

    # 3. Load dataset cases and queries
    cases = adapter.load_cases(dataset_path, split=split, limit=limit)
    # Load all queries for the split (limit is only applied to loaded cases)
    queries = adapter.load_queries(dataset_path, split=split)
    queries_by_case = group_queries_by_case(queries)

    # 4. Resolve case directories and validate provenance
    case_dirs = []
    valid_cases = []
    for case in cases:
        case_queries = queries_by_case.get(case.case_id, [])
        if not case_queries:
            continue
        c_dir = resolve_case_directory(preextracted_root, case, adapter)
        if c_dir.is_dir():
            case_dirs.append(c_dir)
            valid_cases.append(case)

    from src.evaluations.evaluation.provenance import resolve_corpus_provenance
    resolve_corpus_provenance(
        case_dirs=case_dirs,
        benchmark=benchmark,
    )

    # 5. Initialize answer generator if LLM is provided
    answer_generator = None
    answer_scorer = None
    if llm is not None:
        settings = get_answer_generation_settings(
            benchmark,
            reading_method=reading_method,
        )
        answer_generator = PromptedAnswerGenerator(
            llm=llm,
            prompt_builder=get_answer_prompt_builder(
                benchmark,
                reading_method=reading_method,
            ),
            max_tokens=settings.max_tokens,
            temperature=settings.temperature,
        )
        from src.evaluations.evaluation.answer_metrics import get_answer_scorer
        answer_scorer = get_answer_scorer(
            benchmark,
            judge_llm=judge_llm,
        )

    # 6. Create retriever factory
    retriever_factory = create_retriever_factory(method=method, method_options=method_options)

    # 7. Instantiate coordinator runner
    runner = BenchmarkEvaluationRunner(
        adapter=adapter,
        retriever_factory=retriever_factory,
        answer_generator=answer_generator,
        answer_scorer=answer_scorer,
        config=profile.to_evaluation_config()
    )

    results = []
    for case in valid_cases:
        case_queries = queries_by_case.get(case.case_id, [])
        if not case_queries:
            continue

        case_dir = resolve_case_directory(preextracted_root, case, adapter)

        res = runner.evaluate_case(
            case=case,
            queries=case_queries,
            case_dir=case_dir,
            note_identity_version=note_identity_version
        )
        results.append(res)

    return results
