import argparse
import sys
import json
import os
from pathlib import Path
from typing import Any, List, Mapping, Optional, Sequence, Tuple

# Setup sys.path for direct execution support
if __name__ == "__main__" and __package__ is None:
    repo_root = str(Path(__file__).resolve().parent.parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    __package__ = "src.evaluations"

from src.benchmarks.bootstrap import get_builtin_adapter, register_builtin_adapters
from src.benchmarks.capabilities import get_benchmark_capabilities
from .benchmarking.evaluation_profiles import get_evaluation_profile
from .evaluation.runner import EvaluationConfig
from src.benchmarks.selection import CaseSelection, select_cases
from .cli_contracts import EvaluationOptions
from .evaluation.provenance import resolve_corpus_provenance
from .evaluation.runtime import resolve_case_directory, group_queries_by_case


REPOSITORY_ROOT = Path(__file__).resolve().parent.parent.parent


def resolve_evaluation_api_key(
    provider: str,
    *,
    explicit: str | None,
    environ: Mapping[str, str] | None = None,
    environment_file: Path | None = None,
) -> str | None:
    """Resolve one evaluation credential without exposing numbered keys."""

    if explicit:
        return explicit
    from src.commands.ingest_benchmark import (
        environment_api_keys,
        load_environment_file,
    )

    if environment_file is not None:
        file_environment: dict[str, str] = {}
        load_environment_file(environment_file, environ=file_environment)
        keys = environment_api_keys(provider, environ=file_environment)
        if keys:
            return keys[0]
    else:
        # Local API-backed evaluation uses the ignored .env.local by default.
        # Retain .env as a compatibility fallback for existing installations.
        for path in (
            REPOSITORY_ROOT / ".env.local",
            REPOSITORY_ROOT / ".env",
        ):
            file_environment = {}
            load_environment_file(path, environ=file_environment)
            keys = environment_api_keys(provider, environ=file_environment)
            if keys:
                return keys[0]
    resolved_environment = dict(os.environ if environ is None else environ)
    keys = environment_api_keys(provider, environ=resolved_environment)
    if keys:
        return keys[0]
    if provider.strip().lower() == "gemini":
        return resolved_environment.get("GOOGLE_API_KEY")
    return None


def parse_evaluation_args(args_list: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified Evaluation CLI for Benchmarks.")
    parser.add_argument("--benchmark", required=True, choices=["longmemeval", "atant", "locomo"],
                        help="Benchmark name to evaluate")
    parser.add_argument("--dataset", required=True, help="Path to the dataset file")
    parser.add_argument("--preextracted-dir", required=True, help="Directory containing pre-extracted case directories")
    parser.add_argument("--output", required=True, help="Output path for the result CSV")
    parser.add_argument("--output-json", default=None, help="Optional output path for detailed JSON results")
    parser.add_argument("--split", default=None, help="Benchmark split filter")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of cases to process")
    parser.add_argument("--start-index", type=int, default=None, help="Slicing start index")
    parser.add_argument("--end-index", type=int, default=None, help="Slicing end index")
    parser.add_argument("--query-limit", type=int, default=None, help="Limit number of queries to evaluate")
    parser.add_argument("--question-type", default=None, help="Filter queries by question type")
    
    # Expose k as alias for answer-context-limit or result-limit through parsing
    parser.add_argument("--k", type=int, default=None, help="Retrieval/context top-k limit (compatibility alias)")
    
    parser.add_argument("--method", required=True, choices=["tag_graph", "tag_graph_tfidf", "adaptive_graph"],
                        help="TagGraph retrieval selection; adaptive_graph is a compatibility alias for its adaptive strategy")
    parser.add_argument("--retrieval-depth", type=int, default=None, help="Overrides raw retrieval search depth")
    parser.add_argument("--result-limit", type=int, default=None, help="Overrides result serialization limit")
    parser.add_argument("--answer-context-limit", type=int, default=None, help="Overrides context notes limit sent to LLM")
    
    parser.add_argument("--retrieval-only", action="store_true", help="Skip answer generation and scoring")
    parser.add_argument("--llm", default="dummy", choices=["dummy", "gemini", "openai", "nautilus", "lmstudio"],
                        help="LLM provider name for QA")
    parser.add_argument("--model", default=None, help="LLM model name")
    parser.add_argument("--api-key", default=None, help="LLM API key overrides")
    parser.add_argument("--url", default=None, help="LLM base URL overrides")
    parser.add_argument(
        "--reading-method",
        default=None,
        choices=["official", "direct", "chain-of-note"],
        help="Benchmark reader protocol; defaults to chain-of-note for LongMemEval and official otherwise",
    )
    parser.add_argument(
        "--judge-llm",
        default=None,
        choices=["dummy", "gemini", "openai", "nautilus", "lmstudio"],
        help="LongMemEval judge provider (default: openai, or dummy with a dummy reader)",
    )
    parser.add_argument("--judge-model", default=None, help="LongMemEval judge model")
    parser.add_argument("--judge-api-key", default=None, help="Judge API key override")
    parser.add_argument("--judge-url", default=None, help="Judge base URL override")
    
    parser.add_argument("--ingestion-mode", default=None, choices=["four-pass", "legacy"],
                        help="Explicit override for corpus ingestion mode provenance")
    parser.add_argument("--rendering-mode", default=None, help="Explicit override for corpus rendering mode provenance")
    parser.add_argument("--note-identity-version", default=None, choices=["compact_v0", "reserved_slots_v1", "role_aware_messages_v2"],
                        help="Explicit override for corpus note numbering identity policy")
    parser.add_argument("--retrieval-mode", default="baseline",
                        choices=["baseline", "no_recency", "no_siblings", "token_idf_match", "complete_tag_idf", "max_per_branch", "full_specificity"],
                        help="Retrieval mode / ablation configuration")
    parser.add_argument("--debug-diagnostics", action="store_true", help="Enable detailed retrieval diagnostics")

    return parser.parse_args(args_list)


def run_evaluation(options: EvaluationOptions, runtime_options: dict) -> Tuple[List[Any], Any, Any]:
    """Resolves profile and provenance, groups queries, and executes evaluation runner."""
    register_builtin_adapters()
    
    # 1. Capabilities check
    caps = get_benchmark_capabilities(options.benchmark)
    if not caps.supports_retrieval_evaluation:
        raise ValueError(f"Benchmark '{options.benchmark}' does not support evaluation.")
        
    retrieval_only_flag = options.retrieval_only
    if not caps.supports_answer_evaluation:
        if not retrieval_only_flag:
            import warnings
            warnings.warn(f"Benchmark '{options.benchmark}' does not support answer evaluation. Forcing retrieval-only mode.")
            retrieval_only_flag = True

    if options.benchmark == "locomo" and not retrieval_only_flag:
        print("\n[Notice] LoCoMo QA runs are evaluated under text-only limitations since visual rendering is not fully supported.")

    # 2. Resolve profile and config overrides
    profile = get_evaluation_profile(options.benchmark)
    
    retrieval_depth = options.retrieval_depth if options.retrieval_depth is not None else profile.retrieval_depth
    result_limit = options.result_limit if options.result_limit is not None else profile.result_limit
    answer_context_limit = options.answer_context_limit if options.answer_context_limit is not None else profile.answer_context_limit
    
    config = EvaluationConfig(
        retrieval_depth=retrieval_depth,
        result_limit=result_limit,
        metric_cutoffs=profile.metric_cutoffs,
        deduplicate_by_source_id=profile.deduplicate_by_source_id,
        answer_context_limit=answer_context_limit,
        error_policy=profile.error_policy,
        missing_file_policy=profile.missing_file_policy
    )

    # 3. Load adapter, cases, queries
    adapter = get_builtin_adapter(options.benchmark)
    cases = adapter.load_cases(options.dataset_path, split=options.split)
    cases_to_run = select_cases(cases, options.selection)
    selected_case_ids = {c.case_id for c in cases_to_run}
    
    queries = adapter.load_queries(options.dataset_path, split=options.split)
    queries = [q for q in queries if q.case_id in selected_case_ids]
    
    if options.question_type:
        queries = [q for q in queries if q.question_type == options.question_type]
        
    if options.query_limit is not None:
        queries = queries[:options.query_limit]
        
    queries_by_case = group_queries_by_case(queries)

    # 4. Resolve case directories and provenance
    case_dirs = []
    valid_cases = []
    for case in cases_to_run:
        c_dir = resolve_case_directory(options.preextracted_root, case, adapter)
        if c_dir.is_dir():
            case_dirs.append(c_dir)
            valid_cases.append(case)

    provenance = resolve_corpus_provenance(
        case_dirs=case_dirs,
        benchmark=options.benchmark,
        explicit_ingestion_mode=options.ingestion_mode,
        explicit_rendering_mode=options.rendering_mode
    )

    # Print startup evaluation summary (section 38)
    print(f"\nEvaluating benchmark: {options.benchmark}")
    print(f"  Pre-extracted root: {options.preextracted_root}")
    print(
        f"  Corpus provenance:  method={provenance.method}, "
        f"source_identity={dict(provenance.source_identity)}, "
        f"provenance_source={provenance.provenance_source}"
    )
    print(f"  Retrieval method:   {options.method} (mode={options.retrieval_mode})")
    print(f"  Selected case list: {len(valid_cases)} valid case dirs found ({len(cases_to_run)} selected)")
    print(f"  Retrieval-only:     {retrieval_only_flag}")

    # 5. Initialize answer generator
    answer_generator = None
    answer_scorer = None
    answer_protocol = None
    reader_model = None
    judge_provider = None
    judge_model = None
    if not retrieval_only_flag:
        from src.llm.factory import get_llm
        from .evaluation.answer_generation import (
            PromptedAnswerGenerator,
            get_answer_generation_settings,
            get_answer_prompt_builder,
        )
        from .evaluation.answer_metrics import get_answer_scorer

        reader_provider = runtime_options.get("llm", "dummy")
        reader_model = runtime_options.get("model")
        if reader_provider == "openai" and reader_model is None:
            reader_model = "gpt-4.1-mini"
        llm = get_llm(
            provider=reader_provider,
            model=reader_model,
            api_key=runtime_options.get("api_key"),
            base_url=runtime_options.get("url"),
            json_mode=False
        )
        settings = get_answer_generation_settings(
            options.benchmark,
            reading_method=runtime_options.get("reading_method"),
        )
        answer_protocol = settings.protocol
        answer_generator = PromptedAnswerGenerator(
            llm=llm,
            prompt_builder=get_answer_prompt_builder(
                options.benchmark,
                reading_method=runtime_options.get("reading_method"),
            ),
            max_tokens=settings.max_tokens,
            temperature=settings.temperature,
        )

        judge_llm = None
        if options.benchmark == "longmemeval":
            judge_provider = runtime_options.get("judge_llm")
            if judge_provider is None:
                judge_provider = "dummy" if reader_provider == "dummy" else "openai"
            judge_model = runtime_options.get("judge_model")
            if judge_provider == "openai" and judge_model is None:
                judge_model = "gpt-4o-2024-08-06"
            judge_llm = get_llm(
                provider=judge_provider,
                model=judge_model,
                api_key=(
                    runtime_options.get("judge_api_key")
                    or runtime_options.get("api_key")
                ),
                base_url=runtime_options.get("judge_url"),
                json_mode=False,
            )
        answer_scorer = get_answer_scorer(
            options.benchmark,
            judge_llm=judge_llm,
        )

        print(f"  Reader protocol:    {answer_protocol}")
        print(f"  Reader model:       {reader_provider}/{reader_model or 'provider-default'}")
        if judge_provider is not None:
            print(f"  Answer judge:       {judge_provider}/{judge_model or 'provider-default'}")

    # 6. Retriever factory
    from .evaluation.retriever_factory import create_retriever_factory
    method_options = {
        "mode": options.retrieval_mode,
        "debug_diagnostics": options.debug_diagnostics,
    }
    retriever_factory = create_retriever_factory(method=options.method, method_options=method_options)


    # 7. Instantiate runner
    from .evaluation.runner import BenchmarkEvaluationRunner
    runner = BenchmarkEvaluationRunner(
        adapter=adapter,
        retriever_factory=retriever_factory,
        answer_generator=answer_generator,
        answer_scorer=answer_scorer,
        config=config
    )

    results = []
    for case in valid_cases:
        case_queries = queries_by_case.get(case.case_id, [])
        if not case_queries:
            continue
        c_dir = resolve_case_directory(options.preextracted_root, case, adapter)
        res = runner.evaluate_case(
            case=case,
            queries=case_queries,
            case_dir=c_dir,
            note_identity_version=options.note_identity_version
        )
        results.append(res)

    return results, profile, provenance


def main(args_list: Optional[Sequence[str]] = None) -> None:
    args = parse_evaluation_args(args_list)

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"Dataset path not found: {dataset_path}")
        sys.exit(1)

    preextracted_root = Path(args.preextracted_dir)
    if not preextracted_root.exists():
        print(f"Pre-extracted directory not found: {preextracted_root}")
        sys.exit(1)

    selection = CaseSelection(
        split=args.split,
        start_index=args.start_index,
        end_index=args.end_index,
        limit=args.limit
    )

    # k maps to answer_context_limit or result_limit override if provided
    result_limit = args.result_limit
    answer_context_limit = args.answer_context_limit
    if args.k is not None:
        if result_limit is None:
            result_limit = args.k
        if answer_context_limit is None:
            answer_context_limit = args.k

    options = EvaluationOptions(
        benchmark=args.benchmark,
        dataset_path=dataset_path,
        preextracted_root=preextracted_root,
        output_csv=Path(args.output),
        output_json=Path(args.output_json) if args.output_json else None,
        split=args.split,
        selection=selection,
        query_limit=args.query_limit,
        question_type=args.question_type,
        method=args.method,
        retrieval_depth=args.retrieval_depth,
        result_limit=result_limit,
        answer_context_limit=answer_context_limit,
        retrieval_only=args.retrieval_only,
        ingestion_mode=args.ingestion_mode,
        rendering_mode=args.rendering_mode,
        note_identity_version=args.note_identity_version,
        retrieval_mode=args.retrieval_mode,
        debug_diagnostics=args.debug_diagnostics
    )

    reader_api_key = resolve_evaluation_api_key(
        args.llm,
        explicit=args.api_key,
    )
    judge_provider = args.judge_llm or (
        "dummy" if args.llm == "dummy" else "openai"
    )
    judge_api_key = resolve_evaluation_api_key(
        judge_provider,
        explicit=args.judge_api_key,
    )
    runtime_options = {
        "llm": args.llm,
        "model": args.model,
        "api_key": reader_api_key,
        "url": args.url,
        "reading_method": args.reading_method,
        "judge_llm": args.judge_llm,
        "judge_model": args.judge_model,
        "judge_api_key": judge_api_key,
        "judge_url": args.judge_url,
    }

    try:
        results, profile, provenance = run_evaluation(options, runtime_options)
        
        # Serialization & outputs
        from .evaluation.serialization import evaluation_case_to_rows, write_result_csv, write_result_json
        from .evaluation.aggregation import aggregate_query_results

        # Retrieve result rows
        rows = []
        all_queries_flat = []
        k_val = args.k if args.k is not None else 5
        for case_res in results:
            all_queries_flat.extend(case_res.queries)
            rows.extend(evaluation_case_to_rows(case_res, k=k_val))

        # Enforce header columns ordering
        headers = list(profile.output_columns)
        for i in range(1, k_val + 1):
            headers.extend([f"file_{i}", f"score_{i}", f"session_{i}"])
        headers.append("error")

        # Write result CSV
        write_result_csv(rows, path=options.output_csv, columns=headers)
        print(f"\nResults successfully written to {options.output_csv}")

        # Write sidecar provenance JSON metadata (section 52)
        provenance_path = options.output_csv.parent / f"{options.output_csv.name}.metadata.json"
        if options.retrieval_only:
            answer_metadata = {"enabled": False}
        else:
            from .evaluation.answer_generation import get_answer_generation_settings

            resolved_reader_model = runtime_options.get("model") or (
                "gpt-4.1-mini"
                if runtime_options.get("llm") == "openai"
                else None
            )
            resolved_protocol = get_answer_generation_settings(
                options.benchmark,
                reading_method=runtime_options.get("reading_method"),
            ).protocol
            resolved_judge_provider = None
            resolved_judge_model = None
            if options.benchmark == "longmemeval":
                resolved_judge_provider = runtime_options.get("judge_llm") or (
                    "dummy" if runtime_options.get("llm") == "dummy" else "openai"
                )
                resolved_judge_model = runtime_options.get("judge_model") or (
                    "gpt-4o-2024-08-06"
                    if resolved_judge_provider == "openai"
                    else None
                )
            answer_metadata = {
                "enabled": True,
                "reader_provider": runtime_options.get("llm"),
                "reader_model": resolved_reader_model,
                "reading_method": resolved_protocol,
                "judge_provider": resolved_judge_provider,
                "judge_model": resolved_judge_model,
            }
        provenance_data = {
            "source": provenance.source,
            "method": provenance.method,
            "provider": provenance.provider,
            "model": provenance.model,
            "provenance_source": provenance.provenance_source,
            "source_identity": dict(provenance.source_identity),
            "method_identity": dict(provenance.method_identity),
            "continuation_history": {
                case_id: list(history)
                for case_id, history in provenance.continuation_history.items()
            },
            "answer_evaluation": answer_metadata,
        }
        temp_prov_path = provenance_path.with_suffix(".tmp")
        temp_prov_path.write_text(json.dumps(provenance_data, indent=2), encoding="utf-8")
        temp_prov_path.replace(provenance_path)
        print(f"Provenance metadata sidecar written to {provenance_path}")

        if options.output_json:
            write_result_json(results, path=options.output_json)
            print(f"JSON results written to {options.output_json}")

        # Print overall completion averages matching baseline summaries (section 39)
        num_processed = len(rows)
        if num_processed > 0:
            agg = aggregate_query_results(all_queries_flat)
            
            avg_r1 = agg.get("recall_at_1")
            avg_r3 = agg.get("recall_at_3")
            avg_r5 = agg.get("recall_at_5")

            r1_str = f"{avg_r1:.4f}" if avg_r1 is not None else "N/A"
            r3_str = f"{avg_r3:.4f}" if avg_r3 is not None else "N/A"
            r5_str = f"{avg_r5:.4f}" if avg_r5 is not None else "N/A"

            avg_mrr = agg.get("mrr", 0.0)
            avg_f1 = agg.get("answer_f1")
            avg_f1_str = f"{avg_f1:.4f}" if avg_f1 is not None else "N/A"
            avg_em = agg.get("answer_exact_match")
            avg_em_str = f"{avg_em:.4f}" if avg_em is not None else "N/A"
            avg_answer_score = agg.get("answer_primary_score")
            avg_answer_score_str = (
                f"{avg_answer_score:.4f}"
                if avg_answer_score is not None
                else "N/A"
            )

            print("\n" + "="*50)
            print(f"OFFLINE EVALUATION SUMMARY (N = {num_processed})")
            print("="*50)
            print(f"  Recall@1:        {r1_str}")
            print(f"  Recall@3:        {r3_str}")
            print(f"  Recall@5:        {r5_str}")
            print(f"  MRR:             {avg_mrr:.4f}")
            print(f"  Answer F1:       {avg_f1_str}")
            print(f"  Exact Match:     {avg_em_str}")
            print(f"  Official Answer Score: {avg_answer_score_str}")
            print("="*50)

    except ValueError as e:
        print(f"\n[Validation Error] {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n[Fatal Error] Evaluation failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
