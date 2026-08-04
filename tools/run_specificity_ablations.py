"""Script to run the 7 specificity-weighted retrieval ablations over ingested benchmark corpora."""

import argparse
import sys
import statistics
from pathlib import Path
from typing import Dict, List, Any

# Ensure repo root is in sys.path
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.evaluations.benchmark_bootstrap import register_builtin_adapters, get_builtin_adapter
from src.evaluations.benchmarking.contracts import RetrievedNote, QueryEvaluationResult
from src.evaluations.evaluation.retriever_factory import create_retriever_factory
from src.evaluations.evaluation.runner import (
    EvaluationConfig,
    materialize_retrieved_note,
)
from src.evaluations.evaluation.note_index import build_note_source_index
from src.evaluations.evaluation.retrieval_metrics import calculate_retrieval_metrics, reciprocal_rank, recall_at_k, hit_at_k
from src.evaluations.evaluation.runtime import resolve_case_directory, group_queries_by_case


ABLATION_MODES = [
    ("1. Baseline", "baseline"),
    ("2. Baseline (No Recency)", "no_recency"),
    ("3. Baseline (No Siblings)", "no_siblings"),
    ("4. Token-IDF Match", "token_idf_match"),
    ("5. Token IDF + Complete-Tag IDF", "complete_tag_idf"),
    ("6. IDF Weighting + Max Per Branch", "max_per_branch"),
    ("7. Full Proposed Specificity", "full_specificity"),
]


def evaluate_ablation(
    benchmark_name: str,
    dataset_path: Path,
    preextracted_dir: Path,
    mode: str,
    query_limit: int | None = None
) -> Dict[str, Any]:
    register_builtin_adapters()
    adapter = get_builtin_adapter(benchmark_name)
    cases = adapter.load_cases(dataset_path)
    queries = adapter.load_queries(dataset_path)

    if query_limit is not None:
        queries = queries[:query_limit]

    queries_by_case = group_queries_by_case(queries)
    retriever_factory = create_retriever_factory(method="tag_graph", method_options={"mode": mode, "debug_diagnostics": True})
    config = EvaluationConfig(retrieval_depth=20, metric_cutoffs=(1, 3, 5, 20), deduplicate_by_source_id=True)

    all_query_results = []
    first_gold_ranks = []
    category_results: Dict[str, List[QueryEvaluationResult]] = {}

    for case in cases:
        c_queries = queries_by_case.get(case.case_id, [])
        if not c_queries:
            continue

        c_dir = resolve_case_directory(preextracted_dir, case, adapter)
        if not c_dir.is_dir():
            continue

        retriever = retriever_factory(case_dir=c_dir)
        source_index = build_note_source_index(case)

        for query in c_queries:
            gold_paths = [str(e) for e in query.relevance.evidence_ids]
            # Execute retrieval
            raw_hits = retriever.search(query.question, depth=config.retrieval_depth)
            
            materialized = []
            for rank, item in enumerate(raw_hits, start=1):
                try:
                    m = materialize_retrieved_note(item, case_dir=c_dir, source_index=source_index, rank=rank)
                    materialized.append(m)
                except Exception:
                    continue

            relevance_flags = [adapter.is_relevant(query, m) for m in materialized]
            metrics = calculate_retrieval_metrics(
                materialized,
                relevance_flags,
                cutoffs=config.metric_cutoffs,
                gold_relevance_count=adapter.gold_relevance_count(query)
            )

            # First gold rank
            first_rank = None
            for idx, flag in enumerate(relevance_flags, start=1):
                if flag:
                    first_rank = idx
                    break
            if first_rank is not None:
                first_gold_ranks.append(first_rank)

            q_res = QueryEvaluationResult(
                benchmark=benchmark_name,
                case_id=query.case_id,
                query_id=query.query_id,
                question_type=query.question_type,
                question=query.question,
                gold_answer=query.gold_answer,
                predicted_answer="",
                reciprocal_rank=metrics["mrr"],
                hit_at=metrics.get("hit_at", {}),
                recall_at=metrics.get("recall_at", {}),
                retrieved_notes=tuple(materialized),
                relevance_flags=tuple(relevance_flags),
            )
            all_query_results.append(q_res)
            category_results.setdefault(query.question_type, []).append(q_res)

    # Compute overall metrics
    N_q = len(all_query_results)
    if N_q == 0:
        return {"count": 0}

    mrr = sum(q.reciprocal_rank for q in all_query_results) / N_q
    r5 = sum(q.recall_at.get(5, 0.0) or 0.0 for q in all_query_results) / N_q
    r20 = sum(q.recall_at.get(20, 0.0) or 0.0 for q in all_query_results) / N_q
    any_g5 = sum(q.hit_at.get(5, 0.0) for q in all_query_results) / N_q
    
    # all_gold_recall_at_5
    all_g5_count = 0
    for q in all_query_results:
        rec5 = q.recall_at.get(5, 0.0)
        if rec5 is not None and rec5 >= 1.0:
            all_g5_count += 1
    all_g5 = all_g5_count / N_q

    med_first_rank = statistics.median(first_gold_ranks) if first_gold_ranks else None

    # Category breakdown
    cat_summary = {}
    for cat, cat_q_list in category_results.items():
        c_N = len(cat_q_list)
        c_mrr = sum(q.reciprocal_rank for q in cat_q_list) / c_N
        c_r5 = sum(q.recall_at.get(5, 0.0) or 0.0 for q in cat_q_list) / c_N
        cat_summary[cat] = {"count": c_N, "mrr": c_mrr, "recall_5": c_r5}

    return {
        "count": N_q,
        "mrr": mrr,
        "recall_5": r5,
        "recall_20": r20,
        "median_first_gold_rank": med_first_rank,
        "any_gold_recall_5": any_g5,
        "all_gold_recall_5": all_g5,
        "category_summary": cat_summary
    }


def main():
    parser = argparse.ArgumentParser(description="Run retrieval ablation suite.")
    parser.add_argument("--benchmark", default="locomo", choices=["locomo", "longmemeval", "atant"])
    parser.add_argument("--dataset", required=True, help="Path to dataset file")
    parser.add_argument("--preextracted-dir", required=True, help="Pre-extracted case dir root")
    parser.add_argument("--limit", type=int, default=None, help="Query limit for fast evaluation")
    args = parser.parse_args()

    print(f"\n" + "="*80, flush=True)
    print(f"SPECIFICITY-WEIGHTED RETRIEVAL ABLATION SUITE ({args.benchmark.upper()})", flush=True)
    print("="*80, flush=True)
    print(f"{'Configuration':<35} | {'MRR':<8} | {'R@5':<8} | {'R@20':<8} | {'MedRank':<8} | {'AnyR@5':<8} | {'AllR@5':<8}", flush=True)
    print("-" * 92, flush=True)

    for label, mode in ABLATION_MODES:
        res = evaluate_ablation(args.benchmark, Path(args.dataset), Path(args.preextracted_dir), mode, query_limit=args.limit)
        if res.get("count", 0) == 0:
            print(f"{label:<35} | No valid queries evaluated.", flush=True)
            continue

        mrr_s = f"{res['mrr']:.4f}"
        r5_s = f"{res['recall_5']:.4f}"
        r20_s = f"{res['recall_20']:.4f}"
        med_s = f"{res['median_first_gold_rank']:.1f}" if res['median_first_gold_rank'] is not None else "N/A"
        any5_s = f"{res['any_gold_recall_5']:.4f}"
        all5_s = f"{res['all_gold_recall_5']:.4f}"

        print(f"{label:<35} | {mrr_s:<8} | {r5_s:<8} | {r20_s:<8} | {med_s:<8} | {any5_s:<8} | {all5_s:<8}", flush=True)

    print("="*92 + "\n", flush=True)


if __name__ == "__main__":
    main()
