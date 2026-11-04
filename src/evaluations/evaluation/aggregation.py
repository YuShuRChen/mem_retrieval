from typing import Any, Iterable, Mapping

from src.benchmarks.contracts import QueryEvaluationResult


def aggregate_query_results(
    results: Iterable[QueryEvaluationResult],
) -> Mapping[str, Any]:
    """Computes mean MRR, Hit@K, Recall@K, and QA metrics across valid query results."""
    results_list = list(results)
    retrieval_valid = [
        r for r in results_list
        if getattr(r, "retrieval_error", None) is None and (getattr(r, "error", None) is None or getattr(r, "answer_error", None) is not None)
    ]
    answer_valid = [
        r for r in results_list
        if getattr(r, "answer_error", None) is None and getattr(r, "error", None) is None
    ]
    
    total = len(results_list)
    success = len(retrieval_valid)
    failed = total - success

    agg = {
        "success_count": success,
        "failed_count": failed,
    }

    if retrieval_valid:
        avg_mrr = sum(r.reciprocal_rank for r in retrieval_valid) / len(retrieval_valid)
        agg["mrr"] = avg_mrr

        # Derive cutoffs from the first valid result's mapping
        cutoffs = sorted(list(retrieval_valid[0].hit_at.keys()))
        for c in cutoffs:
            avg_hit = sum(r.hit_at.get(c, 0.0) for r in retrieval_valid) / len(retrieval_valid)
            agg[f"hit_at_{c}"] = avg_hit

            recalls = [r.recall_at.get(c) for r in retrieval_valid if r.recall_at.get(c) is not None]
            if recalls:
                agg[f"recall_at_{c}"] = sum(recalls) / len(recalls)
            else:
                agg[f"recall_at_{c}"] = None
    else:
        agg["mrr"] = 0.0

    if answer_valid:
        f1s = [r.answer_f1 for r in answer_valid if r.answer_f1 is not None]
        if f1s:
            agg["answer_f1"] = sum(f1s) / len(f1s)
        else:
            agg["answer_f1"] = None

        ems = [r.answer_exact_match for r in answer_valid if r.answer_exact_match is not None]
        if ems:
            agg["answer_exact_match"] = sum(ems) / len(ems)
        else:
            agg["answer_exact_match"] = None

        primary_scores = [
            r.answer_primary_score
            for r in answer_valid
            if r.answer_primary_score is not None
        ]
        if primary_scores:
            agg["answer_primary_score"] = sum(primary_scores) / len(primary_scores)
        else:
            agg["answer_primary_score"] = None
    else:
        agg["answer_f1"] = None
        agg["answer_exact_match"] = None
        agg["answer_primary_score"] = None

    return agg


def aggregate_by_question_type(
    results: Iterable[QueryEvaluationResult],
) -> Mapping[str, Mapping[str, Any]]:
    """Groups query results by question_type and computes aggregates for each group."""
    by_type = {}
    for r in results:
        by_type.setdefault(r.question_type, []).append(r)

    return {q_type: aggregate_query_results(q_list) for q_type, q_list in by_type.items()}
