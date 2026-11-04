import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.benchmarks.contracts import EvaluationCaseResult, QueryEvaluationResult


def query_result_to_row(
    result: QueryEvaluationResult,
    k: int = 5,
) -> dict[str, Any]:
    """Serializes a QueryEvaluationResult to a production-compatible dictionary row."""
    # Base columns
    row = {
        "question_id": result.query_id,
        "question_type": result.question_type,
        "question": result.question,
        "predicted": result.predicted_answer,
        "gold": result.gold_answer,
        "recall_at_1": result.recall_at.get(1) if result.recall_at.get(1) is not None else "",
        "recall_at_3": result.recall_at.get(3) if result.recall_at.get(3) is not None else "",
        "recall_at_5": result.recall_at.get(5) if result.recall_at.get(5) is not None else "",
        "mrr": result.reciprocal_rank,
        "answer_f1": result.answer_f1 if result.answer_f1 is not None else "",
        "answer_em": result.answer_exact_match if result.answer_exact_match is not None else "",
        "answer_score": result.answer_primary_score if result.answer_primary_score is not None else "",
        "error": result.error or ""
    }

    # Add dynamic file_i, score_i, session_i columns
    for i in range(1, k + 1):
        idx = i - 1
        if idx < len(result.retrieved_notes):
            note = result.retrieved_notes[idx]
            row[f"file_{i}"] = note.filename
            row[f"score_{i}"] = f"{note.score:.4f}"
            row[f"session_{i}"] = note.source_id or ""
        else:
            row[f"file_{i}"] = ""
            row[f"score_{i}"] = ""
            row[f"session_{i}"] = ""

    # Merge metadata checking for collisions
    if "question_category" not in result.metadata and result.benchmark == "longmemeval":
        row["question_category"] = "single-session" if "single-session" in result.question_type else "multi-session"

    forbidden_keys = {
        "question_id", "question_type", "question", "predicted", "gold",
        "mrr", "predicted_answer", "error", "recall_at_1", "recall_at_3",
        "recall_at_5", "answer_f1", "answer_em", "answer_score"
    }
    for i in range(1, k + 1):
        forbidden_keys.update({f"file_{i}", f"score_{i}", f"session_{i}"})

    for key, value in result.metadata.items():
        if key in forbidden_keys:
            continue
        if isinstance(value, float):
            row[key] = f"{value:.4f}"
        elif value is None:
            row[key] = ""
        else:
            row[key] = value

    return row


def evaluation_case_to_rows(
    result: EvaluationCaseResult,
    k: int = 5,
) -> list[dict[str, Any]]:
    """Converts an EvaluationCaseResult to a list of row dicts."""
    return [query_result_to_row(q, k=k) for q in result.queries]


def write_result_csv(
    rows: Sequence[Mapping[str, Any]],
    *,
    path: Path,
    columns: Sequence[str],
) -> None:
    """Writes row dictionaries to a CSV file matching the specified column ordering atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(".tmp")
    with temp_path.open("w", encoding="utf-8", newline="") as f:
        # Use DictWriter to enforce the exact columns list and handle ordering
        writer = csv.DictWriter(f, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    temp_path.replace(path)


def write_result_json(
    results: Sequence[EvaluationCaseResult],
    *,
    path: Path,
) -> None:
    """Writes detailed results to a JSON file atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = []
    for case_res in results:
        case_dict = {
            "benchmark": case_res.benchmark,
            "case_id": case_res.case_id,
            "metrics": case_res.metrics,
            "queries": []
        }
        for q in case_res.queries:
            q_dict = {
                "query_id": q.query_id,
                "question": q.question,
                "gold": q.gold_answer,
                "predicted": q.predicted_answer,
                "reciprocal_rank": q.reciprocal_rank,
                "hit_at": q.hit_at,
                "recall_at": q.recall_at,
                "answer_f1": q.answer_f1,
                "answer_exact_match": q.answer_exact_match,
                "answer_primary_score": q.answer_primary_score,
                "error": q.error,
                "metadata": q.metadata
            }
            case_dict["queries"].append(q_dict)
        serialized.append(case_dict)

    temp_path = path.with_suffix(".tmp")
    with temp_path.open("w", encoding="utf-8") as f:
        json.dump(serialized, f, indent=2, sort_keys=True)
    temp_path.replace(path)
