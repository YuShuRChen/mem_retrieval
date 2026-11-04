"""Export the submission-era TagGraph-Stopwords ordering for paired QA.

This is a ranking-only compatibility experiment.  It applies the localized
TagGraph retriever with the 15%-document-frequency query-token filter and no
TF-IDF content weighting, then writes the note filenames expected by
``answer_ranked.py``.  A query manifest can restrict the run to exactly the
same questions used by another downstream-answer experiment.
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.benchmarks.bootstrap import get_builtin_adapter, register_builtin_adapters
from src.benchmarks.contracts import BenchmarkCase, BenchmarkQuery
from src.evaluations.benchmarking.evaluation_profiles import get_evaluation_profile
from src.evaluations.evaluation.retrievers.taggraph import TagGraphRetriever
from src.evaluations.evaluation.runner import BenchmarkEvaluationRunner


ROOT = Path(__file__).resolve().parents[5]
DEFAULT_DATASET = ROOT / "benchmark/longmemeval/longmemeval_s_cleaned.json"
DEFAULT_CORPUS_ROOT = (
    ROOT
    / "data/four_pass_ingestion/relation_hierarchy_v1/longmemeval/"
    "longmemeval_s_cleaned/tag_graph/openai/qwen3-small"
)


class FixedDate(date):
    current = date.today()

    @classmethod
    def today(cls) -> date:
        return cls.current


def _manifest_query_ids(path: Path | None) -> tuple[str, ...] | None:
    if path is None:
        return None
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8", newline="") as handle:
            rows = tuple(csv.DictReader(handle))
        values = tuple(str(row.get("query_id") or row.get("case_id") or "") for row in rows)
    else:
        values = tuple(
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    if not all(values):
        raise ValueError(f"query manifest contains a blank ID: {path}")
    if len(set(values)) != len(values):
        raise ValueError(f"query manifest contains duplicate IDs: {path}")
    return values


def _rank_case(
    payload: tuple[BenchmarkCase, BenchmarkQuery, str, int],
) -> Mapping[str, Any]:
    case, query, case_dir_string, depth = payload
    register_builtin_adapters()
    adapter = get_builtin_adapter("longmemeval")
    case_dir = Path(case_dir_string)
    profile = get_evaluation_profile("longmemeval")
    config = replace(
        profile.to_evaluation_config(),
        retrieval_depth=depth,
        result_limit=None,
        metric_cutoffs=(1, 3, 5, 8, 10, 12),
    )
    import src.methods.tag_graph.retrieval as retrieval_package

    FixedDate.current = max(interaction.note_date for interaction in case.interactions)
    retrieval_package.date = FixedDate
    runner = BenchmarkEvaluationRunner(
        adapter=adapter,
        retriever_factory=lambda *, case_dir: TagGraphRetriever(
            case_dir=case_dir,
            method_options={"use_tfidf": False},
        ),
        answer_generator=None,
        answer_scorer=None,
        config=config,
        log_fn=lambda _message: None,
    )
    result = runner.evaluate_case(
        case=case,
        queries=(query,),
        case_dir=case_dir,
        note_identity_version="role_aware_messages_v2",
    ).queries[0]
    gold_count = adapter.gold_relevance_count(query)
    returned_gold = sum(result.relevance_flags)
    return {
        "benchmark": "longmemeval_s_cleaned",
        "condition": "submission_taggraph_stopwords",
        "case_id": case.case_id,
        "query_id": query.query_id,
        "question_type": query.question_type,
        "question": query.question,
        "gold_source_units": gold_count,
        "results_returned": len(result.retrieved_notes),
        "returned_relevant_units": returned_gold,
        "mrr": result.reciprocal_rank,
        "hit_at_12": result.hit_at.get(12, 0.0),
        "recall_at_12": result.recall_at.get(12),
        "all_gold_at_12": (
            returned_gold >= gold_count if gold_count not in (None, 0) else None
        ),
        "ranked_note_ids": "|".join(
            note.filename for note in result.retrieved_notes
        ),
        "retrieved_source_ids": "|".join(
            note.source_id or note.filename for note in result.retrieved_notes
        ),
        "error": result.retrieval_error or "",
    }


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--corpus-root", type=Path, default=DEFAULT_CORPUS_ROOT)
    parser.add_argument("--query-manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--depth", type=int, default=12)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.depth < 1 or args.workers < 1:
        raise SystemExit("--depth and --workers must be positive")
    requested = _manifest_query_ids(args.query_manifest)
    register_builtin_adapters()
    adapter = get_builtin_adapter("longmemeval")
    cases = {case.case_id: case for case in adapter.load_cases(args.dataset)}
    queries = {query.query_id: query for query in adapter.load_queries(args.dataset)}
    selected_ids = requested or tuple(queries)
    if args.limit is not None:
        selected_ids = selected_ids[: args.limit]
    missing = [query_id for query_id in selected_ids if query_id not in queries]
    if missing:
        raise SystemExit("query IDs missing from dataset: " + ", ".join(missing))
    payloads = []
    for query_id in selected_ids:
        query = queries[query_id]
        case = cases[query.case_id]
        case_dir = args.corpus_root / case.case_id
        if not case_dir.is_dir():
            raise SystemExit(f"case directory is missing: {case_dir}")
        payloads.append((case, query, str(case_dir), args.depth))

    rows_by_query: dict[str, Mapping[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_rank_case, payload): payload[1].query_id for payload in payloads}
        for position, future in enumerate(as_completed(futures), start=1):
            query_id = futures[future]
            rows_by_query[query_id] = future.result()
            print(f"ranked {position}/{len(futures)} query={query_id}", flush=True)
    rows = [rows_by_query[query_id] for query_id in selected_ids]
    _write_csv(args.output, rows)
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
