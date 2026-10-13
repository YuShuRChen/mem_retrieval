"""Run retrieval-only evaluation on the relation-hierarchy v1 corpora.

This runner intentionally covers ATANT, LoCoMo, and LongMemEval oracle.  The
LongMemEval s-cleaned corpus is not part of its benchmark catalog.

Example:
    .venv/bin/python -m src.evaluations.run_relation_hierarchy_retrieval \
        --benchmark atant --method taggraph_localized --smoke
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
import time
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Callable

from src.benchmarks.bootstrap import get_builtin_adapter, register_builtin_adapters
from src.benchmarks.selection import CaseSelection, select_cases
from src.evaluations.benchmarking.evaluation_profiles import get_evaluation_profile
from src.evaluations.evaluation.aggregation import aggregate_query_results
from src.evaluations.evaluation.protocols import RawRetrievedItem
from src.evaluations.evaluation.retrievers.taggraph import TagGraphRetriever
from src.evaluations.evaluation.runner import BenchmarkEvaluationRunner
from src.evaluations.evaluation.runtime import resolve_case_directory
from src.evaluations.evaluation.serialization import (
    evaluation_case_to_rows,
    write_result_csv,
)


ROOT = Path(__file__).resolve().parents[2]
CORPUS_ROOT = (
    ROOT / "data/four_pass_ingestion/relation_hierarchy_v1"
)
OUTPUT_ROOT = ROOT / "artifacts/evaluation_results/relation_hierarchy_v1"

METHODS = (
    "bm25",
    "taggraph_localized",
    "taggraph_localized_tfidf",
    "taggraph_diffusion",
)
DEFAULT_METHODS = (
    "taggraph_localized",
    "taggraph_localized_tfidf",
    "taggraph_diffusion",
)
BENCHMARKS = ("atant", "locomo", "longmemeval")
ATANT_SPLITS = (
    "core",
    "stress_round_2",
    "stress_round_3",
    "stress_round_4",
    "stress_round_5",
)
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class BenchmarkPaths:
    dataset: Path
    corpus: Path


CATALOG = {
    "atant": BenchmarkPaths(
        dataset=ROOT / "benchmark/ATANT/atant-corpus.jsonl",
        corpus=CORPUS_ROOT / "atant/tag_graph/openai/qwen3-small",
    ),
    "locomo": BenchmarkPaths(
        dataset=ROOT / "benchmark/locomo/data/locomo10.json",
        corpus=CORPUS_ROOT / "locomo/locomo10/tag_graph/openai/qwen3-small",
    ),
    "longmemeval": BenchmarkPaths(
        dataset=ROOT / "benchmark/longmemeval/longmemeval_oracle.json",
        corpus=(
            CORPUS_ROOT
            / "longmemeval/longmemeval_oracle/tag_graph/openai/qwen3-small"
        ),
    ),
}
NOTE_IDENTITY_VERSIONS = {
    "atant": "compact_v0",
    "locomo": "compact_v0",
    "longmemeval": "role_aware_messages_v2",
}


class FixedDate(date):
    """Per-process date override used by localized retrieval recency scoring."""

    current = date.today()

    @classmethod
    def today(cls):
        return cls.current


def _tokens(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


class BM25Retriever:
    def __init__(self, case_dir: Path):
        try:
            from rank_bm25 import BM25Okapi
        except ImportError as exc:
            raise RuntimeError(
                "BM25 evaluation requires the optional rank-bm25 package"
            ) from exc
        self.paths = sorted(
            path for path in case_dir.glob("*.md") if path.name != "ontology.md"
        )
        corpus = [_tokens(path.read_text(encoding="utf-8")) for path in self.paths]
        self.index = BM25Okapi(corpus) if corpus else None

    def search(self, query: str, *, depth: int):
        if self.index is None:
            return []
        scores = self.index.get_scores(_tokens(query))
        ranked = sorted(
            zip(self.paths, scores),
            key=lambda item: (-float(item[1]), item[0].name),
        )[:depth]
        return [
            RawRetrievedItem(filename=path.name, score=float(score), path=path)
            for path, score in ranked
        ]


def _retriever_factory(method: str) -> Callable[..., Any]:
    if method == "bm25":
        return lambda *, case_dir: BM25Retriever(case_dir)
    if method == "taggraph_localized":
        return lambda *, case_dir: TagGraphRetriever(
            case_dir=case_dir, method_options={"use_tfidf": False}
        )
    if method == "taggraph_localized_tfidf":
        return lambda *, case_dir: TagGraphRetriever(
            case_dir=case_dir, method_options={"use_tfidf": True}
        )
    if method == "taggraph_diffusion":
        return lambda *, case_dir: TagGraphRetriever(
            case_dir=case_dir, method_options={"strategy": "adaptive"}
        )
    raise ValueError(f"Unknown retrieval method: {method}")


def _condition_name(benchmark: str, split: str | None, method: str) -> str:
    return f"{benchmark}_{split or 'all'}_qwen3-small_{method}"


def _validate_paths(benchmark: str) -> BenchmarkPaths:
    paths = CATALOG[benchmark]
    if not paths.dataset.is_file():
        raise FileNotFoundError(f"Dataset is missing: {paths.dataset}")
    if not paths.corpus.is_dir():
        raise FileNotFoundError(f"Ingested corpus is missing: {paths.corpus}")
    return paths


def run_condition(
    condition: tuple[str, str | None, str, int | None, int | None],
) -> dict[str, Any]:
    benchmark, split, method, case_limit, query_limit = condition
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    register_builtin_adapters()

    paths = _validate_paths(benchmark)
    adapter = get_builtin_adapter(benchmark)
    profile = get_evaluation_profile(benchmark)
    cases = select_cases(
        adapter.load_cases(paths.dataset, split=split),
        CaseSelection(split=split, limit=case_limit),
    )
    selected_case_ids = {case.case_id for case in cases}
    queries = [
        query
        for query in adapter.load_queries(paths.dataset, split=split)
        if query.case_id in selected_case_ids
    ]
    if query_limit is not None:
        queries = queries[:query_limit]

    queries_by_case: dict[str, list[Any]] = defaultdict(list)
    for query in queries:
        queries_by_case[query.case_id].append(query)

    runner = BenchmarkEvaluationRunner(
        adapter=adapter,
        retriever_factory=_retriever_factory(method),
        answer_generator=None,
        answer_scorer=None,
        config=profile.to_evaluation_config(),
    )

    results = []
    case_seconds = []
    import src.methods.tag_graph.retrieval as retrieval_package

    for case in cases:
        case_dir = resolve_case_directory(paths.corpus, case, adapter)
        if not case_dir.is_dir():
            continue
        case_queries = queries_by_case.get(case.case_id, [])
        if not case_queries:
            continue

        # Use the end of the case history rather than wall-clock time so that
        # recency-weighted retrieval is reproducible across evaluation dates.
        FixedDate.current = max(
            interaction.note_date for interaction in case.interactions
        )
        retrieval_package.date = FixedDate

        started = time.perf_counter()
        results.append(
            runner.evaluate_case(
                case=case,
                queries=case_queries,
                case_dir=case_dir,
                note_identity_version=NOTE_IDENTITY_VERSIONS[benchmark],
            )
        )
        case_seconds.append(time.perf_counter() - started)

    query_results = [query for result in results for query in result.queries]
    aggregate = dict(aggregate_query_results(query_results))
    aggregate.update(
        {
            "benchmark": benchmark,
            "dataset_variant": (
                "longmemeval_oracle" if benchmark == "longmemeval" else benchmark
            ),
            "split": split or "all",
            "extractor": "qwen3-small",
            "method": method,
            "cases": len(results),
            "questions": len(query_results),
            "mean_case_seconds": (
                statistics.mean(case_seconds) if case_seconds else None
            ),
            "median_case_seconds": (
                statistics.median(case_seconds) if case_seconds else None
            ),
            "recency_reference": "end_of_history",
            "corpus_root": str(paths.corpus.relative_to(ROOT)),
        }
    )

    output_name = _condition_name(benchmark, split, method)
    output_csv = OUTPUT_ROOT / f"{output_name}.csv"
    rows = [row for result in results for row in evaluation_case_to_rows(result, k=5)]
    headers = list(profile.output_columns)
    for index in range(1, 6):
        headers.extend([f"file_{index}", f"score_{index}", f"session_{index}"])
    headers.append("error")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    write_result_csv(rows, path=output_csv, columns=headers)
    output_csv.with_suffix(".summary.json").write_text(
        json.dumps(aggregate, indent=2) + "\n", encoding="utf-8"
    )
    return aggregate


def _conditions(
    benchmarks: tuple[str, ...],
    methods: tuple[str, ...],
    case_limit: int | None,
    query_limit: int | None,
) -> list[tuple[str, str | None, str, int | None, int | None]]:
    conditions = []
    for benchmark in benchmarks:
        splits: tuple[str | None, ...] = (
            ATANT_SPLITS if benchmark == "atant" else (None,)
        )
        for split in splits:
            for method in methods:
                conditions.append(
                    (benchmark, split, method, case_limit, query_limit)
                )
    return conditions


def _write_summary(rows: list[dict[str, Any]]) -> None:
    summary_json = OUTPUT_ROOT / "summary.json"
    merged: dict[tuple[str, str, str], dict[str, Any]] = {}
    if summary_json.is_file():
        for row in json.loads(summary_json.read_text(encoding="utf-8")):
            key = (row["benchmark"], row["split"], row["method"])
            merged[key] = row
    for row in rows:
        key = (row["benchmark"], row["split"], row["method"])
        merged[key] = row
    rows = list(merged.values())
    rows.sort(
        key=lambda row: (
            row["benchmark"], row["split"], row["method"]
        )
    )
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(
        json.dumps(rows, indent=2) + "\n", encoding="utf-8"
    )
    if rows:
        with (OUTPUT_ROOT / "summary.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark",
        action="append",
        choices=BENCHMARKS,
        help="Benchmark to run; repeat to select several. Defaults to all three.",
    )
    parser.add_argument(
        "--method",
        action="append",
        choices=METHODS,
        help=(
            "Retrieval method; repeat to select several. Defaults to the three "
            "TagGraph methods. BM25 requires the optional rank-bm25 package."
        ),
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--query-limit", type=int, default=None)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run one case and at most five queries per condition.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    benchmarks = tuple(args.benchmark or BENCHMARKS)
    methods = tuple(args.method or DEFAULT_METHODS)
    case_limit = 1 if args.smoke else args.limit
    query_limit = 5 if args.smoke else args.query_limit
    conditions = _conditions(
        benchmarks, methods, case_limit, query_limit
    )

    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(run_condition, condition): condition
            for condition in conditions
        }
        for index, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            rows.append(row)
            print(
                f"conditions {index}/{len(conditions)}: "
                f"{row['benchmark']} {row['split']} {row['method']} "
                f"questions={row['questions']} mrr={row['mrr']:.4f}",
                flush=True,
            )

    _write_summary(rows)


if __name__ == "__main__":
    main()
