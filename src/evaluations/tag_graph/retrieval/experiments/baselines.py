"""Baseline retrieval and indexed-source ceiling for TagGraph corpora.

The experiment is retrieval-only. It compares reference rankers against the
same frozen TagGraph corpus and audits whether every annotated gold source is
represented by an indexed note before assigning failures to ranking.

Run ``.venv/bin/python -m
src.evaluations.tag_graph.retrieval.experiments.baselines --help`` for the CLI.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import subprocess
import time
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from src.benchmarks.bootstrap import get_builtin_adapter, register_builtin_adapters
from src.benchmarks.contracts import (
    BenchmarkCase,
    BenchmarkQuery,
    QueryEvaluationResult,
    RetrievedNote,
)
from src.benchmarks.selection import CaseSelection, select_cases
from src.evaluations.benchmarking.evaluation_profiles import get_evaluation_profile
from src.evaluations.evaluation.note_index import build_note_source_index
from src.evaluations.evaluation.protocols import RawRetrievedItem
from src.evaluations.evaluation.retrievers.taggraph import TagGraphRetriever
from src.evaluations.evaluation.runner import (
    BenchmarkEvaluationRunner,
    materialize_retrieved_note,
)
from src.evaluations.evaluation.runtime import resolve_case_directory


ROOT = Path(__file__).resolve().parents[5]
DEFAULT_CORPUS_VERSION = "main"
DEFAULT_OUTPUT_DIR = (
    ROOT
    / "artifacts/evaluation_results/relation_hierarchy_v1/experiments/baselines"
)
BENCHMARKS = (
    "atant",
    "locomo",
    "longmemeval",
    "longmemeval_s_cleaned",
)
METHODS = (
    "random",
    "bm25",
    "taggraph_localized",
    "taggraph_localized_tfidf",
    "taggraph_diffusion",
)
ATANT_SPLITS = (
    "core",
    "stress_round_2",
    "stress_round_3",
    "stress_round_4",
    "stress_round_5",
)
NOTE_IDENTITY_VERSIONS = {
    "atant": "compact_v0",
    "locomo": "compact_v0",
    "longmemeval": "role_aware_messages_v2",
    "longmemeval_s_cleaned": "role_aware_messages_v2",
}
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class BenchmarkPaths:
    dataset: Path
    corpus: Path


@dataclass(frozen=True)
class LoadedCondition:
    benchmark: str
    split: str | None
    adapter: Any
    cases: tuple[BenchmarkCase, ...]
    queries_by_case: Mapping[str, tuple[BenchmarkQuery, ...]]
    case_dirs: Mapping[str, Path]


class FixedDate(date):
    """Date replacement used to make recency scoring reproducible."""

    current = date.today()

    @classmethod
    def today(cls) -> date:
        return cls.current


def _tokens(text: str) -> tuple[str, ...]:
    return tuple(TOKEN_PATTERN.findall(text.lower()))


def _note_paths(case_dir: Path) -> tuple[Path, ...]:
    return tuple(
        sorted(
            path
            for path in case_dir.glob("*.md")
            if path.name != "ontology.md"
            and not path.name.lower().startswith("readme")
        )
    )


class DeterministicRandomRetriever:
    """Stable random reference ordering without using relevance labels."""

    def __init__(self, case_dir: Path, *, seed: str):
        self.paths = _note_paths(case_dir)
        self.seed = seed

    def search(self, query: str, *, depth: int) -> Sequence[RawRetrievedItem]:
        ranked = sorted(
            self.paths,
            key=lambda path: hashlib.sha256(
                f"{self.seed}\0{query}\0{path.name}".encode("utf-8")
            ).digest(),
        )[:depth]
        return tuple(
            RawRetrievedItem(
                filename=path.name,
                path=path,
                score=float(len(ranked) - index),
                metadata={"reference": "deterministic_random"},
            )
            for index, path in enumerate(ranked)
        )


class BM25Retriever:
    """Small dependency-free Okapi BM25 reference implementation."""

    def __init__(
        self,
        case_dir: Path,
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ):
        if k1 <= 0:
            raise ValueError("k1 must be positive")
        if not 0 <= b <= 1:
            raise ValueError("b must be in [0, 1]")
        self.paths = _note_paths(case_dir)
        self.k1 = k1
        self.b = b
        self.documents = tuple(
            _tokens(path.read_text(encoding="utf-8")) for path in self.paths
        )
        self.term_counts = tuple(Counter(document) for document in self.documents)
        self.lengths = tuple(len(document) for document in self.documents)
        self.average_length = (
            statistics.mean(self.lengths) if self.lengths else 0.0
        )
        document_frequency: Counter[str] = Counter()
        for document in self.documents:
            document_frequency.update(set(document))
        count = len(self.documents)
        self.idf = {
            token: math.log(1 + (count - frequency + 0.5) / (frequency + 0.5))
            for token, frequency in document_frequency.items()
        }

    def search(self, query: str, *, depth: int) -> Sequence[RawRetrievedItem]:
        if not self.paths:
            return ()
        query_tokens = _tokens(query)
        scores = []
        for path, frequencies, length in zip(
            self.paths, self.term_counts, self.lengths
        ):
            score = 0.0
            length_ratio = length / self.average_length if self.average_length else 0
            for token in query_tokens:
                frequency = frequencies.get(token, 0)
                if not frequency:
                    continue
                denominator = frequency + self.k1 * (
                    1 - self.b + self.b * length_ratio
                )
                score += self.idf.get(token, 0.0) * (
                    frequency * (self.k1 + 1) / denominator
                )
            scores.append((path, score))
        ranked = sorted(scores, key=lambda item: (-item[1], item[0].name))[:depth]
        return tuple(
            RawRetrievedItem(filename=path.name, path=path, score=score)
            for path, score in ranked
        )


INGESTION_MODELS = ("qwen3-small", "gemma")
DEFAULT_INGESTION_MODEL = "qwen3-small"


def model_output_dir(base: Path, ingestion_model: str) -> Path:
    """Place a default experiment output beneath its ingestion-model directory."""
    return base.parent / ingestion_model / base.name


def _catalog(
    corpus_version: str,
    corpus_root: Path | None,
    ingestion_model: str = DEFAULT_INGESTION_MODEL,
) -> dict[str, BenchmarkPaths]:
    if ingestion_model not in INGESTION_MODELS:
        raise ValueError(f"unsupported ingestion model: {ingestion_model}")
    default_root = ROOT / "data/four_pass_ingestion"
    if corpus_root is not None:
        base = corpus_root
    elif corpus_version in {"", "main", "relation_hierarchy_v1"}:
        # `relation_hierarchy_v1` remains a compatibility alias for commands
        # recorded before the dataset was promoted and flattened.
        base = default_root
    else:
        base = default_root / corpus_version
    return {
        "atant": BenchmarkPaths(
            dataset=ROOT / "benchmark/ATANT/atant-corpus.jsonl",
            corpus=base / "atant/tag_graph/openai" / ingestion_model,
        ),
        "locomo": BenchmarkPaths(
            dataset=ROOT / "benchmark/locomo/data/locomo10.json",
            corpus=base / "locomo/locomo10/tag_graph/openai" / ingestion_model,
        ),
        "longmemeval": BenchmarkPaths(
            dataset=ROOT / "benchmark/longmemeval/longmemeval_oracle.json",
            corpus=(
                base
                / "longmemeval/longmemeval_oracle/tag_graph/openai"
                / ingestion_model
            ),
        ),
        "longmemeval_s_cleaned": BenchmarkPaths(
            dataset=ROOT / "benchmark/longmemeval/longmemeval_s_cleaned.json",
            corpus=(
                base
                / "longmemeval/longmemeval_s_cleaned/tag_graph/openai"
                / ingestion_model
            ),
        ),
    }


def _adapter_benchmark(benchmark: str) -> str:
    if benchmark == "longmemeval_s_cleaned":
        return "longmemeval"
    return benchmark


def _case_is_complete(
    benchmark: str,
    case: BenchmarkCase,
    case_dir: Path,
) -> bool:
    """Return whether a published case is eligible for evaluation.

    S-cleaned snapshots can contain directories for cases that are still being
    uploaded.  Its role-aware ingestion writes one note per normalized source
    interaction, so equality provides a deterministic completion boundary.
    Other benchmark corpora use different note construction contracts and are
    already published as complete.
    """
    if benchmark != "longmemeval_s_cleaned":
        return True
    return len(_note_paths(case_dir)) == len(case.interactions)


def _retriever_factory(
    method: str,
    *,
    random_seed: str,
) -> Callable[..., Any]:
    if method == "random":
        return lambda *, case_dir: DeterministicRandomRetriever(
            case_dir, seed=random_seed
        )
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
    raise ValueError(f"Unknown method: {method}")


def _condition_name(benchmark: str, split: str | None) -> str:
    return f"{benchmark}:{split or 'all'}"


def _load_condition(
    *,
    benchmark: str,
    split: str | None,
    paths: BenchmarkPaths,
    case_limit: int | None,
    query_limit: int | None,
) -> LoadedCondition:
    if not paths.dataset.is_file():
        raise FileNotFoundError(f"Dataset is missing: {paths.dataset}")
    if not paths.corpus.is_dir():
        raise FileNotFoundError(f"Corpus is missing: {paths.corpus}")

    register_builtin_adapters()
    adapter = get_builtin_adapter(_adapter_benchmark(benchmark))
    cases = tuple(
        select_cases(
            adapter.load_cases(paths.dataset, split=split),
            CaseSelection(split=split, limit=case_limit),
        )
    )
    selected_case_ids = {case.case_id for case in cases}
    queries = [
        query
        for query in adapter.load_queries(paths.dataset, split=split)
        if query.case_id in selected_case_ids
    ]
    if query_limit is not None:
        queries = queries[:query_limit]
    grouped: dict[str, list[BenchmarkQuery]] = defaultdict(list)
    for query in queries:
        grouped[query.case_id].append(query)

    usable_cases = []
    case_dirs = {}
    for case in cases:
        if not grouped.get(case.case_id):
            continue
        case_dir = resolve_case_directory(paths.corpus, case, adapter)
        if not case_dir.is_dir():
            continue
        if not _case_is_complete(benchmark, case, case_dir):
            continue
        usable_cases.append(case)
        case_dirs[case.case_id] = case_dir

    return LoadedCondition(
        benchmark=benchmark,
        split=split,
        adapter=adapter,
        cases=tuple(usable_cases),
        queries_by_case={
            key: tuple(value)
            for key, value in grouped.items()
            if key in case_dirs
        },
        case_dirs=case_dirs,
    )


def _source_unit(note: RetrievedNote) -> str:
    return note.source_id or note.filename


def _gold_session_ids(query: BenchmarkQuery) -> frozenset[str]:
    if query.benchmark == "longmemeval":
        return frozenset(query.relevance.source_ids)
    if query.benchmark == "locomo":
        return frozenset(str(value) for value in query.metadata.get("session_references", ()))
    return frozenset()


def _audit_case_coverage(
    *,
    condition: LoadedCondition,
    case: BenchmarkCase,
) -> list[dict[str, Any]]:
    case_dir = condition.case_dirs[case.case_id]
    source_index = build_note_source_index(
        case,
        note_identity_version=NOTE_IDENTITY_VERSIONS[condition.benchmark],
    )
    notes = []
    for rank, path in enumerate(_note_paths(case_dir), start=1):
        notes.append(
            materialize_retrieved_note(
                RawRetrievedItem(filename=path.name, path=path, score=0.0),
                case_dir=case_dir,
                source_index=source_index,
                rank=rank,
            )
        )
    session_by_source = {
        entry.source_id: entry.session_id for entry in source_index.entries
    }
    indexed_source_units = {_source_unit(note) for note in notes}
    rows = []
    for query in condition.queries_by_case.get(case.case_id, ()):
        relevant_notes = [
            note for note in notes if condition.adapter.is_relevant(query, note)
        ]
        relevant_units = {_source_unit(note) for note in relevant_notes}
        relevant_sessions = {
            session_by_source.get(note.source_id or "")
            for note in relevant_notes
            if session_by_source.get(note.source_id or "") is not None
        }
        gold_count = condition.adapter.gold_relevance_count(query)
        gold_sessions = _gold_session_ids(query)
        rows.append(
            {
                "benchmark": condition.benchmark,
                "split": condition.split or "all",
                "case_id": case.case_id,
                "query_id": query.query_id,
                "question_type": query.question_type,
                "question": query.question,
                "indexed_notes": len(notes),
                "indexed_source_units": len(indexed_source_units),
                "gold_source_units": gold_count,
                "indexed_gold_source_units": len(relevant_units),
                "any_gold_source_indexed": (
                    bool(relevant_units) if gold_count != 0 else None
                ),
                "all_gold_sources_indexed": (
                    len(relevant_units) >= gold_count
                    if gold_count not in (None, 0)
                    else None
                ),
                "gold_sessions": len(gold_sessions) if gold_sessions else None,
                "indexed_gold_sessions": (
                    len(relevant_sessions & gold_sessions) if gold_sessions else None
                ),
                "any_gold_session_indexed": (
                    bool(relevant_sessions & gold_sessions) if gold_sessions else None
                ),
                "all_gold_sessions_indexed": (
                    gold_sessions <= relevant_sessions if gold_sessions else None
                ),
            }
        )
    return rows


def _relevant_units_at(
    result: QueryEvaluationResult,
    cutoff: int | None,
) -> int:
    pairs = zip(result.retrieved_notes, result.relevance_flags)
    if cutoff is not None:
        pairs = zip(
            result.retrieved_notes[:cutoff], result.relevance_flags[:cutoff]
        )
    return len({_source_unit(note) for note, relevant in pairs if relevant})


def _result_row(
    *,
    method: str,
    split: str,
    result: QueryEvaluationResult,
    gold_count: int | None,
    elapsed_seconds: float,
    cutoffs: tuple[int, ...],
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "benchmark": result.benchmark,
        "split": split,
        "method": method,
        "case_id": result.case_id,
        "query_id": result.query_id,
        "question_type": result.question_type,
        "question": result.question,
        "gold_source_units": gold_count,
        "results_returned": len(result.retrieved_notes),
        "returned_relevant_units": _relevant_units_at(result, None),
        "mrr": result.reciprocal_rank,
        "mrr_at_5": (
            result.reciprocal_rank
            if result.reciprocal_rank >= 1 / 5
            else 0.0
        ),
        "elapsed_seconds": elapsed_seconds,
        "retrieved_source_ids": "|".join(
            _source_unit(note) for note in result.retrieved_notes
        ),
        "error": result.retrieval_error or "",
    }
    for cutoff in cutoffs:
        relevant = _relevant_units_at(result, cutoff)
        row[f"hit_at_{cutoff}"] = result.hit_at.get(cutoff, 0.0)
        row[f"recall_at_{cutoff}"] = result.recall_at.get(cutoff)
        row[f"all_gold_at_{cutoff}"] = (
            relevant >= gold_count if gold_count not in (None, 0) else None
        )
    return row


def _oracle_row(
    coverage: Mapping[str, Any],
    *,
    cutoffs: tuple[int, ...],
) -> dict[str, Any]:
    indexed = int(coverage["indexed_gold_source_units"])
    gold = coverage["gold_source_units"]
    any_gold = indexed > 0
    row: dict[str, Any] = {
        "benchmark": coverage["benchmark"],
        "split": coverage["split"],
        "method": "indexed_oracle_ceiling",
        "case_id": coverage["case_id"],
        "query_id": coverage["query_id"],
        "question_type": coverage["question_type"],
        "question": coverage["question"],
        "gold_source_units": gold,
        "results_returned": min(indexed, max(cutoffs)),
        "returned_relevant_units": indexed,
        "mrr": 1.0 if any_gold else 0.0,
        "mrr_at_5": 1.0 if any_gold else 0.0,
        "elapsed_seconds": 0.0,
        "retrieved_source_ids": "",
        "error": "",
    }
    for cutoff in cutoffs:
        found = min(indexed, cutoff)
        row[f"hit_at_{cutoff}"] = 1.0 if found else 0.0
        row[f"recall_at_{cutoff}"] = (
            found / gold if gold not in (None, 0) else None
        )
        row[f"all_gold_at_{cutoff}"] = (
            indexed >= gold and gold <= cutoff
            if gold not in (None, 0)
            else None
        )
    return row


def _mean(values: Iterable[float | int | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    return statistics.mean(present) if present else None


def _summarize(
    rows: list[dict[str, Any]],
    coverage_rows: list[dict[str, Any]],
    *,
    cutoffs: tuple[int, ...],
) -> list[dict[str, Any]]:
    coverage_by_condition: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in coverage_rows:
        coverage_by_condition[(row["benchmark"], row["split"])].append(row)
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["benchmark"], row["split"], row["method"])].append(row)

    summaries = []
    for (benchmark, split, method), group in sorted(grouped.items()):
        successful = [row for row in group if not row["error"]]
        evaluable = [
            row for row in successful if row["gold_source_units"] != 0
        ]
        coverage = coverage_by_condition[(benchmark, split)]
        summary: dict[str, Any] = {
            "benchmark": benchmark,
            "split": split,
            "method": method,
            "queries": len(group),
            "successful_queries": len(successful),
            "evaluable_queries": len(evaluable),
            "failed_queries": len(group) - len(successful),
            "source_coverage_evaluable_queries": sum(
                row["gold_source_units"] not in (None, 0) for row in coverage
            ),
            "all_gold_source_coverage": _mean(
                row["all_gold_sources_indexed"] for row in coverage
            ),
            "any_gold_source_coverage": _mean(
                row["any_gold_source_indexed"] for row in coverage
            ),
            "all_gold_session_coverage": _mean(
                row["all_gold_sessions_indexed"] for row in coverage
            ),
            "any_gold_session_coverage": _mean(
                row["any_gold_session_indexed"] for row in coverage
            ),
            "mean_indexed_notes": _mean(row["indexed_notes"] for row in coverage),
            "mean_results_returned": _mean(
                row["results_returned"] for row in evaluable
            ),
            "mrr": _mean(row["mrr"] for row in evaluable),
            "mrr_at_5": _mean(row["mrr_at_5"] for row in evaluable),
            "mean_query_seconds": _mean(
                row["elapsed_seconds"] for row in evaluable
            ),
        }
        for cutoff in cutoffs:
            summary[f"hit_at_{cutoff}"] = _mean(
                row[f"hit_at_{cutoff}"] for row in evaluable
            )
            summary[f"recall_at_{cutoff}"] = _mean(
                row[f"recall_at_{cutoff}"] for row in evaluable
            )
            summary[f"all_gold_at_{cutoff}"] = _mean(
                row[f"all_gold_at_{cutoff}"] for row in evaluable
            )
        summaries.append(summary)
    return summaries


def run_condition(
    condition: tuple[
        str,
        str | None,
        str,
        str | None,
        str,
        tuple[str, ...],
        int | None,
        int | None,
        tuple[int, ...],
        str,
    ],
) -> dict[str, Any]:
    (
        benchmark,
        split,
        corpus_version,
        corpus_root_string,
        ingestion_model,
        methods,
        case_limit,
        query_limit,
        cutoffs,
        random_seed,
    ) = condition
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    corpus_root = Path(corpus_root_string) if corpus_root_string else None
    paths = _catalog(corpus_version, corpus_root, ingestion_model)[benchmark]
    loaded = _load_condition(
        benchmark=benchmark,
        split=split,
        paths=paths,
        case_limit=case_limit,
        query_limit=query_limit,
    )
    coverage_rows = [
        row
        for case in loaded.cases
        for row in _audit_case_coverage(condition=loaded, case=case)
    ]
    coverage_by_query = {
        (row["case_id"], row["query_id"]): row for row in coverage_rows
    }
    result_rows = [
        _oracle_row(row, cutoffs=cutoffs) for row in coverage_rows
    ]
    profile = get_evaluation_profile(_adapter_benchmark(benchmark))
    config = replace(
        profile.to_evaluation_config(),
        retrieval_depth=max(cutoffs),
        result_limit=None,
        metric_cutoffs=cutoffs,
    )

    import src.methods.tag_graph.retrieval as retrieval_package

    for method in methods:
        runner = BenchmarkEvaluationRunner(
            adapter=loaded.adapter,
            retriever_factory=_retriever_factory(
                method, random_seed=random_seed
            ),
            answer_generator=None,
            answer_scorer=None,
            config=config,
            log_fn=lambda _message: None,
        )
        for case in loaded.cases:
            case_dir = loaded.case_dirs[case.case_id]
            if case.interactions:
                FixedDate.current = max(
                    interaction.note_date for interaction in case.interactions
                )
                retrieval_package.date = FixedDate
            started = time.perf_counter()
            result = runner.evaluate_case(
                case=case,
                queries=loaded.queries_by_case.get(case.case_id, ()),
                case_dir=case_dir,
                note_identity_version=NOTE_IDENTITY_VERSIONS[benchmark],
            )
            elapsed = time.perf_counter() - started
            per_query_seconds = elapsed / len(result.queries) if result.queries else 0.0
            for query_result in result.queries:
                coverage = coverage_by_query[
                    (query_result.case_id, query_result.query_id)
                ]
                result_rows.append(
                    _result_row(
                        method=method,
                        split=split or "all",
                        result=query_result,
                        gold_count=coverage["gold_source_units"],
                        elapsed_seconds=per_query_seconds,
                        cutoffs=cutoffs,
                    )
                )
    return {
        "condition": _condition_name(benchmark, split),
        "dataset": str(paths.dataset),
        "corpus": str(paths.corpus),
        "coverage_rows": coverage_rows,
        "result_rows": result_rows,
        "cases": len(loaded.cases),
    }


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _format_metric(value: Any) -> str:
    if value is None or value == "":
        return "—"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _write_summary_markdown(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    columns = (
        "benchmark",
        "split",
        "method",
        "queries",
        "evaluable_queries",
        "all_gold_source_coverage",
        "any_gold_source_coverage",
        "mean_results_returned",
        "mrr_at_5",
        "hit_at_5",
        "recall_at_5",
        "all_gold_at_5",
    )
    lines = [
        "# Baseline retrieval and indexed-source ceiling",
        "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    lines.extend(
        "| " + " | ".join(_format_metric(row.get(column)) for column in columns) + " |"
        for row in rows
    )
    lines.extend(
        [
            "",
            "`indexed_oracle_ceiling` places every indexed relevant source first. ",
            "It is a source-coverage and ordering ceiling, not a deployable retriever.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_head() -> str | None:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return completed.stdout.strip() if completed.returncode == 0 else None


def _conditions(
    *,
    benchmarks: tuple[str, ...],
    corpus_version: str,
    corpus_root: Path | None,
    ingestion_model: str,
    methods: tuple[str, ...],
    case_limit: int | None,
    query_limit: int | None,
    cutoffs: tuple[int, ...],
    random_seed: str,
) -> list[tuple[Any, ...]]:
    conditions = []
    for benchmark in benchmarks:
        splits: tuple[str | None, ...] = (
            ATANT_SPLITS if benchmark == "atant" else (None,)
        )
        for split in splits:
            conditions.append(
                (
                    benchmark,
                    split,
                    corpus_version,
                    str(corpus_root) if corpus_root else None,
                    ingestion_model,
                    methods,
                    case_limit,
                    query_limit,
                    cutoffs,
                    random_seed,
                )
            )
    return conditions


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark",
        action="append",
        choices=BENCHMARKS,
        help="Repeat to select benchmarks; defaults to all three.",
    )
    parser.add_argument(
        "--method",
        action="append",
        choices=METHODS,
        help="Repeat to select methods; defaults to all reference and TagGraph methods.",
    )
    parser.add_argument("--ingestion-model", choices=INGESTION_MODELS, default=DEFAULT_INGESTION_MODEL)
    parser.add_argument("--corpus-version", default=DEFAULT_CORPUS_VERSION)
    parser.add_argument(
        "--corpus-root",
        type=Path,
        help="Override data/four_pass_ingestion/<corpus-version>.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--cutoff", type=int, action="append")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--query-limit", type=int)
    parser.add_argument("--random-seed", default="taggraph-baselines-v1")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run one case and at most five queries per benchmark condition.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.workers < 1:
        raise SystemExit("--workers must be positive")
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be positive")
    if args.query_limit is not None and args.query_limit < 1:
        raise SystemExit("--query-limit must be positive")
    cutoffs = tuple(sorted(set(args.cutoff or (1, 3, 5, 10))))
    if any(cutoff < 1 for cutoff in cutoffs):
        raise SystemExit("--cutoff values must be positive")
    benchmarks = tuple(args.benchmark or BENCHMARKS)
    methods = tuple(args.method or METHODS)
    case_limit = 1 if args.smoke else args.limit
    query_limit = 5 if args.smoke else args.query_limit
    conditions = _conditions(
        benchmarks=benchmarks,
        corpus_version=args.corpus_version,
        corpus_root=args.corpus_root,
        ingestion_model=args.ingestion_model,
        methods=methods,
        case_limit=case_limit,
        query_limit=query_limit,
        cutoffs=cutoffs,
        random_seed=args.random_seed,
    )

    outputs = []
    if args.workers == 1:
        for condition in conditions:
            output = run_condition(condition)
            outputs.append(output)
            print(
                f"completed {output['condition']}: cases={output['cases']} ",
                f"queries={len(output['coverage_rows'])}",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(run_condition, condition): condition for condition in conditions}
            for future in as_completed(futures):
                output = future.result()
                outputs.append(output)
                print(
                    f"completed {output['condition']}: cases={output['cases']} ",
                    f"queries={len(output['coverage_rows'])}",
                    flush=True,
                )

    coverage_rows = [row for output in outputs for row in output["coverage_rows"]]
    result_rows = [row for output in outputs for row in output["result_rows"]]
    coverage_rows.sort(key=lambda row: (row["benchmark"], row["split"], row["case_id"], row["query_id"]))
    result_rows.sort(key=lambda row: (row["benchmark"], row["split"], row["method"], row["case_id"], row["query_id"]))
    summaries = _summarize(result_rows, coverage_rows, cutoffs=cutoffs)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "summary.csv", summaries)
    _write_csv(output_dir / "per_query.csv", result_rows)
    _write_csv(output_dir / "source_coverage.csv", coverage_rows)
    _write_summary_markdown(output_dir / "summary.md", summaries)

    catalogs = _catalog(args.corpus_version, args.corpus_root, args.ingestion_model)
    datasets = {
        benchmark: {
            "path": str(catalogs[benchmark].dataset),
            "sha256": _sha256(catalogs[benchmark].dataset),
            "corpus": str(catalogs[benchmark].corpus),
        }
        for benchmark in benchmarks
    }
    run_manifest = {
        "status": "smoke" if args.smoke else "complete",
        "experiment": "taggraph_retrieval_baselines_v1",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_head(),
        "implementation_sha256": _sha256(Path(__file__).resolve()),
        "corpus_version": args.corpus_version,
        "ingestion_model": args.ingestion_model,
        "benchmarks": benchmarks,
        "methods": methods,
        "oracle_ceiling": "indexed relevant sources ordered first",
        "cutoffs": cutoffs,
        "ranking_depth": max(cutoffs),
        "random_seed": args.random_seed,
        "case_limit": case_limit,
        "query_limit": query_limit,
        "datasets": datasets,
        "conditions": [output["condition"] for output in outputs],
        "summary": summaries,
    }
    (output_dir / "run.json").write_text(
        json.dumps(run_manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {output_dir}", flush=True)


if __name__ == "__main__":
    main()
