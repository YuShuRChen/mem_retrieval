"""Compare retrieval methods on original text or native memory documents.

Raw views are constructed directly from canonical benchmark interactions.
Native views retain the documents produced by their memory system. Both paths
use the same relevance and metric implementation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from src.benchmarks.adapter import BenchmarkAdapter
from src.benchmarks.bootstrap import get_builtin_adapter, register_builtin_adapters
from src.benchmarks.contracts import BenchmarkCase, BenchmarkQuery, RetrievedNote
from src.benchmarks.selection import CaseSelection, select_cases
from src.evaluations.evaluation.document_views import (
    RAW_DOCUMENT_VIEWS,
    build_document_view,
)
from src.evaluations.evaluation.method_registry import (
    get_method_spec,
    methods_for_kind,
    validate_method_view,
)
from src.evaluations.evaluation.note_index import expected_note_count
from src.evaluations.evaluation.retrievers.taggraph_documents import (
    TagGraphDocumentRetriever,
)
from src.evaluations.evaluation.runtime import resolve_case_directory
from src.methods.retrieval.contracts import RetrievalDocument
from src.methods.retrieval.factory import create_document_retriever


BENCHMARKS = ("atant", "locomo", "longmemeval", "longmemeval_s_cleaned")
DEFAULT_CUTOFFS = (1, 3, 5, 10, 20)
DOCUMENT_METHODS = methods_for_kind("document_retriever")
NATIVE_METHODS = methods_for_kind("native_memory_system")
IMPLEMENTED_METHODS = DOCUMENT_METHODS + NATIVE_METHODS
DOCUMENT_VIEWS = RAW_DOCUMENT_VIEWS + ("native",)


@dataclass(frozen=True)
class QueryRow:
    benchmark: str
    split: str
    method: str
    document_view: str
    case_id: str
    query_id: str
    relevant_documents: int
    reciprocal_rank: float
    first_relevant_rank: int | None
    retrieved_documents: int
    hit_at: dict[int, float]
    recall_at: dict[int, float]


def _adapter_name(benchmark: str) -> str:
    return "longmemeval" if benchmark == "longmemeval_s_cleaned" else benchmark


def _identity_variants(value: str) -> frozenset[str]:
    variants = {value}
    if value.startswith("session_") and ":" in value:
        variants.add(value.split(":", 1)[1])
    return frozenset(variants)


def document_is_relevant(
    *,
    adapter: BenchmarkAdapter,
    query: BenchmarkQuery,
    document: RetrievalDocument,
) -> bool:
    """Delegate relevance to the benchmark adapter for every provenance ID."""

    # Current adapters inspect text plus at most one of source_id or
    # interaction_id. Probe each provenance identifier independently so a
    # grouped session remains linear in its number of turns.
    probes = (
        ((None, None),)
        + tuple((source_id, None) for source_id in document.source_ids)
        + tuple((None, interaction_id) for interaction_id in document.interaction_ids)
    )
    for source_id, interaction_id in probes:
        note = RetrievedNote(
            filename=document.document_id,
            path=Path(document.document_id),
            rank=1,
            score=0.0,
            text=document.text,
            source_id=source_id,
            metadata={
                **document.metadata,
                "interaction_id": interaction_id,
                "session_id": document.session_id,
                "source_ids": document.source_ids,
                "interaction_ids": document.interaction_ids,
            },
        )
        if adapter.is_relevant(query, note):
            return True

    # Keep exact-ID membership usable for adapters whose historical relevance
    # method only accepted one identifier at a time.
    evidence = {
        variant
        for value in query.relevance.evidence_ids
        for variant in _identity_variants(value)
    }
    provenance = {
        variant
        for value in (*document.source_ids, *document.interaction_ids)
        for variant in _identity_variants(value)
    }
    return bool(evidence & provenance)


def evaluate_query(
    *,
    benchmark: str,
    split: str | None,
    method: str,
    document_view: str,
    adapter: BenchmarkAdapter,
    query: BenchmarkQuery,
    documents: Sequence[RetrievalDocument],
    ranked_document_ids: Sequence[str],
    cutoffs: Sequence[int],
) -> QueryRow:
    by_id = {document.document_id: document for document in documents}
    relevant_ids = {
        document.document_id
        for document in documents
        if document_is_relevant(adapter=adapter, query=query, document=document)
    }
    flags = [document_id in relevant_ids for document_id in ranked_document_ids]
    first_rank = next((index for index, flag in enumerate(flags, 1) if flag), None)
    hit_at = {
        cutoff: float(any(flags[:cutoff]))
        for cutoff in cutoffs
    }
    recall_at = {
        cutoff: (
            sum(flags[:cutoff]) / len(relevant_ids) if relevant_ids else 0.0
        )
        for cutoff in cutoffs
    }
    missing = set(ranked_document_ids) - by_id.keys()
    if missing:
        raise ValueError(f"Retriever returned unknown documents: {sorted(missing)}")
    return QueryRow(
        benchmark=benchmark,
        split=split or "all",
        method=method,
        document_view=document_view,
        case_id=query.case_id,
        query_id=query.query_id,
        relevant_documents=len(relevant_ids),
        reciprocal_rank=1.0 / first_rank if first_rank else 0.0,
        first_relevant_rank=first_rank,
        retrieved_documents=len(ranked_document_ids),
        hit_at=hit_at,
        recall_at=recall_at,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_condition(
    *,
    output_dir: Path,
    rows: Sequence[QueryRow],
    benchmark: str,
    split: str | None,
    dataset: Path,
    method: str,
    document_view: str,
    cutoffs: Sequence[int],
    case_count: int,
    corpus_root: Path | None,
    depth: int | None,
    note_identity_version: str | None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "benchmark", "split", "method", "document_view", "case_id",
        "query_id", "relevant_documents", "reciprocal_rank",
        "first_relevant_rank", "retrieved_documents",
        *(f"hit_at_{cutoff}" for cutoff in cutoffs),
        *(f"recall_at_{cutoff}" for cutoff in cutoffs),
    ]
    with (output_dir / "per_query.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            base = asdict(row)
            hit_at = base.pop("hit_at")
            recall_at = base.pop("recall_at")
            base.update({f"hit_at_{key}": value for key, value in hit_at.items()})
            base.update({f"recall_at_{key}": value for key, value in recall_at.items()})
            writer.writerow(base)

    evaluable = [row for row in rows if row.relevant_documents > 0]
    summary: dict[str, Any] = {
        "benchmark": benchmark,
        "split": split or "all",
        "method": method,
        "document_view": document_view,
        "cases": case_count,
        "queries": len(rows),
        "evaluable_queries": len(evaluable),
        "queries_without_relevant_document": len(rows) - len(evaluable),
        "mrr": (
            statistics.mean(row.reciprocal_rank for row in evaluable)
            if evaluable else None
        ),
    }
    for cutoff in cutoffs:
        summary[f"hit_at_{cutoff}"] = (
            statistics.mean(row.hit_at[cutoff] for row in evaluable)
            if evaluable else None
        )
        summary[f"recall_at_{cutoff}"] = (
            statistics.mean(row.recall_at[cutoff] for row in evaluable)
            if evaluable else None
        )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(dataset),
        "dataset_sha256": _sha256(dataset),
        "benchmark": benchmark,
        "split": split or "all",
        "method": method,
        "document_view": document_view,
        "depth": depth if depth is not None else "complete_index",
        "cutoffs": list(cutoffs),
        "note_identity_version": note_identity_version,
        "relevance_unit": "document",
        "source_representation": (
            "native_memory_system"
            if document_view == "native"
            else "canonical_original_interactions"
        ),
        "corpus_root": str(corpus_root) if corpus_root else None,
    }
    (output_dir / "run.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def run_condition(
    *,
    benchmark: str,
    dataset: Path,
    split: str | None,
    method: str,
    document_view: str,
    depth: int | None,
    cutoffs: Sequence[int],
    case_limit: int | None,
    query_limit: int | None,
    output_dir: Path,
    corpus_root: Path | None = None,
    note_identity_version: str | None = None,
) -> dict[str, Any]:
    method_spec = validate_method_view(method, document_view)
    if method_spec.kind == "native_memory_system" and corpus_root is None:
        raise ValueError(f"Method {method!r} requires --corpus-root")
    register_builtin_adapters()
    adapter = get_builtin_adapter(_adapter_name(benchmark))
    candidate_cases = tuple(
        select_cases(
            adapter.load_cases(dataset, split=split),
            CaseSelection(split=split, limit=None),
        )
    )
    all_queries = tuple(adapter.load_queries(dataset, split=split))
    query_case_ids = {query.case_id for query in all_queries}
    case_dirs = {}
    eligible_cases = []
    for case in candidate_cases:
        if case.case_id not in query_case_ids:
            continue
        if corpus_root is not None:
            case_dir = resolve_case_directory(corpus_root, case, adapter)
            if not case_dir.is_dir():
                continue
            if benchmark == "longmemeval_s_cleaned":
                note_count = sum(
                    1
                    for path in case_dir.glob("*.md")
                    if path.name.lower() not in {
                        "ontology.md", "manifest.md", "ingestion_manifest.md"
                    }
                    and not path.name.lower().startswith("readme")
                    and not path.name.startswith(".")
                )
                if note_count != expected_note_count(case):
                    continue
            case_dirs[case.case_id] = case_dir
        eligible_cases.append(case)
        if case_limit is not None and len(eligible_cases) >= case_limit:
            break
    cases = tuple(eligible_cases)

    selected = {case.case_id for case in cases}
    queries = [
        query
        for query in all_queries
        if query.case_id in selected
    ]
    if query_limit is not None:
        queries = queries[:query_limit]
    queries_by_case: dict[str, list[BenchmarkQuery]] = defaultdict(list)
    for query in queries:
        queries_by_case[query.case_id].append(query)

    rows: list[QueryRow] = []
    evaluated_cases = 0
    for case in cases:
        case_queries = queries_by_case.get(case.case_id, ())
        if not case_queries:
            continue
        if method_spec.kind == "document_retriever":
            documents = build_document_view(case, view=document_view)
            retriever = create_document_retriever(
                method=method,
                documents=documents,
            )
        else:
            options: dict[str, Any]
            if method == "tag_graph":
                options = {"use_tfidf": False}
            elif method == "tag_graph_tfidf":
                options = {"use_tfidf": True}
            elif method == "adaptive_graph":
                options = {"strategy": "adaptive"}
            else:
                raise ValueError(f"Native method is not wired: {method}")
            retriever = TagGraphDocumentRetriever(
                case=case,
                case_dir=case_dirs[case.case_id],
                method_options=options,
                note_identity_version=note_identity_version,
                reference_date=(
                    max(
                        interaction.note_date
                        for interaction in case.interactions
                    )
                    if case.interactions
                    else None
                ),
            )
            documents = tuple(retriever.documents.values())
        evaluated_cases += 1
        for query in case_queries:
            if documents:
                retrieval_depth = len(documents) if depth is None else depth
                hits = retriever.search(query.question, depth=retrieval_depth)
            else:
                hits = ()
            rows.append(
                evaluate_query(
                    benchmark=benchmark,
                    split=split,
                    method=method,
                    document_view=document_view,
                    adapter=adapter,
                    query=query,
                    documents=documents,
                    ranked_document_ids=[hit.document_id for hit in hits],
                    cutoffs=cutoffs,
                )
            )

    return _write_condition(
        output_dir=output_dir,
        rows=rows,
        benchmark=benchmark,
        split=split,
        dataset=dataset,
        method=method,
        document_view=document_view,
        cutoffs=cutoffs,
        case_count=evaluated_cases,
        corpus_root=corpus_root,
        depth=depth,
        note_identity_version=note_identity_version,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True, choices=BENCHMARKS)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--split")
    parser.add_argument(
        "--method", action="append", choices=IMPLEMENTED_METHODS,
        help=(
            "Repeat to compare several methods; defaults to BM25 and TF-IDF. "
            "Native methods require --corpus-root."
        ),
    )
    parser.add_argument(
        "--document-view", action="append", choices=DOCUMENT_VIEWS,
        help=(
            "Repeat to select representations. Defaults to each method's "
            "supported views."
        ),
    )
    parser.add_argument(
        "--corpus-root", type=Path,
        help=(
            "Prebuilt native-memory corpus root. When supplied, all methods "
            "use its available completed cases for a paired comparison."
        ),
    )
    parser.add_argument(
        "--note-identity-version",
        choices=("compact_v0", "reserved_slots_v1", "role_aware_messages_v2"),
    )
    parser.add_argument(
        "--depth", type=int,
        help="Maximum ranked documents. Defaults to the complete case index so MRR is exact.",
    )
    parser.add_argument("--cutoff", action="append", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--query-limit", type=int)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("artifacts/evaluation_results/retrieval_comparison"),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if not args.dataset.is_file():
        raise FileNotFoundError(f"Dataset is missing: {args.dataset}")
    if args.depth is not None and args.depth <= 0:
        raise ValueError("depth must be positive")
    cutoffs = tuple(sorted(set(args.cutoff or DEFAULT_CUTOFFS)))
    if not cutoffs or any(cutoff <= 0 for cutoff in cutoffs):
        raise ValueError("cutoffs must be positive")
    if args.depth is not None and args.depth < max(cutoffs):
        raise ValueError("depth must be at least the largest cutoff")
    methods = tuple(args.method or DOCUMENT_METHODS)

    summaries = []
    for method in methods:
        supported_views = get_method_spec(method).supported_document_views
        if args.document_view:
            views = tuple(
                view for view in args.document_view if view in supported_views
            )
            if not views:
                raise ValueError(
                    f"Method {method!r} supports {supported_views}, none of the "
                    f"requested views {tuple(args.document_view)}"
                )
        else:
            views = supported_views
        for view in views:
            condition_dir = args.output_dir / method / view
            summary = run_condition(
                benchmark=args.benchmark,
                dataset=args.dataset,
                split=args.split,
                method=method,
                document_view=view,
                depth=args.depth,
                cutoffs=cutoffs,
                case_limit=args.limit,
                query_limit=args.query_limit,
                output_dir=condition_dir,
                corpus_root=args.corpus_root,
                note_identity_version=args.note_identity_version,
            )
            summaries.append(summary)
            print(
                f"{method}/{view}: queries={summary['queries']} "
                f"mrr={summary['mrr']}",
                flush=True,
            )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summaries, indent=2) + "\n", encoding="utf-8"
    )
    if summaries:
        with (args.output_dir / "summary.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)


if __name__ == "__main__":
    main()
