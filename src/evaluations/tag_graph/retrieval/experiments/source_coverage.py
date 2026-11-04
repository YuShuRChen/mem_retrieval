"""Audit whether benchmark gold evidence is present in a TagGraph corpus.

This experiment does not retrieve or rank notes. It separates invalid or
missing benchmark annotations, source interactions that produced no indexed
note, exact answer-bearing interactions whose source text was not preserved,
and content markers that fail only because exact string matching is too strict.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from src.benchmarks.bootstrap import get_builtin_adapter, register_builtin_adapters
from src.benchmarks.contracts import (
    BenchmarkCase,
    BenchmarkInteraction,
    BenchmarkQuery,
    RetrievedNote,
)
from src.benchmarks.selection import CaseSelection, select_cases
from src.evaluations.evaluation.note_index import (
    build_note_source_index,
    expected_note_count,
)
from src.evaluations.evaluation.protocols import RawRetrievedItem
from src.evaluations.evaluation.runner import materialize_retrieved_note
from src.evaluations.evaluation.runtime import resolve_case_directory
from src.methods.tag_graph.token_comparison import comparison_tokens
from src.evaluations.tag_graph.retrieval.experiments.baselines import (
    DEFAULT_INGESTION_MODEL,
    INGESTION_MODELS,
)


ROOT = Path(__file__).resolve().parents[5]
DEFAULT_CORPUS_VERSION = "main"
DEFAULT_OUTPUT_DIR = (
    ROOT
    / "artifacts/evaluation_results/relation_hierarchy_v1/experiments/source_coverage"
)
BENCHMARKS = (
    "atant",
    "locomo",
    "longmemeval",
    "longmemeval_s_cleaned",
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
NUMBER_WORDS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}


@dataclass(frozen=True)
class BenchmarkPaths:
    dataset: Path
    corpus: Path


def _catalog(
    corpus_version: str,
    corpus_root: Path | None,
    ingestion_model: str = DEFAULT_INGESTION_MODEL,
) -> dict[str, BenchmarkPaths]:
    default_root = ROOT / "data/four_pass_ingestion"
    if corpus_root is not None:
        base = corpus_root
    elif corpus_version in {"", "main", "relation_hierarchy_v1"}:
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
    if benchmark != "longmemeval_s_cleaned":
        return True
    return len(_note_paths(case_dir)) == expected_note_count(case)


def _note_paths(case_dir: Path) -> tuple[Path, ...]:
    return tuple(
        sorted(
            path
            for path in case_dir.glob("*.md")
            if path.name != "ontology.md"
            and not path.name.lower().startswith("readme")
        )
    )


def _normalized_tokens(text: str) -> frozenset[str]:
    tokens = set(comparison_tokens(text))
    for word, number in NUMBER_WORDS.items():
        if word in tokens:
            tokens.add(number)
    return frozenset(tokens)


def _tokens_cover(markers: Iterable[str], text: str) -> bool:
    text_tokens = _normalized_tokens(text)
    for marker in markers:
        raw_tokens = re.findall(r"[^\W_]+", marker.casefold())
        if not raw_tokens:
            return False
        for raw_token in raw_tokens:
            forms = set(comparison_tokens(raw_token))
            number = NUMBER_WORDS.get(raw_token)
            if number is not None:
                forms.add(number)
            if not forms & text_tokens:
                return False
    return True


def _note_body(text: str) -> str:
    """Remove the generated tag header before auditing source content."""
    _header, separator, body = text.partition("\n")
    return body if separator else text


def _literal_markers_cover(markers: Iterable[str], text: str) -> bool:
    lowered = text.casefold()
    return all(marker.casefold() in lowered for marker in markers)


def _canonical_source_text(text: str) -> str:
    """Normalize only case and whitespace for a strict preservation check."""
    return " ".join(text.casefold().split())


def _source_text_is_preserved(source_text: str, note_text: str) -> bool:
    source = _canonical_source_text(source_text)
    return bool(source) and source in _canonical_source_text(note_text)


def _longmemeval_answer_texts(
    interaction: BenchmarkInteraction,
) -> tuple[str, ...]:
    """Return only source messages explicitly marked ``has_answer``."""
    answer_indices = tuple(interaction.metadata.get("answer_message_indices") or ())
    user_index = interaction.metadata.get("original_turn_index")
    assistant_index = interaction.metadata.get("original_assistant_index")
    texts: list[str] = []
    for index in answer_indices:
        if index == user_index and interaction.user_text:
            texts.append(interaction.user_text)
        if index == assistant_index and interaction.assistant_text:
            texts.append(interaction.assistant_text)
    return tuple(dict.fromkeys(texts))


def _exact_evidence_interactions(
    *,
    benchmark: str,
    case: BenchmarkCase,
    valid_gold_sources: frozenset[str],
) -> tuple[str, tuple[BenchmarkInteraction, ...]]:
    """Resolve the finest benchmark-provided positive evidence labels.

    LoCoMo labels dialogue turns directly. LongMemEval supplies session labels
    for ordinary relevance evaluation, while its source messages additionally
    carry ``has_answer`` labels. ATANT has answer markers but no source-turn
    annotations, so it is intentionally left to the separate content audit.
    """
    if benchmark == "locomo":
        return (
            "dialogue_turn_id",
            tuple(
                interaction
                for interaction in case.interactions
                if interaction.source_id in valid_gold_sources
            ),
        )
    if benchmark.startswith("longmemeval"):
        return (
            "message_has_answer",
            tuple(
                interaction
                for interaction in case.interactions
                if interaction.metadata.get("has_answer") is True
            ),
        )
    return "answer_marker_only", ()


def _exact_evidence_texts(
    benchmark: str,
    interaction: BenchmarkInteraction,
) -> tuple[str, ...]:
    if benchmark.startswith("longmemeval"):
        return _longmemeval_answer_texts(interaction)
    if benchmark == "locomo":
        values = [interaction.user_text]
        caption = interaction.metadata.get("blip_caption")
        if isinstance(caption, str):
            values.append(caption)
        return tuple(dict.fromkeys(value for value in values if value))
    return ()


def _audit_exact_evidence(
    *,
    benchmark: str,
    case: BenchmarkCase,
    valid_gold_sources: frozenset[str],
    source_index: Any,
    notes: Sequence[RetrievedNote],
) -> dict[str, Any]:
    basis, interactions = _exact_evidence_interactions(
        benchmark=benchmark,
        case=case,
        valid_gold_sources=valid_gold_sources,
    )
    if benchmark == "atant":
        return {
            "exact_evidence_basis": basis,
            "exact_evidence_status": "unsupported_no_source_label",
        }
    if not interactions:
        status = (
            "no_positive_message_label"
            if benchmark.startswith("longmemeval")
            else "no_gold_annotation"
        )
        return {
            "exact_evidence_basis": basis,
            "exact_evidence_status": status,
        }

    expected_ids = frozenset(item.interaction_id for item in interactions)
    note_names_by_interaction: dict[str, list[str]] = defaultdict(list)
    note_bodies: dict[str, str] = {}
    for note in notes:
        entry = source_index.resolve_filename(note.filename)
        if entry is None:
            continue
        note_names_by_interaction[entry.interaction_id].append(note.filename)
        note_bodies[note.filename] = _note_body(note.text)

    indexed_ids = frozenset(expected_ids & note_names_by_interaction.keys())
    missing_ids = expected_ids - indexed_ids
    expected_texts: list[tuple[str, str]] = []
    literal_preserved: list[tuple[str, str]] = []
    normalized_preserved: list[tuple[str, str]] = []
    for interaction in interactions:
        bodies = tuple(
            note_bodies[name]
            for name in note_names_by_interaction.get(interaction.interaction_id, ())
        )
        for text_index, source_text in enumerate(
            _exact_evidence_texts(benchmark, interaction), start=1
        ):
            key = (interaction.interaction_id, str(text_index))
            expected_texts.append(key)
            if any(source_text in body for body in bodies):
                literal_preserved.append(key)
            if any(_source_text_is_preserved(source_text, body) for body in bodies):
                normalized_preserved.append(key)

    note_recall = len(indexed_ids) / len(expected_ids)
    text_count = len(expected_texts)
    literal_recall = len(literal_preserved) / text_count if text_count else None
    normalized_recall = len(normalized_preserved) / text_count if text_count else None
    if missing_ids:
        status = "exact_evidence_note_not_indexed"
    elif normalized_recall is not None and normalized_recall < 1:
        status = "exact_evidence_text_not_preserved"
    elif text_count == 0:
        status = "exact_evidence_text_unavailable"
    else:
        status = "covered"

    note_names = tuple(
        name
        for interaction_id in sorted(expected_ids)
        for name in note_names_by_interaction.get(interaction_id, ())
    )
    return {
        "exact_evidence_basis": basis,
        "exact_evidence_status": status,
        "exact_evidence_interaction_count": len(expected_ids),
        "exact_evidence_interaction_ids": _pipe(expected_ids),
        "indexed_exact_evidence_interaction_ids": _pipe(indexed_ids),
        "missing_exact_evidence_interaction_ids": _pipe(missing_ids),
        "exact_evidence_note_filenames": _pipe(note_names),
        "any_exact_evidence_note_indexed": bool(indexed_ids),
        "all_exact_evidence_notes_indexed": expected_ids <= indexed_ids,
        "exact_evidence_note_recall": note_recall,
        "exact_evidence_text_count": text_count,
        "exact_evidence_texts_literal_preserved": len(literal_preserved),
        "all_exact_evidence_texts_literal_preserved": (
            len(literal_preserved) == text_count if text_count else None
        ),
        "exact_evidence_text_literal_recall": literal_recall,
        "exact_evidence_texts_normalized_preserved": len(normalized_preserved),
        "all_exact_evidence_texts_normalized_preserved": (
            len(normalized_preserved) == text_count if text_count else None
        ),
        "exact_evidence_text_normalized_recall": normalized_recall,
    }


def _pipe(values: Iterable[str]) -> str:
    return "|".join(sorted(set(values)))


def _gold_source_ids(query: BenchmarkQuery) -> frozenset[str]:
    values = query.relevance.source_ids or query.relevance.evidence_ids
    return frozenset(str(value) for value in values if str(value))


def _gold_session_ids(query: BenchmarkQuery) -> frozenset[str]:
    if query.benchmark == "longmemeval":
        return frozenset(query.relevance.source_ids)
    if query.benchmark == "locomo":
        return frozenset(
            str(value) for value in query.metadata.get("session_references", ())
        )
    return frozenset()


def _classify_issue(
    *,
    gold_source_ids: frozenset[str],
    invalid_source_ids: frozenset[str],
    missing_indexed_source_ids: frozenset[str],
    gold_count: int | None,
    strict_content_match: bool | None,
    normalized_content_match: bool | None,
) -> str:
    if gold_count == 0:
        return "no_gold_annotation"
    if invalid_source_ids:
        return "invalid_gold_source_id"
    if missing_indexed_source_ids:
        return "gold_source_not_indexed"
    if gold_source_ids:
        return "covered"
    if strict_content_match:
        return "covered"
    if normalized_content_match:
        return "exact_marker_mismatch"
    return "semantic_review_required"


def _audit_case(
    *,
    benchmark: str,
    split: str | None,
    adapter: Any,
    case: BenchmarkCase,
    queries: Sequence[BenchmarkQuery],
    case_dir: Path,
) -> list[dict[str, Any]]:
    source_index = build_note_source_index(
        case,
        note_identity_version=NOTE_IDENTITY_VERSIONS[benchmark],
    )
    paths = _note_paths(case_dir)
    notes = tuple(
        materialize_retrieved_note(
            RawRetrievedItem(filename=path.name, path=path, score=0.0),
            case_dir=case_dir,
            source_index=source_index,
            rank=rank,
        )
        for rank, path in enumerate(paths, start=1)
    )
    # Generated tag headers may contain benchmark answer words that are absent
    # from the preserved source message. Content coverage must inspect only the
    # note body or it can credit the tag generator for a false source match.
    note_texts = tuple(_note_body(note.text) for note in notes)
    source_ids_in_dataset = frozenset(
        interaction.source_id for interaction in case.interactions
    )
    indexed_source_ids = frozenset(
        note.source_id for note in notes if note.source_id is not None
    )
    sessions_by_source: dict[str, set[str]] = defaultdict(set)
    for entry in source_index.entries:
        if entry.session_id is not None:
            sessions_by_source[entry.source_id].add(entry.session_id)
    indexed_session_ids = frozenset(
        session_id
        for source_id in indexed_source_ids
        for session_id in sessions_by_source.get(source_id, ())
    )

    rows = []
    for query in queries:
        gold_sources = _gold_source_ids(query)
        valid_sources = gold_sources & source_ids_in_dataset
        invalid_sources = gold_sources - source_ids_in_dataset
        indexed_gold_sources = valid_sources & indexed_source_ids
        missing_indexed_sources = valid_sources - indexed_source_ids
        gold_sessions = _gold_session_ids(query)
        indexed_gold_sessions = gold_sessions & indexed_session_ids
        # This experiment's coarse annotation audit is source/session based.
        # Some adapters expose a finer note-level gold count for ranking, so
        # preserve the source count here instead of conflating the two units.
        gold_count = (
            len(gold_sources)
            if gold_sources
            else adapter.gold_relevance_count(query)
        )

        if query.relevance.expected_substrings:
            strict_content_match: bool | None = any(
                _literal_markers_cover(query.relevance.expected_substrings, text)
                for text in note_texts
            )
            normalized_content_match: bool | None = any(
                _tokens_cover(query.relevance.expected_substrings, text)
                for text in note_texts
            )
            normalized_answer_match: bool | None = any(
                _tokens_cover((query.gold_answer,), text) for text in note_texts
            )
        else:
            strict_content_match = None
            normalized_content_match = None
            normalized_answer_match = None

        issue = _classify_issue(
            gold_source_ids=gold_sources,
            invalid_source_ids=invalid_sources,
            missing_indexed_source_ids=missing_indexed_sources,
            gold_count=gold_count,
            strict_content_match=strict_content_match,
            normalized_content_match=normalized_content_match,
        )
        exact_evidence = _audit_exact_evidence(
            benchmark=benchmark,
            case=case,
            valid_gold_sources=valid_sources,
            source_index=source_index,
            notes=notes,
        )
        rows.append(
            {
                "benchmark": benchmark,
                "split": split or "all",
                "case_id": case.case_id,
                "query_id": query.query_id,
                "question_type": query.question_type,
                "question": query.question,
                "gold_answer": query.gold_answer,
                "indexed_notes": len(notes),
                "gold_source_count": gold_count,
                "gold_source_ids": _pipe(gold_sources),
                "valid_gold_source_ids": _pipe(valid_sources),
                "invalid_gold_source_ids": _pipe(invalid_sources),
                "indexed_gold_source_ids": _pipe(indexed_gold_sources),
                "missing_indexed_gold_source_ids": _pipe(missing_indexed_sources),
                "all_gold_source_ids_valid": (
                    not invalid_sources if gold_sources else None
                ),
                "any_gold_source_indexed": (
                    bool(indexed_gold_sources) if gold_sources else None
                ),
                "all_valid_gold_sources_indexed": (
                    valid_sources <= indexed_source_ids if valid_sources else None
                ),
                "gold_session_ids": _pipe(gold_sessions),
                "indexed_gold_session_ids": _pipe(indexed_gold_sessions),
                "all_gold_sessions_indexed": (
                    gold_sessions <= indexed_session_ids if gold_sessions else None
                ),
                "strict_content_marker_match": strict_content_match,
                "normalized_content_marker_match": normalized_content_match,
                "normalized_gold_answer_match": normalized_answer_match,
                "issue": issue,
                **exact_evidence,
            }
        )
    return rows


def evaluate(
    *,
    benchmarks: tuple[str, ...],
    corpus_version: str,
    corpus_root: Path | None,
    case_limit: int | None,
    query_limit: int | None,
    ingestion_model: str = DEFAULT_INGESTION_MODEL,
) -> tuple[list[dict[str, Any]], dict[str, BenchmarkPaths]]:
    register_builtin_adapters()
    catalog = _catalog(corpus_version, corpus_root, ingestion_model)
    rows = []
    for benchmark in benchmarks:
        paths = catalog[benchmark]
        if not paths.dataset.is_file():
            raise FileNotFoundError(f"Dataset is missing: {paths.dataset}")
        if not paths.corpus.is_dir():
            raise FileNotFoundError(f"Corpus is missing: {paths.corpus}")
        adapter = get_builtin_adapter(_adapter_benchmark(benchmark))
        splits: tuple[str | None, ...] = (
            ATANT_SPLITS if benchmark == "atant" else (None,)
        )
        for split in splits:
            cases = tuple(
                select_cases(
                    adapter.load_cases(paths.dataset, split=split),
                    CaseSelection(split=split, limit=case_limit),
                )
            )
            selected = {case.case_id for case in cases}
            queries = [
                query
                for query in adapter.load_queries(paths.dataset, split=split)
                if query.case_id in selected
            ]
            if query_limit is not None:
                queries = queries[:query_limit]
            by_case: dict[str, list[BenchmarkQuery]] = defaultdict(list)
            for query in queries:
                by_case[query.case_id].append(query)
            for case in cases:
                case_queries = by_case.get(case.case_id, ())
                if not case_queries:
                    continue
                case_dir = resolve_case_directory(paths.corpus, case, adapter)
                if not case_dir.is_dir():
                    raise FileNotFoundError(
                        f"Corpus case directory is missing: {case_dir}"
                    )
                if not _case_is_complete(benchmark, case, case_dir):
                    continue
                rows.extend(
                    _audit_case(
                        benchmark=benchmark,
                        split=split,
                        adapter=adapter,
                        case=case,
                        queries=case_queries,
                        case_dir=case_dir,
                    )
                )
    rows.sort(
        key=lambda row: (
            row["benchmark"], row["split"], row["case_id"], row["query_id"]
        )
    )
    return rows, catalog


def _mean_boolean(values: Iterable[bool | None]) -> float | None:
    present = [value for value in values if value is not None]
    if not present:
        return None
    return sum(bool(value) for value in present) / len(present)


def _mean_optional(values: Iterable[float | int | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    if not present:
        return None
    return sum(present) / len(present)


def _summarize(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["benchmark"]), str(row["split"]))].append(row)
    summaries = []
    for (benchmark, split), group in sorted(grouped.items()):
        issues = Counter(str(row["issue"]) for row in group)
        summaries.append(
            {
                "benchmark": benchmark,
                "split": split,
                "queries": len(group),
                "queries_with_gold_source_ids": sum(
                    bool(row["gold_source_ids"]) for row in group
                ),
                "all_gold_source_ids_valid": _mean_boolean(
                    row["all_gold_source_ids_valid"] for row in group
                ),
                "any_gold_source_indexed": _mean_boolean(
                    row["any_gold_source_indexed"] for row in group
                ),
                "all_valid_gold_sources_indexed": _mean_boolean(
                    row["all_valid_gold_sources_indexed"] for row in group
                ),
                "all_gold_sessions_indexed": _mean_boolean(
                    row["all_gold_sessions_indexed"] for row in group
                ),
                "strict_content_marker_match": _mean_boolean(
                    row["strict_content_marker_match"] for row in group
                ),
                "normalized_content_marker_match": _mean_boolean(
                    row["normalized_content_marker_match"] for row in group
                ),
                "queries_with_exact_evidence_labels": sum(
                    bool(row.get("exact_evidence_interaction_count")) for row in group
                ),
                "any_exact_evidence_note_indexed": _mean_boolean(
                    row.get("any_exact_evidence_note_indexed") for row in group
                ),
                "all_exact_evidence_notes_indexed": _mean_boolean(
                    row.get("all_exact_evidence_notes_indexed") for row in group
                ),
                "mean_exact_evidence_note_recall": _mean_optional(
                    row.get("exact_evidence_note_recall") for row in group
                ),
                "all_exact_evidence_texts_literal_preserved": _mean_boolean(
                    row.get("all_exact_evidence_texts_literal_preserved")
                    for row in group
                ),
                "mean_exact_evidence_text_literal_recall": _mean_optional(
                    row.get("exact_evidence_text_literal_recall") for row in group
                ),
                "all_exact_evidence_texts_normalized_preserved": _mean_boolean(
                    row.get("all_exact_evidence_texts_normalized_preserved")
                    for row in group
                ),
                "mean_exact_evidence_text_normalized_recall": _mean_optional(
                    row.get("exact_evidence_text_normalized_recall") for row in group
                ),
                "covered": issues["covered"],
                "invalid_gold_source_id": issues["invalid_gold_source_id"],
                "gold_source_not_indexed": issues["gold_source_not_indexed"],
                "exact_marker_mismatch": issues["exact_marker_mismatch"],
                "semantic_review_required": issues["semantic_review_required"],
                "no_gold_annotation": issues["no_gold_annotation"],
                "exact_evidence_note_not_indexed": sum(
                    row.get("exact_evidence_status") == "exact_evidence_note_not_indexed"
                    for row in group
                ),
                "exact_evidence_text_not_preserved": sum(
                    row.get("exact_evidence_status") == "exact_evidence_text_not_preserved"
                    for row in group
                ),
                "no_positive_message_label": sum(
                    row.get("exact_evidence_status") == "no_positive_message_label"
                    for row in group
                ),
            }
        )
    return summaries


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _format(value: Any) -> str:
    if value is None or value == "":
        return "—"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _write_summary(path: Path, summaries: Sequence[Mapping[str, Any]]) -> None:
    columns = (
        "benchmark",
        "split",
        "queries",
        "all_gold_source_ids_valid",
        "all_valid_gold_sources_indexed",
        "all_gold_sessions_indexed",
        "strict_content_marker_match",
        "normalized_content_marker_match",
        "queries_with_exact_evidence_labels",
        "all_exact_evidence_notes_indexed",
        "mean_exact_evidence_note_recall",
        "all_exact_evidence_texts_literal_preserved",
        "mean_exact_evidence_text_literal_recall",
        "all_exact_evidence_texts_normalized_preserved",
        "mean_exact_evidence_text_normalized_recall",
        "invalid_gold_source_id",
        "gold_source_not_indexed",
        "exact_evidence_note_not_indexed",
        "exact_evidence_text_not_preserved",
        "no_positive_message_label",
        "exact_marker_mismatch",
        "semantic_review_required",
        "no_gold_annotation",
    )
    lines = [
        "# Gold-source and answer-presence audit",
        "",
        "This experiment performs no retrieval or ranking.",
        "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    lines.extend(
        "| " + " | ".join(_format(row.get(column)) for column in columns) + " |"
        for row in summaries
    )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_head() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark",
        action="append",
        choices=BENCHMARKS,
        help="Repeat to select benchmarks; defaults to all three.",
    )
    parser.add_argument(
        "--ingestion-model", choices=INGESTION_MODELS, default=DEFAULT_INGESTION_MODEL
    )
    parser.add_argument("--corpus-version", default=DEFAULT_CORPUS_VERSION)
    parser.add_argument("--corpus-root", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--query-limit", type=int)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Audit one case and at most five queries per benchmark condition.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be positive")
    if args.query_limit is not None and args.query_limit < 1:
        raise SystemExit("--query-limit must be positive")
    benchmarks = tuple(args.benchmark or BENCHMARKS)
    rows, catalog = evaluate(
        benchmarks=benchmarks,
        corpus_version=args.corpus_version,
        corpus_root=args.corpus_root,
        case_limit=1 if args.smoke else args.limit,
        query_limit=5 if args.smoke else args.query_limit,
        ingestion_model=args.ingestion_model,
    )
    for row in rows:
        row["ingestion_model"] = args.ingestion_model
    summaries = _summarize(rows)
    for row in summaries:
        row["ingestion_model"] = args.ingestion_model
    exact_evidence_nonissues = {
        "covered",
        "unsupported_no_source_label",
        "no_positive_message_label",
        "no_gold_annotation",
    }
    issues = [
        row for row in rows
        if row["issue"] != "covered"
        or row.get("exact_evidence_status") not in exact_evidence_nonissues
    ]
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "summary.csv", summaries)
    _write_csv(output / "per_query.csv", rows)
    _write_csv(output / "issues.csv", issues)
    _write_summary(output / "summary.md", summaries)
    manifest = {
        "status": "smoke" if args.smoke else "complete",
        "experiment": "taggraph_source_coverage_v1",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_head(),
        "implementation_sha256": _sha256(Path(__file__).resolve()),
        "corpus_version": args.corpus_version,
        "ingestion_model": args.ingestion_model,
        "benchmarks": benchmarks,
        "queries": len(rows),
        "issues": len(issues),
        "datasets": {
            benchmark: {
                "path": str(catalog[benchmark].dataset),
                "sha256": _sha256(catalog[benchmark].dataset),
                "corpus": str(catalog[benchmark].corpus),
            }
            for benchmark in benchmarks
        },
        "summary": summaries,
    }
    (output / "run.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {"queries": len(rows), "issues": len(issues), "output": str(output)},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
