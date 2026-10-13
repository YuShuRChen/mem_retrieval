"""Run canonical Experiment 5 at note, session, and hybrid retrieval units."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from src.benchmarks.contracts import BenchmarkCase, BenchmarkQuery, RetrievedNote
from src.evaluations.evaluation.note_index import build_note_source_index
from src.evaluations.evaluation.protocols import RawRetrievedItem
from src.evaluations.evaluation.runner import materialize_retrieved_note
from src.evaluations.tag_graph.retrieval.experiments.baselines import (
    ATANT_SPLITS,
    BENCHMARKS,
    DEFAULT_INGESTION_MODEL,
    INGESTION_MODELS,
    NOTE_IDENTITY_VERSIONS,
    BenchmarkPaths,
    LoadedCondition,
    _catalog,
    _load_condition,
    _note_paths,
)
from src.evaluations.tag_graph.retrieval.experiments.query_normalization import (
    CandidateUnit,
    LoadedCaseUnits,
    _git_head,
    _gold_units,
    _header_tag_text,
    _load_case_units,
    _manifest_identity,
    _sha256,
)
from src.evaluations.tag_graph.retrieval.experiments.ranking_features import (
    _combine_groups,
    _documents,
    _split,
)
from src.evaluations.tag_graph.retrieval.experiments.tag_text_fusion import _pipe
from src.methods.tag_graph.retrieval.features import build_session_features
from src.methods.tag_graph.retrieval.filtering import (
    FusedCandidate,
    SessionFilter,
    expand_candidates_by_facet,
    facet_candidate_ids,
    fuse_candidate_channels,
    infer_query_facets,
)
from src.methods.tag_graph.retrieval.neural_ranking import (
    DEFAULT_EMBEDDING_MODELS,
    DEFAULT_MODEL_CACHE,
    MultiFieldEmbeddingRanker,
    minmax_normalize,
)
from src.methods.tag_graph.retrieval.note_ranking import (
    add_session_prior,
    answer_bearing_score,
    pack_token_budget,
    rank_notes,
    temporal_support_score,
)
from src.methods.tag_graph.retrieval.ranking_signals import (
    RankingDocument,
    RankingSignalExtractor,
    normalize_signals,
    weighted_scores,
)
from src.methods.tag_graph.retrieval.tag_candidates import build_tag_nodes, candidate_sessions
from src.methods.tag_graph.retrieval.tag_matching import TAG_MATCHING_CONFIGS, rank_tag_matches


ROOT = Path(__file__).resolve().parents[5]
DEFAULT_CORPUS_VERSION = "main"
DEFAULT_OUTPUT_DIR = ROOT / "artifacts/evaluation_results/relation_hierarchy_v1/experiments/ranking"
DEFAULT_TOKEN_BUDGETS = (512, 1024, 2048, 4096)
DETERMINISTIC_WEIGHTS = _combine_groups(.25, .25, 0.0, .50, 0.0)
FIELD_MIXES: Mapping[str, Mapping[str, float]] = {
    "tags": {"tags": 1.0},
    "body": {"body": 1.0},
    "combined": {"combined": 1.0},
    "separate_tag75": {"tags": .75, "body": .25},
    "separate_equal": {"tags": .50, "body": .50},
    "separate_body75": {"tags": .25, "body": .75},
}


@dataclass(frozen=True)
class RankingCondition:
    name: str
    representation: str | None
    neural_weight: float
    strategy: str = "note_first"
    session_prior_weight: float = .25
    session_mode: str = "max"
    answer_weight: float = 0.0
    temporal_weight: float = 0.0
    family: str = "ranking"


@dataclass(frozen=True)
class NoteCase:
    notes: tuple[RetrievedNote, ...]
    note_units: LoadedCaseUnits
    session_units: LoadedCaseUnits
    documents: tuple[RankingDocument, ...]
    note_sessions: Mapping[str, str]
    notes_by_session: Mapping[str, tuple[str, ...]]
    note_sources: Mapping[str, str | None]


def build_conditions() -> tuple[RankingCondition, ...]:
    conditions = [RankingCondition("deterministic_note", None, 0.0, family="deterministic")]
    for representation in FIELD_MIXES:
        for weight in (.25, .50, .75, 1.0):
            conditions.append(RankingCondition(
                f"{representation}_neural{int(weight * 100)}_note",
                representation,
                weight,
                family="representation_weight",
            ))
        for strategy, prior in (
            ("session_first", .25),
            ("session_diverse", .25),
            ("hybrid", .25),
            ("hybrid", .50),
        ):
            suffix = f"_{int(prior * 100)}" if strategy == "hybrid" else ""
            conditions.append(RankingCondition(
                f"{representation}_neural25_{strategy}{suffix}",
                representation,
                .25,
                strategy=strategy,
                session_prior_weight=prior,
                family="retrieval_unit",
            ))
    for weight in (.50, .75, 1.0):
        for strategy, prior in (
            ("session_first", .25),
            ("session_diverse", .25),
            ("hybrid", .25),
            ("hybrid", .50),
        ):
            suffix = f"_{int(prior * 100)}" if strategy == "hybrid" else ""
            conditions.append(RankingCondition(
                f"combined_neural{int(weight * 100)}_{strategy}{suffix}",
                "combined",
                weight,
                strategy=strategy,
                session_prior_weight=prior,
                family="retrieval_unit_weight",
            ))
    for weight in (.25, .50, .75, 1.0):
        for prior in (.25, .50):
            conditions.append(RankingCondition(
                f"combined_neural{int(weight * 100)}_hybrid_{int(prior * 100)}_top3",
                "combined",
                weight,
                strategy="hybrid",
                session_prior_weight=prior,
                session_mode="top3_mean",
                family="session_aggregation",
            ))
    for representation in ("body", "separate_equal"):
        for strategy, prior in (("note_first", .25), ("hybrid", .25)):
            for answer_weight, temporal_weight, label in (
                (.10, 0.0, "answer10"),
                (.25, 0.0, "answer25"),
                (0.0, .10, "temporal10"),
                (.10, .10, "answer10_temporal10"),
            ):
                conditions.append(RankingCondition(
                    f"{representation}_neural25_{strategy}_{label}",
                    representation,
                    .25,
                    strategy=strategy,
                    session_prior_weight=prior,
                    answer_weight=answer_weight,
                    temporal_weight=temporal_weight,
                    family="structured_note",
                ))
    for answer_weight in (0.0, .10, .25):
        for temporal_weight in (0.0, .10, .25):
            if answer_weight == temporal_weight == 0.0:
                continue
            conditions.append(RankingCondition(
                (
                    "combined_neural50_hybrid_50"
                    f"_answer{int(answer_weight * 100)}"
                    f"_temporal{int(temporal_weight * 100)}"
                ),
                "combined",
                .50,
                strategy="hybrid",
                session_prior_weight=.50,
                answer_weight=answer_weight,
                temporal_weight=temporal_weight,
                family="selected_structured_note",
            ))
    return tuple(conditions)


def _mean(values: Iterable[float | int | bool | None]) -> float | None:
    clean = [float(value) for value in values if value is not None]
    return statistics.fmean(clean) if clean else None


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _cached_model_revision(model_name: str, cache_dir: Path) -> str | None:
    ref = cache_dir / f"models--{model_name.replace('/', '--')}" / "refs" / "main"
    return ref.read_text(encoding="utf-8").strip() if ref.is_file() else None


def _load_note_case(
    *, condition: LoadedCondition, case: BenchmarkCase
) -> NoteCase:
    case_dir = condition.case_dirs[case.case_id]
    source_index = build_note_source_index(
        case, note_identity_version=NOTE_IDENTITY_VERSIONS[condition.benchmark]
    )
    notes = tuple(
        materialize_retrieved_note(
            RawRetrievedItem(filename=path.name, path=path, score=0.0),
            case_dir=case_dir,
            source_index=source_index,
            rank=rank,
        )
        for rank, path in enumerate(_note_paths(case_dir), start=1)
    )
    entry_by_source = {entry.source_id: entry for entry in source_index.entries}
    note_sessions: dict[str, str] = {}
    notes_by_session: dict[str, list[str]] = defaultdict(list)
    for note in notes:
        entry = entry_by_source.get(note.source_id or "")
        if condition.benchmark == "atant":
            session_id = note.filename
        elif entry is not None and entry.session_id is not None:
            session_id = str(entry.session_id)
        else:
            raise ValueError(f"Cannot map indexed note {note.filename} to a source session")
        note_sessions[note.filename] = session_id
        notes_by_session[session_id].append(note.filename)
    note_units = LoadedCaseUnits(
        units=tuple(CandidateUnit(
            unit_id=note.filename,
            tag_text=_header_tag_text(note.text),
            notes=(note,),
        ) for note in notes),
        source_ids=frozenset(interaction.source_id for interaction in case.interactions),
        indexed_session_ids=frozenset(note_sessions.values()),
    )
    session_units = _load_case_units(condition=condition, case=case)
    documents = _documents(case, note_units)
    return NoteCase(
        notes=notes,
        note_units=note_units,
        session_units=session_units,
        documents=documents,
        note_sessions=note_sessions,
        notes_by_session={key: tuple(value) for key, value in notes_by_session.items()},
        note_sources={note.filename: note.source_id for note in notes},
    )


def _gold_notes(
    *,
    benchmark: str,
    query: BenchmarkQuery,
    case: NoteCase,
    adapter: Any,
) -> tuple[frozenset[str], str, tuple[str, ...]]:
    if benchmark == "atant":
        return _gold_units(
            benchmark=benchmark, query=query, loaded=case.note_units, adapter=adapter
        )
    annotated = frozenset(str(value) for value in (
        query.relevance.source_ids or query.relevance.evidence_ids
    ) if str(value))
    if not annotated:
        return frozenset(), "no_gold_annotation", ()
    invalid = tuple(sorted(annotated - case.note_units.source_ids))
    if invalid:
        return frozenset(), "invalid_gold_source_id", invalid
    gold = frozenset(
        note_id for note_id, source_id in case.note_sources.items()
        if source_id in annotated
    )
    if not gold:
        return frozenset(), "gold_note_not_indexed", tuple(sorted(annotated))
    return gold, "evaluable", ()


def _filter_case_query(
    query: str,
    *,
    features: Sequence[Any],
    nodes: Sequence[Any],
    body_filter: SessionFilter,
) -> Any:
    ranked_tags = rank_tag_matches(
        query,
        nodes,
        config=TAG_MATCHING_CONFIGS["wordnet_specificity"],
        limit=max(1, len(nodes)),
    )
    fused = fuse_candidate_channels(
        candidate_sessions(ranked_tags),
        body_filter.filter(query, mode="lexical", min_overlap=1),
        strategy="two_tier",
    )
    return expand_candidates_by_facet(
        fused,
        facet_candidate_ids(features, infer_query_facets(query)),
        max_base_candidates=0,
    )


def _note_provenance(
    candidate_ids: Sequence[str],
    note_sessions: Mapping[str, str],
    session_provenance: Mapping[str, FusedCandidate],
) -> dict[str, FusedCandidate]:
    output = {}
    for note_id in candidate_ids:
        source = session_provenance[note_sessions[note_id]]
        output[note_id] = FusedCandidate(
            session_id=note_id,
            matched_by_tags=source.matched_by_tags,
            matched_by_body=source.matched_by_body,
            matched_by_facet=source.matched_by_facet,
            tier=source.tier,
        )
    return output


def _mix_fields(
    normalized_fields: Mapping[str, Mapping[str, float]],
    weights: Mapping[str, float],
) -> dict[str, float]:
    ids = next(iter(normalized_fields.values())).keys() if normalized_fields else ()
    return {
        note_id: sum(weights[field] * normalized_fields[field][note_id] for field in weights)
        for note_id in ids
    }


def _compose_scores(
    deterministic: Mapping[str, float],
    representation: Mapping[str, float] | None,
    answer: Mapping[str, float],
    temporal: Mapping[str, float],
    condition: RankingCondition,
) -> dict[str, float]:
    if representation is None:
        base = dict(deterministic)
    else:
        base = {
            note_id: (1 - condition.neural_weight) * deterministic[note_id]
            + condition.neural_weight * representation[note_id]
            for note_id in deterministic
        }
    remaining = 1 - condition.answer_weight - condition.temporal_weight
    if remaining < 0:
        raise ValueError("auxiliary score weights exceed one")
    return {
        note_id: remaining * base[note_id]
        + condition.answer_weight * answer[note_id]
        + condition.temporal_weight * temporal[note_id]
        for note_id in base
    }


def selected_ranking_scores(
    condition: RankingCondition,
    *,
    deterministic: Mapping[str, float],
    normalized_fields: Mapping[str, Mapping[str, float]],
    answer: Mapping[str, float],
    temporal: Mapping[str, float],
    note_sessions: Mapping[str, str],
) -> dict[str, float]:
    """Return normalized scores preserving an Experiment 5 condition's order."""
    representations = {
        name: _mix_fields(normalized_fields, weights)
        for name, weights in FIELD_MIXES.items()
        if all(field in normalized_fields for field in weights)
    }
    composed = _compose_scores(
        deterministic,
        representations.get(condition.representation or ""),
        answer,
        temporal,
        condition,
    )
    if condition.strategy == "note_first":
        return minmax_normalize(composed)
    if condition.strategy == "hybrid":
        return minmax_normalize(add_session_prior(
            composed,
            note_sessions,
            weight=condition.session_prior_weight,
            mode=condition.session_mode,
        ))
    ranked = rank_notes(
        composed,
        note_sessions,
        strategy=condition.strategy,
        session_mode=condition.session_mode,
        session_prior_weight=condition.session_prior_weight,
    )
    return minmax_normalize({
        note_id: float(len(ranked) - rank)
        for rank, note_id in enumerate(ranked)
    })


def _ranking_metrics(ranked: Sequence[str], gold: frozenset[str]) -> dict[str, Any]:
    first = next((rank for rank, item in enumerate(ranked, 1) if item in gold), None)
    output: dict[str, Any] = {
        "first_gold_note_rank": first,
        "note_mrr_at_20": 1 / first if first is not None and first <= 20 else 0.0,
    }
    for cutoff in (1, 3, 5, 10, 20):
        selected = frozenset(ranked[:cutoff])
        output[f"note_hit_at_{cutoff}"] = bool(selected & gold)
        output[f"note_recall_at_{cutoff}"] = len(selected & gold) / len(gold) if gold else None
        output[f"note_every_gold_at_{cutoff}"] = gold <= selected if gold else None
    return output


def _session_metrics(
    ranked_notes: Sequence[str],
    note_sessions: Mapping[str, str],
    gold_sessions: frozenset[str],
) -> dict[str, Any]:
    order = tuple(dict.fromkeys(note_sessions[note_id] for note_id in ranked_notes))
    first = next((rank for rank, session in enumerate(order, 1) if session in gold_sessions), None)
    return {
        "first_gold_session_rank": first,
        "session_mrr_at_5": 1 / first if first is not None and first <= 5 else 0.0,
        "session_hit_at_5": bool(set(order[:5]) & gold_sessions),
    }


def _budget_metrics(
    ranked: Sequence[str],
    gold: frozenset[str],
    note_sessions: Mapping[str, str],
    token_counts: Mapping[str, int],
    budgets: Sequence[int],
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for budget in budgets:
        packed = pack_token_budget(ranked, token_counts, budget)
        selected = frozenset(packed)
        output[f"hit_tokens_{budget}"] = bool(selected & gold)
        output[f"all_gold_tokens_{budget}"] = gold <= selected if gold else None
        output[f"recall_tokens_{budget}"] = len(selected & gold) / len(gold) if gold else None
        output[f"notes_tokens_{budget}"] = len(packed)
        sessions = len({note_sessions[note] for note in packed})
        output[f"sessions_tokens_{budget}"] = sessions
        used = sum(token_counts[note] for note in packed)
        output[f"used_tokens_{budget}"] = used
        output[f"unused_tokens_{budget}"] = budget - used
        output[f"repeated_session_fraction_tokens_{budget}"] = (
            (len(packed) - sessions) / len(packed) if packed else 0.0
        )
    return output


def run_condition(
    *,
    benchmark: str,
    split: str | None,
    paths: BenchmarkPaths,
    ranker: MultiFieldEmbeddingRanker,
    conditions: Sequence[RankingCondition],
    budgets: Sequence[int],
    case_limit: int | None,
    query_limit: int | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], LoadedCondition]:
    loaded_condition = _load_condition(
        benchmark=benchmark,
        split=split,
        paths=paths,
        case_limit=case_limit,
        query_limit=query_limit,
    )
    rows: list[dict[str, Any]] = []
    indexing_rows: list[dict[str, Any]] = []
    document_by_id: dict[str, RankingDocument]
    for case in loaded_condition.cases:
        note_case = _load_note_case(condition=loaded_condition, case=case)
        document_by_id = {document.unit_id: document for document in note_case.documents}
        field_seconds = ranker.index(note_case.documents)
        token_counts = {
            note_id: ranker.token_count(
                f"Tags: {' | '.join(sorted(document.tag_paths))}\nNote: {document.body_text}"
            )
            for note_id, document in document_by_id.items()
        }
        for field, seconds in field_seconds.items():
            lengths = [
                ranker.token_count(
                    " | ".join(sorted(document.tag_paths)) if field == "tags"
                    else document.body_text if field == "body"
                    else f"Tags: {' | '.join(sorted(document.tag_paths))}\nNote: {document.body_text}"
                )
                for document in note_case.documents
            ]
            indexing_rows.append({
                "benchmark": benchmark,
                "benchmark_split": split or "all",
                "case_id": case.case_id,
                "field": field,
                "notes": len(note_case.notes),
                "index_seconds": seconds,
                "mean_untruncated_tokens": _mean(lengths),
                "max_untruncated_tokens": max(lengths, default=0),
                "truncated_notes": sum(length > ranker.max_sequence_length for length in lengths),
                "max_sequence_length": ranker.max_sequence_length,
            })
        features = build_session_features(note_case.session_units.units)
        nodes = build_tag_nodes(features)
        body_filter = SessionFilter(features, normalization="morphological")
        extractor = RankingSignalExtractor(note_case.documents)
        answer_scores_all = {
            note_id: answer_bearing_score(document.body_text)
            for note_id, document in document_by_id.items()
        }
        for query in loaded_condition.queries_by_case.get(case.case_id, ()):
            gold_notes, note_status, note_details = _gold_notes(
                benchmark=benchmark,
                query=query,
                case=note_case,
                adapter=loaded_condition.adapter,
            )
            gold_sessions, session_status, session_details = _gold_units(
                benchmark=benchmark,
                query=query,
                loaded=note_case.session_units,
                adapter=loaded_condition.adapter,
            )
            started = time.perf_counter()
            fused = _filter_case_query(
                query.question,
                features=features,
                nodes=nodes,
                body_filter=body_filter,
            )
            candidate_ids = tuple(sorted(
                note_id
                for session_id in fused.candidate_ids
                for note_id in note_case.notes_by_session.get(session_id, ())
            ))
            provenance = _note_provenance(
                candidate_ids, note_case.note_sessions, fused.provenance
            )
            raw = extractor.score_query(query.question, provenance)
            deterministic_all = weighted_scores(
                normalize_signals(raw), DETERMINISTIC_WEIGHTS
            )
            deterministic = minmax_normalize({
                note_id: deterministic_all[note_id] for note_id in candidate_ids
            })
            timed_fields = ranker.score_fields(query.question, candidate_ids)
            normalized_fields = {
                field: minmax_normalize(scores)
                for field, scores in timed_fields.scores.items()
            }
            representations = {
                name: _mix_fields(normalized_fields, weights)
                for name, weights in FIELD_MIXES.items()
            }
            answer = {note_id: answer_scores_all[note_id] for note_id in candidate_ids}
            temporal = {
                note_id: temporal_support_score(query.question, document_by_id[note_id])
                for note_id in candidate_ids
            }
            base_elapsed = time.perf_counter() - started
            evaluable = note_status == "evaluable"
            session_evaluable = session_status == "evaluable"
            for condition in conditions:
                ranking_started = time.perf_counter()
                scores = _compose_scores(
                    deterministic,
                    representations.get(condition.representation or ""),
                    answer,
                    temporal,
                    condition,
                )
                ranked = rank_notes(
                    scores,
                    note_case.note_sessions,
                    strategy=condition.strategy,
                    session_mode=condition.session_mode,
                    session_prior_weight=condition.session_prior_weight,
                ) if scores else ()
                metrics = _ranking_metrics(ranked, gold_notes) if evaluable else {
                    "first_gold_note_rank": None,
                    "note_mrr_at_20": None,
                    **{f"note_hit_at_{cutoff}": None for cutoff in (1, 3, 5, 10, 20)},
                    **{f"note_recall_at_{cutoff}": None for cutoff in (1, 3, 5, 10, 20)},
                    **{f"note_every_gold_at_{cutoff}": None for cutoff in (1, 3, 5, 10, 20)},
                }
                session_metrics = _session_metrics(
                    ranked, note_case.note_sessions, gold_sessions
                ) if session_evaluable else {
                    "first_gold_session_rank": None,
                    "session_mrr_at_5": None,
                    "session_hit_at_5": None,
                }
                budget_metrics = _budget_metrics(
                    ranked, gold_notes, note_case.note_sessions, token_counts, budgets
                ) if evaluable else {
                    key: None
                    for budget in budgets
                    for key in (
                        f"hit_tokens_{budget}", f"all_gold_tokens_{budget}", f"recall_tokens_{budget}",
                        f"notes_tokens_{budget}", f"sessions_tokens_{budget}",
                        f"used_tokens_{budget}", f"unused_tokens_{budget}",
                        f"repeated_session_fraction_tokens_{budget}",
                    )
                }
                ranking_seconds = time.perf_counter() - ranking_started
                rows.append({
                    "benchmark": benchmark,
                    "benchmark_split": split or "all",
                    "evaluation_split": _split(
                        benchmark, split or "all", case.case_id, query.query_id
                    ),
                    "condition": condition.name,
                    "family": condition.family,
                    "representation": condition.representation or "deterministic",
                    "neural_weight": condition.neural_weight,
                    "strategy": condition.strategy,
                    "session_prior_weight": condition.session_prior_weight,
                    "session_mode": condition.session_mode,
                    "answer_weight": condition.answer_weight,
                    "temporal_weight": condition.temporal_weight,
                    "case_id": case.case_id,
                    "query_id": query.query_id,
                    "question_type": query.question_type,
                    "question": query.question,
                    "annotation_status": note_status,
                    "annotation_details": _pipe((*note_details, *session_details)),
                    "evaluable": evaluable,
                    "candidate_notes": len(candidate_ids),
                    "candidate_sessions": len(fused.candidate_ids),
                    "candidate_any_gold_note": bool(set(candidate_ids) & gold_notes) if evaluable else None,
                    "candidate_all_gold_notes": gold_notes <= set(candidate_ids) if evaluable else None,
                    "candidate_gold_recall": (
                        len(set(candidate_ids) & gold_notes) / len(gold_notes)
                        if evaluable and gold_notes else None
                    ),
                    "gold_notes": len(gold_notes) if evaluable else None,
                    "gold_note_ids": _pipe(gold_notes),
                    "gold_session_ids": _pipe(gold_sessions),
                    "top_20_note_ids": "|".join(ranked[:20]),
                    "mean_note_score": _mean(scores.values()),
                    **metrics,
                    **session_metrics,
                    **budget_metrics,
                    "query_seconds_shared": base_elapsed,
                    "embedding_query_seconds": timed_fields.elapsed_seconds,
                    "ranking_seconds": ranking_seconds,
                })
        print(
            f"completed ranking {benchmark}:{split or 'all'} case={case.case_id}",
            flush=True,
        )
    return rows, indexing_rows, loaded_condition


def summarize(
    rows: Sequence[Mapping[str, Any]], budgets: Sequence[int]
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        for evaluation_split in (str(row["evaluation_split"]), "all"):
            groups[(str(row["benchmark"]), str(row["condition"]), evaluation_split)].append(row)
    output = []
    for (benchmark, condition, evaluation_split), group in sorted(groups.items()):
        evaluable = [row for row in group if row["evaluable"]]
        first = group[0]
        summary = {
            "benchmark": benchmark,
            "condition": condition,
            "family": first["family"],
            "representation": first["representation"],
            "neural_weight": first["neural_weight"],
            "strategy": first["strategy"],
            "session_prior_weight": first["session_prior_weight"],
            "session_mode": first["session_mode"],
            "answer_weight": first["answer_weight"],
            "temporal_weight": first["temporal_weight"],
            "evaluation_split": evaluation_split,
            "queries": len(group),
            "evaluable_queries": len(evaluable),
            "candidate_any_gold_note": _mean(row["candidate_any_gold_note"] for row in evaluable),
            "candidate_all_gold_notes": _mean(row["candidate_all_gold_notes"] for row in evaluable),
            "candidate_gold_recall": _mean(row["candidate_gold_recall"] for row in evaluable),
            "mean_candidate_notes": _mean(row["candidate_notes"] for row in evaluable),
            "mean_candidate_sessions": _mean(row["candidate_sessions"] for row in evaluable),
            "note_mrr_at_20": _mean(row["note_mrr_at_20"] for row in evaluable),
            "session_mrr_at_5": _mean(row["session_mrr_at_5"] for row in evaluable),
            "mean_query_seconds_shared": _mean(row["query_seconds_shared"] for row in evaluable),
            "mean_embedding_query_seconds": _mean(row["embedding_query_seconds"] for row in evaluable),
            "mean_ranking_seconds": _mean(row["ranking_seconds"] for row in evaluable),
        }
        for cutoff in (1, 3, 5, 10, 20):
            summary[f"note_hit_at_{cutoff}"] = _mean(
                row[f"note_hit_at_{cutoff}"] for row in evaluable
            )
            summary[f"note_recall_at_{cutoff}"] = _mean(
                row[f"note_recall_at_{cutoff}"] for row in evaluable
            )
            summary[f"note_every_gold_at_{cutoff}"] = _mean(
                row[f"note_every_gold_at_{cutoff}"] for row in evaluable
            )
        for budget in budgets:
            for prefix in (
                "hit", "all_gold", "recall", "notes", "sessions", "used",
                "unused", "repeated_session_fraction",
            ):
                key = f"{prefix}_tokens_{budget}"
                summary[key] = _mean(row[key] for row in evaluable)
        output.append(summary)
    return output


def select_condition(summaries: Sequence[Mapping[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    dev = [row for row in summaries if row["evaluation_split"] == "development"]
    if not dev:
        # A one-case smoke sample can land entirely on the evaluation side.
        # Full runs always use the development split above.
        dev = [row for row in summaries if row["evaluation_split"] == "all"]
    by_condition: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in dev:
        by_condition[str(row["condition"])].append(row)
    macro = []
    for condition, group in sorted(by_condition.items()):
        macro.append({
            "condition": condition,
            "benchmarks": len(group),
            "macro_hit_tokens_2048": _mean(row["hit_tokens_2048"] for row in group),
            "macro_recall_tokens_2048": _mean(row["recall_tokens_2048"] for row in group),
            "macro_all_gold_tokens_2048": _mean(row["all_gold_tokens_2048"] for row in group),
            "macro_note_mrr_at_20": _mean(row["note_mrr_at_20"] for row in group),
            "macro_note_hit_at_5": _mean(row["note_hit_at_5"] for row in group),
        })
    if not macro:
        raise ValueError("development split produced no selectable results")
    selected = max(macro, key=lambda row: (
        row["macro_hit_tokens_2048"] or 0.0,
        row["macro_recall_tokens_2048"] or 0.0,
        row["macro_all_gold_tokens_2048"] or 0.0,
        row["macro_note_mrr_at_20"] or 0.0,
        row["macro_note_hit_at_5"] or 0.0,
        row["condition"],
    ))
    return str(selected["condition"]), macro


def _write_report(
    path: Path,
    summaries: Sequence[Mapping[str, Any]],
    selected: str,
    budgets: Sequence[int],
) -> None:
    keep = {
        "deterministic_note",
        "tags_neural100_note",
        "body_neural100_note",
        "combined_neural100_note",
        "separate_equal_neural100_note",
        selected,
    }
    heldout = [
        row for row in summaries
        if row["evaluation_split"] == "evaluation" and row["condition"] in keep
    ]
    lines = [
        "# Experiment 5: ranking units, representations, signals, and weights",
        "",
        f"Development-selected condition: `{selected}`.",
        "",
        "## Held-out note retrieval",
        "",
        "| Benchmark | Condition | MRR@20 | Hit@5 | Hit@10 | Hit@20 | Hit@2048 tokens | Recall@2048 tokens |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in heldout:
        lines.append(
            f"| {row['benchmark']} | {row['condition']} | "
            f"{row['note_mrr_at_20']:.4f} | {row['note_hit_at_5']:.4f} | "
            f"{row['note_hit_at_10']:.4f} | {row['note_hit_at_20']:.4f} | "
            f"{row['hit_tokens_2048']:.4f} | {row['recall_tokens_2048']:.4f} |"
        )
    lines.extend([
        "",
        "Session MRR is retained in `summary.csv` as a diagnostic. The headline",
        "table ranks individual notes and packs them under a token budget.",
        "",
        f"Token budgets evaluated: {', '.join(str(value) for value in budgets)}.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("retrieval-units", "all"), default="all")
    parser.add_argument("--benchmark", action="append", choices=BENCHMARKS)
    parser.add_argument("--condition", action="append")
    parser.add_argument("--ingestion-model", choices=INGESTION_MODELS, default=DEFAULT_INGESTION_MODEL)
    parser.add_argument("--corpus-version", default=DEFAULT_CORPUS_VERSION)
    parser.add_argument("--corpus-root", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model", default=DEFAULT_EMBEDDING_MODELS[0])
    parser.add_argument("--model-cache", type=Path, default=DEFAULT_MODEL_CACHE)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--token-budget", action="append", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--query-limit", type=int)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    all_conditions = build_conditions()
    chosen = frozenset(args.condition or ())
    unknown = chosen - {condition.name for condition in all_conditions}
    if unknown:
        raise SystemExit(f"unknown conditions: {', '.join(sorted(unknown))}")
    conditions = tuple(
        condition for condition in all_conditions if not chosen or condition.name in chosen
    )
    budgets = tuple(sorted(set(args.token_budget or DEFAULT_TOKEN_BUDGETS)))
    if 2048 not in budgets:
        raise SystemExit("selection requires the 2048-token budget")
    benchmarks = tuple(args.benchmark or BENCHMARKS)
    case_limit = 1 if args.smoke else args.limit
    query_limit = 5 if args.smoke else args.query_limit
    catalog = _catalog(args.corpus_version, args.corpus_root, args.ingestion_model)
    ranker = MultiFieldEmbeddingRanker(
        args.model,
        fields=("tags", "body", "combined"),
        device=args.device,
        cache_dir=args.model_cache,
        local_files_only=not args.allow_download,
    )
    rows: list[dict[str, Any]] = []
    indexing_rows: list[dict[str, Any]] = []
    identities: dict[str, Any] = {}
    datasets: dict[str, str] = {}
    for benchmark in benchmarks:
        datasets[benchmark] = _sha256(catalog[benchmark].dataset)
        splits: tuple[str | None, ...] = ATANT_SPLITS if benchmark == "atant" else (None,)
        case_dirs: list[Path] = []
        for split in splits:
            condition_rows, condition_indexing, loaded = run_condition(
                benchmark=benchmark,
                split=split,
                paths=catalog[benchmark],
                ranker=ranker,
                conditions=conditions,
                budgets=budgets,
                case_limit=case_limit,
                query_limit=query_limit,
            )
            rows.extend(condition_rows)
            indexing_rows.extend(condition_indexing)
            case_dirs.extend(loaded.case_dirs.values())
        identities[benchmark] = _manifest_identity(case_dirs)
    for collection in (rows, indexing_rows):
        for row in collection:
            row["ingestion_model"] = args.ingestion_model
    summaries = summarize(rows, budgets)
    for row in summaries:
        row["ingestion_model"] = args.ingestion_model
    selected, selection_rows = select_condition(summaries)
    for row in selection_rows:
        row["ingestion_model"] = args.ingestion_model
    args.output_dir.mkdir(parents=True, exist_ok=True)
    bulky_fields = {
        "question", "annotation_details", "gold_note_ids", "gold_session_ids",
        "top_20_note_ids",
    }
    retained_evaluation_conditions = {
        "deterministic_note",
        "tags_neural100_note",
        "body_neural100_note",
        "combined_neural100_note",
        "separate_equal_neural100_note",
        selected,
    }
    compact_rows = [
        {key: value for key, value in row.items() if key not in bulky_fields}
        for row in rows
        if row["evaluation_split"] == "development"
        or row["condition"] in retained_evaluation_conditions
    ]
    query_fields = (
        "ingestion_model", "benchmark", "benchmark_split", "evaluation_split", "case_id", "query_id",
        "question_type", "question", "annotation_status", "annotation_details",
        "gold_note_ids", "gold_session_ids", "gold_notes", "candidate_notes",
        "candidate_sessions", "candidate_any_gold_note", "candidate_all_gold_notes",
    )
    query_rows_by_id: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for row in rows:
        key = (
            str(row["benchmark"]), str(row["benchmark_split"]),
            str(row["case_id"]), str(row["query_id"]),
        )
        query_rows_by_id.setdefault(key, {field: row[field] for field in query_fields})
    _write_csv(args.output_dir / "per_query.csv", compact_rows)
    _write_csv(args.output_dir / "queries.csv", list(query_rows_by_id.values()))
    _write_csv(
        args.output_dir / "selected_per_query.csv",
        [row for row in rows if row["condition"] == selected],
    )
    _write_csv(args.output_dir / "summary.csv", summaries)
    _write_csv(args.output_dir / "development_selection.csv", selection_rows)
    _write_csv(args.output_dir / "offline_indexing.csv", indexing_rows)
    _write_report(args.output_dir / "summary.md", summaries, selected, budgets)
    selected_condition = next(condition for condition in conditions if condition.name == selected)
    (args.output_dir / "selected.json").write_text(json.dumps({
        "ingestion_model": args.ingestion_model,
        "condition": selected,
        "configuration": selected_condition.__dict__,
        "selection_rule": [
            "macro_hit_tokens_2048",
            "macro_recall_tokens_2048",
            "macro_all_gold_tokens_2048",
            "macro_note_mrr_at_20",
            "macro_note_hit_at_5",
        ],
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (args.output_dir / "run.json").write_text(json.dumps({
        "experiment": "ranking",
        "phase": args.phase,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_head": _git_head(),
        "corpus_version": args.corpus_version,
        "ingestion_model": args.ingestion_model,
        "benchmarks": benchmarks,
        "dataset_sha256": datasets,
        "manifest_identity": identities,
        "model": args.model,
        "model_parameter_count": ranker.parameter_count,
        "model_revision": _cached_model_revision(args.model, args.model_cache),
        "model_cache": str(args.model_cache.resolve()),
        "device": args.device,
        "local_files_only": not args.allow_download,
        "max_sequence_length": ranker.max_sequence_length,
        "token_budgets": budgets,
        "conditions": [condition.__dict__ for condition in conditions],
        "selected_condition": selected,
        "case_limit": case_limit,
        "query_limit": query_limit,
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"selected {selected}")
    print(f"wrote {args.output_dir}")


if __name__ == "__main__":
    main()
