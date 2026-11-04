"""Run canonical Experiment 5 at note, session, and hybrid retrieval units."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from src.benchmarks.contracts import BenchmarkCase, BenchmarkQuery, RetrievedNote
from src.evaluations.evaluation.note_index import build_note_source_index
from src.evaluations.evaluation.answer_generation import render_note_body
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
from src.methods.tag_graph.retrieval.evidence_concentration import (
    build_evidence_concentration_context,
    rerank_for_evidence_concentration,
)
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
DEFAULT_TOKEN_BUDGETS = (512, 1024, 2048, 4096, 8192)
NOTE_CUTOFFS = (1, 3, 4, 5, 8, 10, 12, 16, 20, 24)
CONCENTRATION_CUTOFFS = (4, 8, 12, 16, 20, 24)
DETERMINISTIC_WEIGHTS = _combine_groups(.25, .25, 0.0, .50, 0.0)
DETERMINISTIC_PROFILES: Mapping[str, Mapping[str, float]] = {
    "default": DETERMINISTIC_WEIGHTS,
    "balanced": _combine_groups(1 / 3, 1 / 3, 0.0, 1 / 3, 0.0),
    "lexical_heavy": _combine_groups(.375, .25, 0.0, .375, 0.0),
    "tag_heavy": _combine_groups(.25, .375, 0.0, .375, 0.0),
    "structured_heavy": _combine_groups(.20, .20, 0.0, .60, 0.0),
    "provenance": _combine_groups(.25, .25, .125, .375, 0.0),
}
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
    deterministic_profile: str = "default"
    strategy: str = "note_first"
    session_prior_weight: float = .25
    session_mode: str = "max"
    answer_weight: float = 0.0
    temporal_weight: float = 0.0
    duplicate_penalty: float = 0.0
    aspect_coverage_bonus: float = 0.0
    session_repeat_penalty: float = 0.0
    rerank_depth: int = 24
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
    exact_evidence_notes: frozenset[str]
    evidence_answer_ends: Mapping[str, int | None]
    missing_evidence_interactions: tuple[str, ...]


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
    concentration_variants = (
        ("duplicate05", .05, 0.0, 0.0),
        ("duplicate10", .10, 0.0, 0.0),
        ("duplicate20", .20, 0.0, 0.0),
        ("aspect05", 0.0, .05, 0.0),
        ("aspect10", 0.0, .10, 0.0),
        ("aspect20", 0.0, .20, 0.0),
        ("duplicate05_aspect05", .05, .05, 0.0),
        ("duplicate10_aspect10", .10, .10, 0.0),
        ("session05", 0.0, 0.0, .05),
        ("session10", 0.0, 0.0, .10),
        ("duplicate10_aspect10_session05", .10, .10, .05),
    )
    concentration_seeds = (
        ("combined50_hybrid50", "combined", .50, .50, 0.0, 0.0),
        ("separate25_hybrid25_answer10_temporal10", "separate_equal", .25, .25, .10, .10),
    )
    for seed, representation, neural, prior, answer_weight, temporal_weight in concentration_seeds:
        for label, duplicate, aspect, repeat in concentration_variants:
            conditions.append(RankingCondition(
                f"{seed}_concentration_{label}",
                representation,
                neural,
                strategy="hybrid",
                session_prior_weight=prior,
                answer_weight=answer_weight,
                temporal_weight=temporal_weight,
                duplicate_penalty=duplicate,
                aspect_coverage_bonus=aspect,
                session_repeat_penalty=repeat,
                family="evidence_concentration",
            ))
    return tuple(conditions)


def build_last_gold_weight_conditions() -> tuple[RankingCondition, ...]:
    """Build the dedicated Experiment 5 grid for minimizing last-gold rank.

    The grid is deliberately denser around the strongest region from the
    earlier broad ranking sweep. Gold labels are used only later to select one
    condition on the development split.
    """
    conditions: dict[str, RankingCondition] = {}

    def add(condition: RankingCondition) -> None:
        conditions.setdefault(condition.name, condition)

    # Auditable anchors and deterministic-signal group ablations.
    add(RankingCondition("deterministic_note", None, 0.0, family="anchor"))
    for profile in DETERMINISTIC_PROFILES:
        add(RankingCondition(
            f"lastgold_det_{profile}",
            None,
            0.0,
            deterministic_profile=profile,
            family="last_gold_deterministic_profile",
        ))

    # Fine search over embedding share and soft session evidence. The previous
    # grid used 25-point neural steps and only 25/50% session priors.
    architectures = (("note_first", 0.0, "max", "note"),)
    architectures += tuple(
        ("hybrid", prior, mode, f"{mode}{int(prior * 100):02d}")
        for mode in ("max", "top3_mean")
        for prior in (.10, .20, .30, .40, .50)
    )
    for representation in ("tags", "combined", "separate_tag75", "separate_equal"):
        for neural_weight in (.30, .40, .50, .60, .70):
            for strategy, prior, mode, architecture in architectures:
                add(RankingCondition(
                    (
                        f"lastgold_{representation}_n{int(neural_weight * 100):02d}_"
                        f"{architecture}"
                    ),
                    representation,
                    neural_weight,
                    strategy=strategy,
                    session_prior_weight=prior,
                    session_mode=mode,
                    family="last_gold_fusion_grid",
                ))

    # Check whether the deterministic group mixture interacts with the two
    # strongest semantic representations near the old optimum.
    for profile in DETERMINISTIC_PROFILES:
        if profile == "default":
            continue
        for representation in ("tags", "combined"):
            for neural_weight in (.40, .50, .60):
                for strategy, prior, mode, architecture in (
                    ("note_first", 0.0, "max", "note"),
                    ("hybrid", .25, "max", "max25"),
                    ("hybrid", .25, "top3_mean", "top3_25"),
                ):
                    add(RankingCondition(
                        (
                            f"lastgold_det_{profile}_{representation}_"
                            f"n{int(neural_weight * 100):02d}_{architecture}"
                        ),
                        representation,
                        neural_weight,
                        deterministic_profile=profile,
                        strategy=strategy,
                        session_prior_weight=prior,
                        session_mode=mode,
                        family="last_gold_deterministic_interaction",
                    ))

    # Refine answer-bearing and temporal weights around plausible pointwise
    # seeds. These remain query-only signals and do not inspect gold labels.
    auxiliary_seeds = (
        ("tags", .50, "note_first", 0.0, "max", "tags50_note"),
        ("combined", .50, "note_first", 0.0, "max", "combined50_note"),
        ("combined", .50, "hybrid", .25, "max", "combined50_max25"),
        ("combined", .50, "hybrid", .25, "top3_mean", "combined50_top3_25"),
    )
    for representation, neural, strategy, prior, mode, seed in auxiliary_seeds:
        for answer_weight in (0.0, .05, .10, .15, .25):
            for temporal_weight in (0.0, .05, .10, .15, .25):
                if answer_weight == temporal_weight == 0.0:
                    continue
                add(RankingCondition(
                    (
                        f"lastgold_{seed}_answer{int(answer_weight * 100):02d}_"
                        f"temporal{int(temporal_weight * 100):02d}"
                    ),
                    representation,
                    neural,
                    strategy=strategy,
                    session_prior_weight=prior,
                    session_mode=mode,
                    answer_weight=answer_weight,
                    temporal_weight=temporal_weight,
                    family="last_gold_auxiliary_grid",
                ))

    # Small set-ranking weights test whether complementary evidence can move
    # the final gold note earlier without imposing a hard session cap.
    set_seeds = (
        ("tags", .50, "note_first", 0.0, "max", "tags50_note"),
        ("combined", .50, "hybrid", .25, "max", "combined50_max25"),
    )
    set_weights = (
        (.025, 0.0, 0.0), (.05, 0.0, 0.0), (.10, 0.0, 0.0),
        (0.0, .025, 0.0), (0.0, .05, 0.0), (0.0, .10, 0.0),
        (0.0, 0.0, .025), (0.0, 0.0, .05), (0.0, 0.0, .10),
        (.025, .025, .025), (.05, .05, .05), (.10, .10, .05),
    )
    for representation, neural, strategy, prior, mode, seed in set_seeds:
        for duplicate, aspect, repeat in set_weights:
            add(RankingCondition(
                (
                    f"lastgold_{seed}_set_d{int(duplicate * 1000):03d}_"
                    f"a{int(aspect * 1000):03d}_s{int(repeat * 1000):03d}"
                ),
                representation,
                neural,
                strategy=strategy,
                session_prior_weight=prior,
                session_mode=mode,
                duplicate_penalty=duplicate,
                aspect_coverage_bonus=aspect,
                session_repeat_penalty=repeat,
                family="last_gold_set_grid",
            ))
    return tuple(conditions.values())


def build_core_last_gold_conditions() -> tuple[RankingCondition, ...]:
    """Return the first-stage, model-agnostic last-gold ranking sweep.

    The full 437-condition grid is retained for exhaustive follow-up work.  The
    core sweep compares every major representation while using three neural
    weights and three note/session aggregation choices.  Auxiliary and
    set-level graph signals are intentionally deferred until a shared base is
    selected across ingestion models.
    """
    core: list[RankingCondition] = []
    allowed_neural_weights = frozenset((.30, .50, .70))
    for condition in build_last_gold_weight_conditions():
        if condition.family in {"anchor", "last_gold_deterministic_profile"}:
            core.append(condition)
            continue
        if condition.family != "last_gold_fusion_grid":
            continue
        if condition.neural_weight not in allowed_neural_weights:
            continue
        is_note = condition.strategy == "note_first"
        is_max30 = (
            condition.strategy == "hybrid"
            and condition.session_mode == "max"
            and condition.session_prior_weight == .30
        )
        is_top3_30 = (
            condition.strategy == "hybrid"
            and condition.session_mode == "top3_mean"
            and condition.session_prior_weight == .30
        )
        if is_note or is_max30 or is_top3_30:
            core.append(condition)
    return tuple(core)


def _mean(values: Iterable[float | int | bool | None]) -> float | None:
    clean = [float(value) for value in values if value is not None]
    return statistics.fmean(clean) if clean else None


def _median(values: Iterable[float | int | bool | None]) -> float | None:
    clean = [float(value) for value in values if value is not None]
    return statistics.median(clean) if clean else None


def _portable_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)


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


def load_frozen_candidate_sets(
    path: Path,
    *,
    condition: str,
    expected_ingestion_model: str | None = None,
) -> dict[tuple[str, str, str, str], tuple[str, ...]]:
    """Load note candidates emitted by Experiment 3.

    The selected ``tags`` condition is the union of its lexical and dense tag
    channels.  Keeping that definition here lets Experiment 5 consume the
    exact frozen filter output rather than recomputing a different filter.
    """
    channels = {
        "tags": frozenset(("lexical_tags", "dense_tags")),
        "lexical_tags": frozenset(("lexical_tags",)),
        "dense_tags": frozenset(("dense_tags",)),
    }.get(condition)
    gated_facet = condition == "tags_gated_facet"
    if channels is None and not gated_facet:
        raise ValueError(f"unsupported frozen candidate condition: {condition}")
    candidates: dict[tuple[str, str, str, str], set[str]] = defaultdict(set)
    channel_candidates: dict[
        tuple[str, str, str, str], dict[str, set[str]]
    ] = defaultdict(lambda: defaultdict(set))
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "benchmark", "split", "case_id", "query_id", "channel",
            "candidate_unit_ids",
        }
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(
                f"candidate file is missing columns: {', '.join(sorted(missing))}"
            )
        for row in reader:
            row_model = row.get("ingestion_model")
            if (
                expected_ingestion_model is not None
                and row_model
                and row_model != expected_ingestion_model
            ):
                raise ValueError(
                    "candidate file ingestion model does not match ranking run: "
                    f"expected {expected_ingestion_model}, found {row_model}"
                )
            key = (
                row["benchmark"], row["split"], row["case_id"], row["query_id"]
            )
            values = {
                value for value in row["candidate_unit_ids"].split("|") if value
            }
            if gated_facet:
                channel = row["channel"]
                if channel == "body":
                    channel = f"body_{row.get('min_overlap') or ''}"
                channel_candidates[key][channel].update(values)
            elif row["channel"] in channels:
                candidates[key].update(values)
    if gated_facet:
        for key, by_channel in channel_candidates.items():
            base = set(by_channel["lexical_tags"]) | set(by_channel["dense_tags"])
            if not by_channel["lexical_tags"] and not by_channel["body_1"]:
                base.update(by_channel["facet"])
            candidates[key] = base
    return {key: tuple(sorted(values)) for key, values in candidates.items()}


def load_frozen_candidate_sets_many(
    paths: Sequence[Path],
    *,
    condition: str,
    expected_ingestion_model: str | None = None,
) -> dict[tuple[str, str, str, str], tuple[str, ...]]:
    """Merge frozen candidate shards and reject conflicting duplicate keys."""
    merged: dict[tuple[str, str, str, str], tuple[str, ...]] = {}
    for path in paths:
        shard = load_frozen_candidate_sets(
            path,
            condition=condition,
            expected_ingestion_model=expected_ingestion_model,
        )
        for key, candidate_ids in shard.items():
            previous = merged.get(key)
            if previous is not None and previous != candidate_ids:
                raise ValueError(
                    "conflicting frozen candidate sets for "
                    f"{key}: {previous} != {candidate_ids}"
                )
            merged[key] = candidate_ids
    return merged


def load_filter_candidate_sets(
    path: Path,
    *,
    policy: str,
    expected_ingestion_model: str | None = None,
) -> dict[tuple[str, str, str, str], tuple[str, ...]]:
    """Load exact note candidates emitted by the universal filter audit."""
    candidates: dict[tuple[str, str, str, str], tuple[str, ...]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "benchmark", "split", "case_id", "query_id", "policy",
            "candidate_unit_ids", "ingestion_model",
        }
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(
                f"filter candidate file is missing columns: "
                f"{', '.join(sorted(missing))}"
            )
        for row in reader:
            if row["policy"] != policy:
                continue
            row_model = row["ingestion_model"]
            if expected_ingestion_model is not None and row_model != expected_ingestion_model:
                raise ValueError(
                    "filter candidate file ingestion model does not match ranking run: "
                    f"expected {expected_ingestion_model}, found {row_model}"
                )
            key = (
                row["benchmark"], row["split"], row["case_id"], row["query_id"]
            )
            values = tuple(sorted(
                value for value in row["candidate_unit_ids"].split("|") if value
            ))
            previous = candidates.setdefault(key, values)
            if previous != values:
                raise ValueError(f"conflicting filter candidates for {key}")
    if not candidates:
        raise ValueError(f"candidate policy is absent from {path}: {policy}")
    return candidates


def _cached_model_revision(model_name: str, cache_dir: Path) -> str | None:
    ref = cache_dir / f"models--{model_name.replace('/', '--')}" / "refs" / "main"
    return ref.read_text(encoding="utf-8").strip() if ref.is_file() else None


def _answer_texts(interaction: Any) -> tuple[str, ...]:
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


def _answer_span_end(encoding: Any, note_text: str, interaction: Any) -> int | None:
    texts = _answer_texts(interaction)
    if not texts:
        return None
    ends: list[int] = []
    for answer in texts:
        position = note_text.find(answer)
        if position < 0:
            return None
        ends.append(len(encoding.encode(
            note_text[: position + len(answer)], disallowed_special=()
        )))
    return max(ends)


def _load_note_case(
    *, condition: LoadedCondition, case: BenchmarkCase, budget_encoding: Any | None = None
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
    interactions_by_id = {
        interaction.interaction_id: interaction for interaction in case.interactions
    }
    expected_evidence_interactions = frozenset(
        interaction.interaction_id
        for interaction in case.interactions
        if interaction.metadata.get("has_answer") is True
    )
    note_sessions: dict[str, str] = {}
    notes_by_session: dict[str, list[str]] = defaultdict(list)
    exact_evidence_notes: set[str] = set()
    evidence_answer_ends: dict[str, int | None] = {}
    indexed_evidence_interactions: set[str] = set()
    for note in notes:
        entry = source_index.resolve_filename(note.filename)
        if condition.benchmark == "atant":
            session_id = note.filename
        elif entry is not None and entry.session_id is not None:
            session_id = str(entry.session_id)
        else:
            raise ValueError(f"Cannot map indexed note {note.filename} to a source session")
        if (
            entry is not None
            and entry.interaction_id in interactions_by_id
            and interactions_by_id[entry.interaction_id].metadata.get("has_answer") is True
        ):
            exact_evidence_notes.add(note.filename)
            indexed_evidence_interactions.add(entry.interaction_id)
            evidence_answer_ends[note.filename] = (
                _answer_span_end(
                    budget_encoding,
                    render_note_body(note),
                    interactions_by_id[entry.interaction_id],
                )
                if budget_encoding is not None else None
            )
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
        exact_evidence_notes=frozenset(exact_evidence_notes),
        evidence_answer_ends=evidence_answer_ends,
        missing_evidence_interactions=tuple(sorted(
            expected_evidence_interactions - indexed_evidence_interactions
        )),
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
    if benchmark.startswith("longmemeval"):
        if case.missing_evidence_interactions:
            return (
                frozenset(),
                "gold_note_not_indexed",
                case.missing_evidence_interactions,
            )
        if not case.exact_evidence_notes:
            return frozenset(), "no_gold_annotation", ()
        return case.exact_evidence_notes, "evaluable", ("message_has_answer",)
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


def _ranking_metrics(
    ranked: Sequence[str],
    gold: frozenset[str],
    token_counts: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    first = next((rank for rank, item in enumerate(ranked, 1) if item in gold), None)
    positions = {item: rank for rank, item in enumerate(ranked, 1)}
    all_gold_reachable = bool(gold) and gold <= positions.keys()
    last = max((positions[item] for item in gold), default=None) if all_gold_reachable else None
    excess = last - len(gold) if last is not None else None
    concentration = len(gold) / last if last is not None else 0.0
    tokens_to_all = None
    excess_tokens = None
    token_concentration = 0.0
    if last is not None and token_counts is not None:
        prefix = ranked[:last]
        tokens_to_all = sum(token_counts[item] for item in prefix)
        gold_tokens = sum(token_counts[item] for item in prefix if item in gold)
        excess_tokens = tokens_to_all - gold_tokens
        token_concentration = gold_tokens / tokens_to_all if tokens_to_all else 0.0
    output: dict[str, Any] = {
        "first_gold_note_rank": first,
        "note_mrr_at_20": 1 / first if first is not None and first <= 20 else 0.0,
        "all_gold_reachable": all_gold_reachable,
        "last_gold_note_rank": last,
        "notes_to_all_gold": last,
        "excess_notes_to_all_gold": excess,
        "all_gold_note_concentration": concentration,
        "tokens_to_all_gold": tokens_to_all,
        "excess_tokens_to_all_gold": excess_tokens,
        "all_gold_token_concentration": token_concentration,
    }
    for cutoff in NOTE_CUTOFFS:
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
    evidence_answer_ends: Mapping[str, int | None] | None = None,
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for budget in budgets:
        visible_gold: set[str] = set()
        packed: list[str] = []
        used = 0
        for note_id in ranked:
            if used >= budget:
                break
            cost = token_counts[note_id]
            if cost <= 0:
                raise ValueError("note token counts must be positive")
            available = budget - used
            visible = min(cost, available)
            packed.append(note_id)
            if evidence_answer_ends is not None:
                answer_end = evidence_answer_ends.get(note_id)
                if note_id in gold and answer_end is not None and answer_end <= visible:
                    visible_gold.add(note_id)
            elif note_id in gold and cost <= available:
                visible_gold.add(note_id)
            used += visible
            if cost > available:
                break
        selected = frozenset(visible_gold)
        output[f"hit_tokens_{budget}"] = bool(selected & gold)
        output[f"all_gold_tokens_{budget}"] = gold <= selected if gold else None
        output[f"recall_tokens_{budget}"] = len(selected & gold) / len(gold) if gold else None
        output[f"notes_tokens_{budget}"] = len(packed)
        sessions = len({note_sessions[note] for note in packed})
        output[f"sessions_tokens_{budget}"] = sessions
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
    budget_encoding: Any,
    frozen_candidates: Mapping[tuple[str, str, str, str], Sequence[str]] | None = None,
    evaluation_split_filter: str = "all",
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
        case_queries = [
            (
                query,
                _split(benchmark, split or "all", case.case_id, query.query_id),
            )
            for query in loaded_condition.queries_by_case.get(case.case_id, ())
        ]
        if evaluation_split_filter != "all":
            case_queries = [
                (query, evaluation_split)
                for query, evaluation_split in case_queries
                if evaluation_split == evaluation_split_filter
            ]
        # The partition is assigned at case level, so an empty query list means
        # this case cannot contribute to the requested split. Skip document
        # loading and embedding rather than indexing the opposite partition.
        if not case_queries:
            continue
        note_case = _load_note_case(
            condition=loaded_condition, case=case, budget_encoding=budget_encoding
        )
        document_by_id = {document.unit_id: document for document in note_case.documents}
        field_seconds = ranker.index(note_case.documents)
        token_counts = {
            note.filename: len(budget_encoding.encode(
                render_note_body(note), disallowed_special=()
            ))
            for note in note_case.notes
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
        for query, evaluation_split in case_queries:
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
            if frozen_candidates is None:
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
                candidate_session_count = len(fused.candidate_ids)
            else:
                key = (benchmark, split or "all", case.case_id, query.query_id)
                if key not in frozen_candidates:
                    # Frozen filter exports contain only questions with resolvable
                    # exact note evidence.  Keep ranking's denominator identical:
                    # an invalid benchmark source ID is not a retrieval failure.
                    if note_status != "evaluable":
                        continue
                    raise ValueError(f"no frozen candidates for {key}")
                known_ids = set(note_case.note_sessions)
                candidate_ids = tuple(frozen_candidates[key])
                unknown_ids = set(candidate_ids) - known_ids
                if unknown_ids:
                    raise ValueError(
                        f"frozen candidates for {key} contain unknown notes: "
                        + ", ".join(sorted(unknown_ids))
                    )
                provenance = {
                    note_id: FusedCandidate(
                        session_id=note_id,
                        matched_by_tags=True,
                        matched_by_body=False,
                        matched_by_facet=False,
                        tier=1,
                    )
                    for note_id in candidate_ids
                }
                candidate_session_count = len({
                    note_case.note_sessions[note_id] for note_id in candidate_ids
                })
            raw = extractor.score_query(query.question, provenance)
            normalized_raw = normalize_signals(raw)
            needed_profiles = {
                condition.deterministic_profile for condition in conditions
            }
            deterministic_profiles = {}
            for profile in needed_profiles:
                if profile not in DETERMINISTIC_PROFILES:
                    raise ValueError(f"unknown deterministic profile: {profile}")
                profile_scores = weighted_scores(
                    normalized_raw, DETERMINISTIC_PROFILES[profile]
                )
                deterministic_profiles[profile] = minmax_normalize({
                    note_id: profile_scores[note_id] for note_id in candidate_ids
                })
            timed_fields = ranker.score_fields(query.question, candidate_ids)
            normalized_fields = {
                field: minmax_normalize(scores)
                for field, scores in timed_fields.scores.items()
            }
            representations = {
                name: _mix_fields(normalized_fields, weights)
                for name, weights in FIELD_MIXES.items()
                if all(field in normalized_fields for field in weights)
            }
            answer = {note_id: answer_scores_all[note_id] for note_id in candidate_ids}
            temporal = {
                note_id: temporal_support_score(query.question, document_by_id[note_id])
                for note_id in candidate_ids
            }
            candidate_note_sessions = {
                note_id: note_case.note_sessions[note_id] for note_id in candidate_ids
            }
            concentration_context = (
                build_evidence_concentration_context(
                    query.question,
                    tuple(document_by_id[note_id] for note_id in candidate_ids),
                )
                if any(
                    condition.duplicate_penalty
                    or condition.aspect_coverage_bonus
                    or condition.session_repeat_penalty
                    for condition in conditions
                )
                else None
            )
            base_elapsed = time.perf_counter() - started
            evaluable = note_status == "evaluable"
            session_evaluable = session_status == "evaluable"
            for condition in conditions:
                ranking_started = time.perf_counter()
                deterministic = deterministic_profiles[
                    condition.deterministic_profile
                ]
                scores = _compose_scores(
                    deterministic,
                    representations.get(condition.representation or ""),
                    answer,
                    temporal,
                    condition,
                )
                uses_concentration_reranker = bool(
                    condition.duplicate_penalty
                    or condition.aspect_coverage_bonus
                    or condition.session_repeat_penalty
                )
                if scores and uses_concentration_reranker:
                    assert concentration_context is not None
                    base_scores = selected_ranking_scores(
                        condition,
                        deterministic=deterministic,
                        normalized_fields=normalized_fields,
                        answer=answer,
                        temporal=temporal,
                        note_sessions=candidate_note_sessions,
                    )
                    ranked = rerank_for_evidence_concentration(
                        base_scores,
                        candidate_note_sessions,
                        concentration_context,
                        duplicate_penalty=condition.duplicate_penalty,
                        aspect_coverage_bonus=condition.aspect_coverage_bonus,
                        session_repeat_penalty=condition.session_repeat_penalty,
                        depth=condition.rerank_depth,
                    )
                else:
                    ranked = rank_notes(
                        scores,
                        note_case.note_sessions,
                        strategy=condition.strategy,
                        session_mode=condition.session_mode,
                        session_prior_weight=condition.session_prior_weight,
                    ) if scores else ()
                metrics = _ranking_metrics(ranked, gold_notes, token_counts) if evaluable else {
                    "first_gold_note_rank": None,
                    "note_mrr_at_20": None,
                    "all_gold_reachable": None,
                    "last_gold_note_rank": None,
                    "notes_to_all_gold": None,
                    "excess_notes_to_all_gold": None,
                    "all_gold_note_concentration": None,
                    "tokens_to_all_gold": None,
                    "excess_tokens_to_all_gold": None,
                    "all_gold_token_concentration": None,
                    **{f"note_hit_at_{cutoff}": None for cutoff in NOTE_CUTOFFS},
                    **{f"note_recall_at_{cutoff}": None for cutoff in NOTE_CUTOFFS},
                    **{f"note_every_gold_at_{cutoff}": None for cutoff in NOTE_CUTOFFS},
                }
                session_metrics = _session_metrics(
                    ranked, note_case.note_sessions, gold_sessions
                ) if session_evaluable else {
                    "first_gold_session_rank": None,
                    "session_mrr_at_5": None,
                    "session_hit_at_5": None,
                }
                budget_metrics = _budget_metrics(
                    ranked,
                    gold_notes,
                    note_case.note_sessions,
                    token_counts,
                    budgets,
                    evidence_answer_ends=(
                        note_case.evidence_answer_ends
                        if benchmark.startswith("longmemeval") else None
                    ),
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
                    "evaluation_split": evaluation_split,
                    "condition": condition.name,
                    "family": condition.family,
                    "representation": condition.representation or "deterministic",
                    "neural_weight": condition.neural_weight,
                    "deterministic_profile": condition.deterministic_profile,
                    "strategy": condition.strategy,
                    "session_prior_weight": condition.session_prior_weight,
                    "session_mode": condition.session_mode,
                    "answer_weight": condition.answer_weight,
                    "temporal_weight": condition.temporal_weight,
                    "duplicate_penalty": condition.duplicate_penalty,
                    "aspect_coverage_bonus": condition.aspect_coverage_bonus,
                    "session_repeat_penalty": condition.session_repeat_penalty,
                    "rerank_depth": condition.rerank_depth,
                    "case_id": case.case_id,
                    "query_id": query.query_id,
                    "question_type": query.question_type,
                    "question": query.question,
                    "annotation_status": note_status,
                    "annotation_details": _pipe((*note_details, *session_details)),
                    "evaluable": evaluable,
                    "candidate_notes": len(candidate_ids),
                    "candidate_sessions": candidate_session_count,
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
                    "ranked_note_ids": "|".join(ranked),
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
        reachable = [row for row in evaluable if row["all_gold_reachable"]]
        multi_gold = [row for row in evaluable if int(row["gold_notes"] or 0) > 1]
        multi_gold_reachable = [row for row in multi_gold if row["all_gold_reachable"]]
        first = group[0]
        summary = {
            "benchmark": benchmark,
            "evidence_target": (
                "any_answer_marker" if benchmark == "atant" else "every_exact_note"
            ),
            "condition": condition,
            "family": first["family"],
            "representation": first["representation"],
            "neural_weight": first["neural_weight"],
            "deterministic_profile": first["deterministic_profile"],
            "strategy": first["strategy"],
            "session_prior_weight": first["session_prior_weight"],
            "session_mode": first["session_mode"],
            "answer_weight": first["answer_weight"],
            "temporal_weight": first["temporal_weight"],
            "duplicate_penalty": first["duplicate_penalty"],
            "aspect_coverage_bonus": first["aspect_coverage_bonus"],
            "session_repeat_penalty": first["session_repeat_penalty"],
            "rerank_depth": first["rerank_depth"],
            "evaluation_split": evaluation_split,
            "queries": len(group),
            "evaluable_queries": len(evaluable),
            "candidate_any_gold_note": _mean(row["candidate_any_gold_note"] for row in evaluable),
            "candidate_all_gold_notes": _mean(row["candidate_all_gold_notes"] for row in evaluable),
            "candidate_gold_recall": _mean(row["candidate_gold_recall"] for row in evaluable),
            "mean_candidate_notes": _mean(row["candidate_notes"] for row in evaluable),
            "mean_candidate_sessions": _mean(row["candidate_sessions"] for row in evaluable),
            "note_mrr_at_20": _mean(row["note_mrr_at_20"] for row in evaluable),
            "mean_target_rank": _mean(
                (
                    row["first_gold_note_rank"]
                    if benchmark == "atant" else row["notes_to_all_gold"]
                )
                for row in (
                    evaluable if benchmark == "atant" else reachable
                )
            ),
            "all_gold_reachable": _mean(row["all_gold_reachable"] for row in evaluable),
            "mean_notes_to_all_gold": _mean(row["notes_to_all_gold"] for row in reachable),
            "median_notes_to_all_gold": _median(row["notes_to_all_gold"] for row in reachable),
            "mean_excess_notes_to_all_gold": _mean(
                row["excess_notes_to_all_gold"] for row in reachable
            ),
            "median_excess_notes_to_all_gold": _median(
                row["excess_notes_to_all_gold"] for row in reachable
            ),
            "mean_all_gold_note_concentration": _mean(
                row["all_gold_note_concentration"] for row in evaluable
            ),
            "mean_tokens_to_all_gold": _mean(row["tokens_to_all_gold"] for row in reachable),
            "mean_excess_tokens_to_all_gold": _mean(
                row["excess_tokens_to_all_gold"] for row in reachable
            ),
            "mean_all_gold_token_concentration": _mean(
                row["all_gold_token_concentration"] for row in evaluable
            ),
            "multi_gold_queries": len(multi_gold),
            "multi_gold_reachable": _mean(
                row["all_gold_reachable"] for row in multi_gold
            ),
            "multi_gold_mean_notes_to_all_gold": _mean(
                row["notes_to_all_gold"] for row in multi_gold_reachable
            ),
            "multi_gold_mean_excess_notes_to_all_gold": _mean(
                row["excess_notes_to_all_gold"] for row in multi_gold_reachable
            ),
            "multi_gold_mean_all_gold_note_concentration": _mean(
                row["all_gold_note_concentration"] for row in multi_gold
            ),
            "session_mrr_at_5": _mean(row["session_mrr_at_5"] for row in evaluable),
            "mean_query_seconds_shared": _mean(row["query_seconds_shared"] for row in evaluable),
            "mean_embedding_query_seconds": _mean(row["embedding_query_seconds"] for row in evaluable),
            "mean_ranking_seconds": _mean(row["ranking_seconds"] for row in evaluable),
        }
        for cutoff in NOTE_CUTOFFS:
            summary[f"note_hit_at_{cutoff}"] = _mean(
                row[f"note_hit_at_{cutoff}"] for row in evaluable
            )
            summary[f"note_recall_at_{cutoff}"] = _mean(
                row[f"note_recall_at_{cutoff}"] for row in evaluable
            )
            summary[f"note_every_gold_at_{cutoff}"] = _mean(
                row[f"note_every_gold_at_{cutoff}"] for row in evaluable
            )
            summary[f"target_at_{cutoff}"] = (
                summary[f"note_hit_at_{cutoff}"]
                if benchmark == "atant"
                else summary[f"note_every_gold_at_{cutoff}"]
            )
            summary[f"multi_gold_every_at_{cutoff}"] = _mean(
                row[f"note_every_gold_at_{cutoff}"] for row in multi_gold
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


def summarize_gold_note_counts(
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Describe annotated evidence demand independently of ranking quality."""
    groups: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for row in rows:
        if not row.get("evaluable") or row.get("gold_notes") is None:
            continue
        question_type = str(row.get("question_type") or "unknown")
        benchmark = str(row["benchmark"])
        for evaluation_split in (str(row["evaluation_split"]), "all"):
            groups[(benchmark, evaluation_split, question_type)].append(
                int(row["gold_notes"])
            )
    output = []
    for (benchmark, evaluation_split, question_type), values in sorted(groups.items()):
        counts = Counter(values)
        output.append({
            "benchmark": benchmark,
            "evaluation_split": evaluation_split,
            "question_type": question_type,
            "evaluable_queries": len(values),
            "mean_gold_notes": _mean(values),
            "median_gold_notes": _median(values),
            "min_gold_notes": min(values),
            "max_gold_notes": max(values),
            "multi_gold_queries": sum(value > 1 for value in values),
            "multi_gold_fraction": _mean(value > 1 for value in values),
            "gold_note_count_distribution": "|".join(
                f"{count}:{counts[count]}" for count in sorted(counts)
            ),
        })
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
        exact_group = [row for row in group if row["benchmark"] != "atant"]
        if not exact_group:
            exact_group = group
        macro.append({
            "condition": condition,
            "benchmarks": len(group),
            "exact_evidence_benchmarks": len(exact_group),
            "macro_all_gold_note_concentration": _mean(
                row["mean_all_gold_note_concentration"] for row in exact_group
            ),
            "macro_multi_gold_note_concentration": _mean(
                row["multi_gold_mean_all_gold_note_concentration"]
                for row in exact_group
            ),
            "macro_all_gold_reachable": _mean(
                row["all_gold_reachable"] for row in exact_group
            ),
            "macro_mean_notes_to_all_gold": _mean(
                row["mean_notes_to_all_gold"] for row in exact_group
            ),
            "macro_mean_excess_notes_to_all_gold": _mean(
                row["mean_excess_notes_to_all_gold"] for row in exact_group
            ),
            "macro_multi_gold_mean_excess_notes_to_all_gold": _mean(
                row["multi_gold_mean_excess_notes_to_all_gold"]
                for row in exact_group
            ),
            "macro_multi_gold_mean_notes_to_all_gold": _mean(
                row["multi_gold_mean_notes_to_all_gold"] for row in exact_group
            ),
            "macro_all_gold_token_concentration": _mean(
                row["mean_all_gold_token_concentration"] for row in exact_group
            ),
            **{
                f"macro_note_every_gold_at_{cutoff}": _mean(
                    row[f"note_every_gold_at_{cutoff}"] for row in exact_group
                )
                for cutoff in CONCENTRATION_CUTOFFS
            },
            **{
                f"macro_multi_gold_every_at_{cutoff}": _mean(
                    row[f"multi_gold_every_at_{cutoff}"] for row in exact_group
                )
                for cutoff in CONCENTRATION_CUTOFFS
            },
            "macro_hit_tokens_2048": _mean(row["hit_tokens_2048"] for row in group),
            "macro_recall_tokens_2048": _mean(row["recall_tokens_2048"] for row in group),
            "macro_all_gold_tokens_2048": _mean(row["all_gold_tokens_2048"] for row in group),
            "macro_note_mrr_at_20": _mean(row["note_mrr_at_20"] for row in group),
            "macro_note_hit_at_5": _mean(row["note_hit_at_5"] for row in group),
        })
    if not macro:
        raise ValueError("development split produced no selectable results")
    selected = max(macro, key=lambda row: (
        row["macro_all_gold_note_concentration"] or 0.0,
        row["macro_multi_gold_note_concentration"] or 0.0,
        row["macro_note_every_gold_at_8"] or 0.0,
        row["macro_note_every_gold_at_12"] or 0.0,
        row["macro_note_every_gold_at_20"] or 0.0,
        row["macro_all_gold_token_concentration"] or 0.0,
        row["macro_all_gold_tokens_2048"] or 0.0,
        row["macro_recall_tokens_2048"] or 0.0,
        row["macro_note_mrr_at_20"] or 0.0,
        row["condition"],
    ))
    return str(selected["condition"]), macro


def select_operating_points(
    selection_rows: Sequence[Mapping[str, Any]],
    *,
    normalized_concentration: str,
) -> dict[str, str]:
    """Select named ranking tradeoffs from development results only."""
    if not selection_rows:
        raise ValueError("development split produced no operating points")

    def negative(value: Any) -> float:
        return -float(value) if value is not None else float("-inf")

    coverage = max(selection_rows, key=lambda row: (
        row["macro_hit_tokens_2048"] or 0.0,
        row["macro_recall_tokens_2048"] or 0.0,
        row["macro_all_gold_tokens_2048"] or 0.0,
        row["macro_note_mrr_at_20"] or 0.0,
        row["macro_note_hit_at_5"] or 0.0,
        row["condition"],
    ))
    minimum_last_gold_rank = max(selection_rows, key=lambda row: (
        row["macro_all_gold_reachable"] or 0.0,
        negative(row["macro_mean_notes_to_all_gold"]),
        negative(row["macro_multi_gold_mean_notes_to_all_gold"]),
        row["macro_note_every_gold_at_4"] or 0.0,
        row["macro_note_every_gold_at_8"] or 0.0,
        row["macro_note_every_gold_at_12"] or 0.0,
        row["macro_all_gold_note_concentration"] or 0.0,
        row["condition"],
    ))
    return {
        "coverage": str(coverage["condition"]),
        "minimum_last_gold_rank": str(minimum_last_gold_rank["condition"]),
        "normalized_concentration": normalized_concentration,
    }


def _write_report(
    path: Path,
    summaries: Sequence[Mapping[str, Any]],
    selected: str,
    budgets: Sequence[int],
) -> None:
    normalized_selected, selection_rows = select_condition(summaries)
    operating_points = select_operating_points(
        selection_rows, normalized_concentration=normalized_selected
    )
    coverage_reference = operating_points["coverage"]
    minimum_last_gold_rank = operating_points["minimum_last_gold_rank"]
    compact_seed = "separate_equal_neural25_hybrid_answer10_temporal10"
    keep = {
        "deterministic_note",
        "tags_neural100_note",
        "body_neural100_note",
        "combined_neural100_note",
        "separate_equal_neural100_note",
        coverage_reference,
        "combined_neural50_hybrid_50_top3",
        compact_seed,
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
    ]
    tradeoff_conditions = (
        ("Coverage-selected reference", coverage_reference),
        ("Minimum-last-gold-rank ranker", minimum_last_gold_rank),
        ("Compact pointwise seed", compact_seed),
        ("Normalized-concentration set reranker", selected),
    )

    def formatted_mean(field: str, group: Sequence[Mapping[str, Any]]) -> str:
        value = _mean(row[field] for row in group)
        return "—" if value is None else f"{value:.2f}"

    def formatted_percentage(field: str, group: Sequence[Mapping[str, Any]]) -> str:
        value = _mean(row[field] for row in group)
        return "—" if value is None else f"{value:.2%}"

    lines.extend([
        "## Selection tradeoff",
        "",
        "The coverage reference was selected by the 2,048-token objective.",
        "The minimum-last-gold-rank condition directly minimizes the position",
        "of the final gold note. The normalized condition divides that prefix by",
        "the query's gold-note count. All rows use identical candidates.",
        "",
        "| Split | Operating point | Mean last-gold rank | Multi-gold mean last-gold rank | Mean non-gold before last gold | Concentration | Every@4 | Every@8 | Every@12 | Every@20 | Every@24 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for evaluation_split in ("development", "evaluation"):
        for label, condition in tradeoff_conditions:
            group = [
                row for row in summaries
                if row["evaluation_split"] == evaluation_split
                and row["condition"] == condition
            ]
            if not group:
                continue
            lines.append(
                f"| {evaluation_split} | {label} | "
                f"{formatted_mean('mean_notes_to_all_gold', group)} | "
                f"{formatted_mean('multi_gold_mean_notes_to_all_gold', group)} | "
                f"{formatted_mean('mean_excess_notes_to_all_gold', group)} | "
                f"{formatted_percentage('mean_all_gold_note_concentration', group)} | "
                f"{formatted_percentage('note_every_gold_at_4', group)} | "
                f"{formatted_percentage('note_every_gold_at_8', group)} | "
                f"{formatted_percentage('note_every_gold_at_12', group)} | "
                f"{formatted_percentage('note_every_gold_at_20', group)} | "
                f"{formatted_percentage('note_every_gold_at_24', group)} |"
            )
    lines.extend([
        "",
        "## Held-out note retrieval",
        "",
        "| Benchmark | Evaluable queries | Condition | Every@4 | Every@8 | Every@12 | Every@16 | Every@20 | Every@24 | Mean notes to all | Mean excess | Concentration |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in heldout:
        lines.append(
            f"| {row['benchmark']} | {int(row['evaluable_queries'])} | {row['condition']} | "
            f"{row['note_every_gold_at_4']:.4f} | {row['note_every_gold_at_8']:.4f} | "
            f"{row['note_every_gold_at_12']:.4f} | {row['note_every_gold_at_16']:.4f} | "
            f"{row['note_every_gold_at_20']:.4f} | {row['note_every_gold_at_24']:.4f} | "
            f"{row['mean_notes_to_all_gold']:.2f} | "
            f"{row['mean_excess_notes_to_all_gold']:.2f} | "
            f"{row['mean_all_gold_note_concentration']:.4f} |"
        )
    lines.extend([
        "",
        "The canonical selection target is the mean rank of the final gold note.",
        "Concentration is `gold note count / last gold rank`, with zero assigned",
        "when any gold note is unreachable; it and MRR remain secondary diagnostics",
        "in `summary.csv`.",
        "The direct minimum-last-gold-rank operating point is reported separately because",
        "normalizing by each query's gold-note count can select a different ranker.",
        "",
        f"Token budgets evaluated: {', '.join(str(value) for value in budgets)}.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def analyze_saved_rankings(
    path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Measure all-gold concentration from a saved selected ranking.

    This migration path lets earlier complete Experiment 5 runs gain the new
    note-count metrics without recomputing embeddings. Token concentration is
    produced by fresh canonical runs, whose per-note body token counts are
    available in memory.
    """
    details: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if str(row.get("evaluable", "")).lower() not in {"true", "1"}:
                continue
            gold = frozenset(filter(None, str(row.get("gold_note_ids", "")).split("|")))
            full_ranking = str(row.get("ranked_note_ids", ""))
            ranked = tuple(filter(None, full_ranking.split("|")))
            if not ranked:
                ranked = tuple(filter(None, str(row.get("top_20_note_ids", "")).split("|")))
            if not gold:
                continue
            candidate_notes = int(float(row.get("candidate_notes") or len(ranked)))
            ranking_complete = bool(full_ranking) or len(ranked) >= candidate_notes
            metrics = _ranking_metrics(ranked, gold)
            if not ranking_complete:
                for cutoff in NOTE_CUTOFFS:
                    if cutoff > len(ranked):
                        metrics[f"note_hit_at_{cutoff}"] = None
                        metrics[f"note_recall_at_{cutoff}"] = None
                        metrics[f"note_every_gold_at_{cutoff}"] = None
            details.append({
                "ingestion_model": row.get("ingestion_model", ""),
                "benchmark": row["benchmark"],
                "benchmark_split": row.get("benchmark_split", "all"),
                "evaluation_split": row.get("evaluation_split", "all"),
                "condition": row.get("condition", ""),
                "case_id": row["case_id"],
                "query_id": row["query_id"],
                "question_type": row.get("question_type", ""),
                "gold_notes": len(gold),
                "saved_ranking_depth": len(ranked),
                "saved_ranking_complete": ranking_complete,
                **{
                    key: value for key, value in metrics.items()
                    if key not in {
                        "tokens_to_all_gold", "excess_tokens_to_all_gold",
                        "all_gold_token_concentration",
                    }
                },
            })
    groups: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in details:
        groups[(
            str(row["benchmark"]), str(row["evaluation_split"]),
            str(row["condition"]),
        )].append(row)
    summaries: list[dict[str, Any]] = []
    for (benchmark, evaluation_split, condition), group in sorted(groups.items()):
        reachable = [row for row in group if row["all_gold_reachable"]]
        multi = [row for row in group if int(row["gold_notes"]) > 1]
        multi_reachable = [row for row in multi if row["all_gold_reachable"]]
        summary: dict[str, Any] = {
            "ingestion_model": group[0]["ingestion_model"],
            "benchmark": benchmark,
            "evaluation_split": evaluation_split,
            "condition": condition,
            "queries": len(group),
            "multi_gold_queries": len(multi),
            "complete_saved_rankings": _mean(
                row["saved_ranking_complete"] for row in group
            ),
            "maximum_saved_ranking_depth": max(
                int(row["saved_ranking_depth"]) for row in group
            ),
            "all_gold_reachable": _mean(row["all_gold_reachable"] for row in group),
            "mean_notes_to_all_gold": _mean(row["notes_to_all_gold"] for row in reachable),
            "median_notes_to_all_gold": _median(row["notes_to_all_gold"] for row in reachable),
            "mean_excess_notes_to_all_gold": _mean(
                row["excess_notes_to_all_gold"] for row in reachable
            ),
            "mean_all_gold_note_concentration": _mean(
                row["all_gold_note_concentration"] for row in group
            ),
            "multi_gold_reachable": _mean(row["all_gold_reachable"] for row in multi),
            "multi_gold_mean_notes_to_all_gold": _mean(
                row["notes_to_all_gold"] for row in multi_reachable
            ),
            "multi_gold_mean_excess_notes_to_all_gold": _mean(
                row["excess_notes_to_all_gold"] for row in multi_reachable
            ),
            "multi_gold_mean_all_gold_note_concentration": _mean(
                row["all_gold_note_concentration"] for row in multi
            ),
        }
        for cutoff in CONCENTRATION_CUTOFFS:
            values = [row[f"note_every_gold_at_{cutoff}"] for row in group]
            multi_values = [row[f"note_every_gold_at_{cutoff}"] for row in multi]
            summary[f"note_every_gold_at_{cutoff}"] = (
                None if any(value is None for value in values) else _mean(values)
            )
            summary[f"multi_gold_every_at_{cutoff}"] = (
                None
                if any(value is None for value in multi_values)
                else _mean(multi_values)
            )
        summaries.append(summary)
    return details, summaries


def _write_concentration_report(
    path: Path,
    summaries: Sequence[Mapping[str, Any]],
    source: Path,
) -> None:
    incomplete = any(
        float(row.get("complete_saved_rankings") or 0.0) < 1.0 for row in summaries
    )
    lines = [
        "# Experiment 5: all-gold note concentration",
        "",
        f"Source ranking: `{_portable_path(source)}`.",
        "",
        "Concentration is `gold note count / rank of the last gold note`. It is",
        "zero when the candidate ranking cannot reach every gold note.",
        "",
        "| Benchmark | Split | Queries | Multi-gold | Every@4 | Every@8 | Every@12 | Every@16 | Every@20 | Every@24 | Mean notes to all | Mean excess | Concentration |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    if incomplete:
        lines[6:6] = [
            "Some legacy rows save only the top 20 notes. Their Every@4 through",
            "Every@20 values are exact, while their concentration is a conservative",
            "lower bound that assigns zero when all gold is not present by rank 20.",
            "Every@24 is unavailable for those rows.",
            "",
        ]
    def percentage(value: Any) -> str:
        return "—" if value is None else f"{float(value):.2%}"
    for row in summaries:
        lines.append(
            f"| {row['benchmark']} | {row['evaluation_split']} | {row['queries']} | "
            f"{row['multi_gold_queries']} | "
            + " | ".join(
                percentage(row[f"note_every_gold_at_{cutoff}"])
                for cutoff in CONCENTRATION_CUTOFFS
            )
            + f" | {float(row['mean_notes_to_all_gold'] or 0):.2f}"
            f" | {float(row['mean_excess_notes_to_all_gold'] or 0):.2f}"
            f" | {float(row['mean_all_gold_note_concentration'] or 0):.2%} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        choices=("retrieval-units", "last-gold-weight-search", "all"),
        default="all",
    )
    parser.add_argument(
        "--search-profile",
        choices=("full", "core-base"),
        default="full",
        help=(
            "For last-gold-weight-search, run the exhaustive grid or the "
            "first-stage base-ranker sweep."
        ),
    )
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
    parser.add_argument(
        "--evaluation-split",
        choices=("all", "development", "evaluation"),
        default="all",
        help="Run all queries or only the stable development/evaluation partition.",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help=(
            "Aggregate and release per-query rows after each benchmark. Use for "
            "large development weight searches; selected/evaluation rows are omitted."
        ),
    )
    parser.add_argument(
        "--analyze-ranked-results",
        type=Path,
        help="Compute all-gold note concentration from an existing selected_per_query.csv",
    )
    parser.add_argument(
        "--candidate-results",
        type=Path,
        action="append",
        help="Experiment 3 channel_candidates.csv to freeze note filtering",
    )
    parser.add_argument(
        "--candidate-condition",
        choices=("tags", "tags_gated_facet", "lexical_tags", "dense_tags"),
        default="tags",
    )
    parser.add_argument(
        "--filter-candidates",
        type=Path,
        help="candidate_sets.csv emitted by filter_recovery_audit.py",
    )
    parser.add_argument(
        "--filter-policy",
        choices=("standard", "conservative_recovery", "all_notes"),
        default="standard",
    )
    parser.add_argument(
        "--recompute-candidates",
        action="store_true",
        help=(
            "Explicitly use the legacy built-in candidate filter. Paper runs "
            "must instead pass Experiment 3's frozen --candidate-results."
        ),
    )
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    import tiktoken

    args = parse_args(argv)
    if args.analyze_ranked_results is not None:
        details, summaries = analyze_saved_rankings(args.analyze_ranked_results)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        _write_csv(args.output_dir / "all_gold_concentration_per_query.csv", details)
        _write_csv(args.output_dir / "all_gold_concentration_summary.csv", summaries)
        _write_concentration_report(
            args.output_dir / "all_gold_concentration.md",
            summaries,
            args.analyze_ranked_results,
        )
        (args.output_dir / "all_gold_concentration_run.json").write_text(json.dumps({
            "experiment": "ranking_all_gold_concentration",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "git_head": _git_head(),
            "source": _portable_path(args.analyze_ranked_results),
            "source_sha256": _sha256(args.analyze_ranked_results),
            "note_cutoffs": CONCENTRATION_CUTOFFS,
            "concentration_definition": (
                "gold note count divided by the rank of the last gold note; "
                "zero when any gold note is unreachable"
            ),
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote all-gold concentration analysis to {args.output_dir}")
        return
    candidate_sources = int(bool(args.candidate_results)) + int(
        args.filter_candidates is not None
    ) + int(args.recompute_candidates)
    if candidate_sources == 0:
        raise SystemExit(
            "Experiment 5 requires frozen universal-filter candidates via "
            "--filter-candidates. Legacy Experiment 3 candidates remain "
            "available through --candidate-results."
        )
    if candidate_sources > 1:
        raise SystemExit(
            "choose exactly one of --filter-candidates, --candidate-results, "
            "or --recompute-candidates"
        )
    all_conditions = (
        build_core_last_gold_conditions()
        if args.phase == "last-gold-weight-search"
        and args.search_profile == "core-base"
        else build_last_gold_weight_conditions()
        if args.phase == "last-gold-weight-search"
        else build_conditions()
    )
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
    frozen_candidates = (
        load_filter_candidate_sets(
            args.filter_candidates,
            policy=args.filter_policy,
            expected_ingestion_model=args.ingestion_model,
        )
        if args.filter_candidates is not None
        else load_frozen_candidate_sets_many(
            args.candidate_results,
            condition=args.candidate_condition,
            expected_ingestion_model=args.ingestion_model,
        )
        if args.candidate_results else None
    )
    catalog = _catalog(args.corpus_version, args.corpus_root, args.ingestion_model)
    budget_encoding = tiktoken.get_encoding("o200k_base")
    required_embedding_fields = tuple(sorted({
        field
        for condition in conditions
        if condition.neural_weight and condition.representation
        for field in FIELD_MIXES[condition.representation]
    })) or ("combined",)
    ranker = MultiFieldEmbeddingRanker(
        args.model,
        fields=required_embedding_fields,
        device=args.device,
        cache_dir=args.model_cache,
        local_files_only=not args.allow_download,
    )
    rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    indexing_rows: list[dict[str, Any]] = []
    identities: dict[str, Any] = {}
    datasets: dict[str, str] = {}
    for benchmark in benchmarks:
        benchmark_rows: list[dict[str, Any]] = []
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
                budget_encoding=budget_encoding,
                frozen_candidates=frozen_candidates,
                evaluation_split_filter=args.evaluation_split,
            )
            benchmark_rows.extend(condition_rows)
            indexing_rows.extend(condition_indexing)
            case_dirs.extend(loaded.case_dirs.values())
        identities[benchmark] = _manifest_identity(case_dirs)
        for row in benchmark_rows:
            row["ingestion_model"] = args.ingestion_model
        summaries.extend(summarize(benchmark_rows, budgets))
        if not args.summary_only:
            rows.extend(benchmark_rows)
        del benchmark_rows
    for row in indexing_rows:
        row["ingestion_model"] = args.ingestion_model
    for row in summaries:
        row["ingestion_model"] = args.ingestion_model
    normalized_selected, selection_rows = select_condition(summaries)
    operating_points = select_operating_points(
        selection_rows, normalized_concentration=normalized_selected
    )
    selected = (
        operating_points["minimum_last_gold_rank"]
        if args.phase == "last-gold-weight-search"
        else normalized_selected
    )
    for row in selection_rows:
        row["ingestion_model"] = args.ingestion_model
    args.output_dir.mkdir(parents=True, exist_ok=True)
    bulky_fields = {
        "question", "annotation_details", "gold_note_ids", "gold_session_ids",
        "top_20_note_ids", "ranked_note_ids",
    }
    retained_evaluation_conditions = {
        "deterministic_note",
        "tags_neural100_note",
        "body_neural100_note",
        "combined_neural100_note",
        "separate_equal_neural100_note",
        selected,
        *operating_points.values(),
    }
    compact_rows = [] if args.summary_only else [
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
    if not args.summary_only:
        _write_csv(args.output_dir / "per_query.csv", compact_rows)
        _write_csv(args.output_dir / "queries.csv", list(query_rows_by_id.values()))
        _write_csv(
            args.output_dir / "selected_per_query.csv",
            [row for row in rows if row["condition"] == selected],
        )
        _write_csv(
            args.output_dir / "operating_points_per_query.csv",
            [row for row in rows if row["condition"] in operating_points.values()],
        )
        _write_csv(
            args.output_dir / "gold_note_counts_by_question_type.csv",
            summarize_gold_note_counts(
                [row for row in rows if row["condition"] == selected]
            ),
        )
    _write_csv(args.output_dir / "summary.csv", summaries)
    _write_csv(args.output_dir / "development_selection.csv", selection_rows)
    _write_csv(args.output_dir / "offline_indexing.csv", indexing_rows)
    _write_report(args.output_dir / "summary.md", summaries, selected, budgets)
    selected_condition = next(condition for condition in conditions if condition.name == selected)
    (args.output_dir / "selected.json").write_text(json.dumps({
        "ingestion_model": args.ingestion_model,
        "condition": selected,
        "operating_points": operating_points,
        "configuration": selected_condition.__dict__,
        "primary_objective": "minimum mean rank of the final gold note",
        "exact_evidence_selection_benchmarks": [
            benchmark for benchmark in benchmarks if benchmark != "atant"
        ],
        "atant_selection_role": "secondary answer-marker Hit@k diagnostic",
        "selection_rule": (
            [
                "macro_all_gold_reachable",
                "minimum_macro_mean_notes_to_all_gold",
                "minimum_macro_multi_gold_mean_notes_to_all_gold",
                "macro_note_every_gold_at_4",
                "macro_note_every_gold_at_8",
                "macro_note_every_gold_at_12",
                "macro_all_gold_note_concentration",
            ]
            if args.phase == "last-gold-weight-search"
            else [
                "macro_all_gold_note_concentration",
                "macro_multi_gold_note_concentration",
                "macro_note_every_gold_at_8",
                "macro_note_every_gold_at_12",
                "macro_note_every_gold_at_20",
                "macro_all_gold_token_concentration",
                "macro_all_gold_tokens_2048",
                "macro_recall_tokens_2048",
                "macro_note_mrr_at_20",
            ]
        ),
        "concentration_definition": (
            "gold note count divided by the rank of the last gold note; "
            "zero when any gold note is unreachable"
        ),
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (args.output_dir / "run.json").write_text(json.dumps({
        "experiment": "ranking",
        "phase": args.phase,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_head": _git_head(),
        "corpus_version": args.corpus_version,
        "ingestion_model": args.ingestion_model,
        "benchmarks": benchmarks,
        "evaluation_split_filter": args.evaluation_split,
        "summary_only": args.summary_only,
        "dataset_sha256": datasets,
        "manifest_identity": identities,
        "model": args.model,
        "model_parameter_count": ranker.parameter_count,
        "model_revision": _cached_model_revision(args.model, args.model_cache),
        "model_cache": _portable_path(args.model_cache),
        "device": args.device,
        "search_profile": args.search_profile,
        "local_files_only": not args.allow_download,
        "max_sequence_length": ranker.max_sequence_length,
        "budget_tokenizer": "o200k_base",
        "token_accounting": "note body only; generated tag/date heading excluded",
        "token_budgets": budgets,
        "note_cutoffs": NOTE_CUTOFFS,
        "conditions": [condition.__dict__ for condition in conditions],
        "selected_condition": selected,
        "operating_points": operating_points,
        "case_limit": case_limit,
        "query_limit": query_limit,
        "candidate_results": (
            [_portable_path(path) for path in args.candidate_results]
            if args.candidate_results else None
        ),
        "candidate_results_sha256": (
            [_sha256(path) for path in args.candidate_results]
            if args.candidate_results else None
        ),
        "candidate_condition": (
            args.candidate_condition if args.candidate_results else None
        ),
        "filter_candidates": (
            _portable_path(args.filter_candidates)
            if args.filter_candidates is not None else None
        ),
        "filter_candidates_sha256": (
            _sha256(args.filter_candidates)
            if args.filter_candidates is not None else None
        ),
        "filter_policy": (
            args.filter_policy if args.filter_candidates is not None else None
        ),
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"selected {selected}")
    print(f"wrote {args.output_dir}")


if __name__ == "__main__":
    main()
