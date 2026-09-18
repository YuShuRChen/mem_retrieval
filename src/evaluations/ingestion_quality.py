"""Read-only quality analysis for completed LoCoMo ingestion corpora."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Mapping, Sequence

from src.benchmarks.locomo import LocomoAdapter
from src.benchmarks.ingestion_profiles import render_interaction_messages
from src.evaluations.evaluation.note_index import build_note_source_index
from src.benchmarks.locomo_rendering import LocomoInteractionRenderer
from src.methods.tag_graph.canonical import NA
from src.methods.tag_graph.ingestion.evidence import match_evidence
from src.methods.tag_graph.ingestion.extraction_contracts import EvidenceStatus
from src.methods.tag_graph.ingestion.formatting import build_stored_note_text
from src.methods.tag_graph.ingestion.validation import validate_final_tag_path
from src.methods.tag_graph.notes import parse_note
from src.methods.tag_graph.ontology import parse_ontology
from src.methods.tag_graph.retrieval.corpus_stats import tokenize_tag
from src.methods.tag_graph.util import query_tokens


DEFAULT_MODELS = ("gemma", "qwen3-small", "gpt-oss")
GENERIC_TAG_TOKENS = {
    "action",
    "activity",
    "attribute",
    "event",
    "fact",
    "goal",
    "location",
    "object",
    "organization",
    "person",
    "preference",
    "reason",
    "system",
    "time",
    "topic",
    "value",
}


@dataclass(frozen=True)
class ParsedNoteRecord:
    source_id: str
    filename: str
    body: str
    tags: tuple[tuple[str, str], ...]

    @property
    def semantic_tags(self) -> tuple[str, ...]:
        return tuple(tag for _category, tag in self.tags if tag != NA)

    @property
    def semantic_tag_tokens(self) -> frozenset[str]:
        tokens: set[str] = set()
        for tag in self.semantic_tags:
            tokens.update(tokenize_tag(tag))
        return frozenset(tokens - GENERIC_TAG_TOKENS)


def _percent(numerator: int | float, denominator: int | float) -> float:
    return 0.0 if not denominator else 100.0 * numerator / denominator


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _read_cache_payload(path: Path) -> Mapping[str, Any] | None:
    try:
        envelope = json.loads(path.read_text(encoding="utf-8"))
        text = envelope.get("text") if isinstance(envelope, dict) else None
        payload = json.loads(text) if isinstance(text, str) else None
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _source_texts_by_hash(case, renderer) -> dict[str, tuple[str, ...]]:
    sources: dict[str, set[str]] = defaultdict(set)
    for interaction in case.interactions:
        source = renderer.render(interaction).prompt_user_text
        digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
        sources[digest].add(source)
    return {
        digest: tuple(sorted(values))
        for digest, values in sources.items()
    }


def _analyze_extraction_caches(
    case_dir: Path,
    *,
    sources_by_hash: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    records = 0
    associated_records = 0
    ambiguous_source_records = 0
    concepts = 0
    grounded_concepts = 0
    ungrounded_concepts = 0
    malformed_concepts = 0
    statuses: Counter[str] = Counter()
    types: Counter[str] = Counter()
    categories: Counter[str] = Counter()
    diagnostics: Counter[str] = Counter()
    recovery_outcomes: Counter[str] = Counter()

    for path in case_dir.glob("*.json"):
        if path.name == "ingestion_manifest.json":
            continue
        payload = _read_cache_payload(path)
        if not payload or not isinstance(payload.get("_extraction"), dict):
            continue

        records += 1
        metadata = payload["_extraction"]
        status = str(metadata.get("status", "unknown"))
        statuses[status] += 1
        source_hash = str(metadata.get("source_hash", ""))
        possible_sources = tuple(sources_by_hash.get(source_hash, ()))
        if possible_sources:
            associated_records += 1
        if len(possible_sources) > 1:
            ambiguous_source_records += 1

        raw_diagnostics = metadata.get("diagnostics")
        if isinstance(raw_diagnostics, dict):
            for key in (
                "raw_count",
                "raw_duplicate_count",
                "safe_repair_count",
                "llm_repair_count",
                "hard_invalid_count",
                "full_retry_count",
                "rejected_count",
            ):
                value = raw_diagnostics.get(key, 0)
                if isinstance(value, int) and not isinstance(value, bool):
                    diagnostics[key] += value
            outcome = raw_diagnostics.get("recovery_outcome")
            if outcome:
                recovery_outcomes[str(outcome)] += 1

        raw_concepts = payload.get("concepts")
        if not isinstance(raw_concepts, list):
            continue
        for concept in raw_concepts:
            concepts += 1
            if not isinstance(concept, dict):
                malformed_concepts += 1
                continue
            types[str(concept.get("type", "missing"))] += 1
            categories[str(concept.get("category", "missing"))] += 1
            evidence = concept.get("evidence")
            if not possible_sources:
                ungrounded_concepts += 1
                continue
            matches = [
                match_evidence(evidence, current_source=source)
                for source in possible_sources
            ]
            if any(match.status is EvidenceStatus.CURRENT_SOURCE for match in matches):
                grounded_concepts += 1
            else:
                ungrounded_concepts += 1

    return {
        "records": records,
        "associated_records": associated_records,
        "association_rate_pct": _percent(associated_records, records),
        "ambiguous_source_records": ambiguous_source_records,
        "concepts": concepts,
        "grounded_concepts": grounded_concepts,
        "grounding_rate_pct": _percent(grounded_concepts, concepts),
        "ungrounded_concepts": ungrounded_concepts,
        "malformed_concepts": malformed_concepts,
        "statuses": dict(sorted(statuses.items())),
        "types": dict(sorted(types.items())),
        "categories": dict(sorted(categories.items())),
        "diagnostics": dict(sorted(diagnostics.items())),
        "recovery_outcomes": dict(sorted(recovery_outcomes.items())),
    }


def _semantic_tags(note) -> tuple[tuple[str, str], ...]:
    return tuple((category, tag) for category, tag in note.tags if tag != NA)


def _load_case_notes(
    case,
    case_dir: Path,
    *,
    renderer: LocomoInteractionRenderer,
) -> tuple[dict[str, ParsedNoteRecord], dict[str, Any]]:
    source_index = build_note_source_index(case, note_identity_version="compact_v0")
    interaction_by_source = {
        interaction.source_id: interaction
        for interaction in case.interactions
    }
    expected_sources = set(interaction_by_source)
    notes_by_source: dict[str, ParsedNoteRecord] = {}
    unresolved_files: list[str] = []
    duplicate_sources: list[str] = []
    parse_errors: list[dict[str, str]] = []
    body_mismatches: list[str] = []
    invalid_tags: list[dict[str, str]] = []
    duplicate_tags = 0
    cross_category_tag_uses = 0

    ontology_path = case_dir / "ontology.md"
    ontology_errors: list[str] = []
    ontology_tags: set[str] = set()
    try:
        ontology = parse_ontology(ontology_path.read_text(encoding="utf-8"))
        ontology_tags = {
            str(node)
            for node, data in ontology.nodes(data=True)
            if data.get("type") != "alias"
        }
    except Exception as error:  # analysis must report all corrupt cases
        ontology_errors.append(f"{type(error).__name__}: {error}")

    orphan_tags: Counter[str] = Counter()
    note_paths = sorted(
        path
        for path in case_dir.glob("*.md")
        if path.name != "ontology.md"
    )
    for path in note_paths:
        entry = source_index.resolve_filename(path.name)
        # The shared evaluator currently rejects any filename containing the
        # substring "manifest".  Legitimate generated slugs can contain words
        # such as "manifestation", so fall back to the canonical date/ordinal
        # prefix for this read-only audit.
        if entry is None:
            match = re.match(r"^(\d{4}-\d{2}-\d{2}-\d{3}-)", path.name)
            if match:
                entry = source_index.by_prefix.get(match.group(1))
        if entry is None:
            unresolved_files.append(path.name)
            continue
        if entry.source_id in notes_by_source:
            duplicate_sources.append(entry.source_id)
            continue
        try:
            raw = path.read_text(encoding="utf-8")
            note = parse_note({"path": str(path), "content": raw})
        except Exception as error:  # analysis must report all corrupt notes
            parse_errors.append(
                {"filename": path.name, "error": f"{type(error).__name__}: {error}"}
            )
            continue

        interaction = interaction_by_source[entry.source_id]
        messages, metadata = render_interaction_messages(interaction, renderer)
        expected_body = build_stored_note_text(messages, metadata).strip()
        if note.content != expected_body:
            body_mismatches.append(entry.source_id)

        semantic_tags = _semantic_tags(note)
        seen: set[tuple[str, str]] = set()
        categories_by_tag: dict[str, set[str]] = defaultdict(set)
        for category, tag in semantic_tags:
            identity = (category, tag)
            if identity in seen:
                duplicate_tags += 1
            seen.add(identity)
            categories_by_tag[tag].add(category)
            try:
                validate_final_tag_path(tag)
            except Exception as error:
                invalid_tags.append(
                    {
                        "source_id": entry.source_id,
                        "tag": tag,
                        "error": f"{type(error).__name__}: {error}",
                    }
                )
            if tag not in ontology_tags:
                orphan_tags[tag] += 1

        cross_category_tag_uses += sum(
            len(categories) - 1
            for categories in categories_by_tag.values()
            if len(categories) > 1
        )

        notes_by_source[entry.source_id] = ParsedNoteRecord(
            source_id=entry.source_id,
            filename=path.name,
            body=note.content,
            tags=semantic_tags,
        )

    missing_sources = sorted(expected_sources - set(notes_by_source))
    unexpected_sources = sorted(set(notes_by_source) - expected_sources)
    return notes_by_source, {
        "expected_notes": len(case.interactions),
        "note_files": len(note_paths),
        "resolved_notes": len(notes_by_source),
        "missing_sources": missing_sources,
        "unexpected_sources": unexpected_sources,
        "unresolved_files": unresolved_files,
        "duplicate_sources": duplicate_sources,
        "parse_errors": parse_errors,
        "body_mismatches": body_mismatches,
        "invalid_tags": invalid_tags,
        "duplicate_tags": duplicate_tags,
        "cross_category_tag_uses": cross_category_tag_uses,
        "orphan_tags": dict(sorted(orphan_tags.items())),
        "ontology_errors": ontology_errors,
        "ontology_canonical_nodes": len(ontology_tags),
    }


def _merge_extraction_summaries(items: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    totals = Counter()
    statuses: Counter[str] = Counter()
    types: Counter[str] = Counter()
    categories: Counter[str] = Counter()
    diagnostics: Counter[str] = Counter()
    recovery_outcomes: Counter[str] = Counter()
    for item in items:
        for key in (
            "records",
            "associated_records",
            "ambiguous_source_records",
            "concepts",
            "grounded_concepts",
            "ungrounded_concepts",
            "malformed_concepts",
        ):
            totals[key] += int(item.get(key, 0))
        statuses.update(item.get("statuses", {}))
        types.update(item.get("types", {}))
        categories.update(item.get("categories", {}))
        diagnostics.update(item.get("diagnostics", {}))
        recovery_outcomes.update(item.get("recovery_outcomes", {}))
    return {
        **dict(totals),
        "association_rate_pct": _percent(totals["associated_records"], totals["records"]),
        "grounding_rate_pct": _percent(totals["grounded_concepts"], totals["concepts"]),
        "statuses": dict(sorted(statuses.items())),
        "types": dict(sorted(types.items())),
        "categories": dict(sorted(categories.items())),
        "diagnostics": dict(sorted(diagnostics.items())),
        "recovery_outcomes": dict(sorted(recovery_outcomes.items())),
    }


def _qa_tag_signal(
    *,
    queries,
    notes_by_case: Mapping[str, Mapping[str, ParsedNoteRecord]],
    participant_tokens_by_case: Mapping[str, frozenset[str]],
) -> dict[str, Any]:
    evidence_questions = 0
    evidence_notes = 0
    missing_evidence_notes = 0
    question_overlap_notes = 0
    answer_overlap_notes = 0
    either_overlap_notes = 0
    no_memory_evidence_notes = 0
    any_no_memory_evidence_questions = 0
    all_evidence_answer_overlap_questions = 0
    any_evidence_answer_overlap_questions = 0
    by_category: dict[str, Counter[str]] = defaultdict(Counter)

    for query in queries:
        if query.question_type == "5" or not query.relevance.evidence_ids:
            continue
        evidence_questions += 1
        category = query.question_type
        participant_tokens = participant_tokens_by_case.get(query.case_id, frozenset())
        question_tokens = (
            query_tokens(query.question) - GENERIC_TAG_TOKENS - participant_tokens
        )
        answer_tokens = query_tokens(str(query.gold_answer)) - GENERIC_TAG_TOKENS
        per_question_answer_overlap: list[bool] = []
        per_question_no_memory: list[bool] = []
        for source_id in query.relevance.evidence_ids:
            evidence_notes += 1
            by_category[category]["evidence_notes"] += 1
            note = notes_by_case.get(query.case_id, {}).get(source_id)
            if note is None:
                missing_evidence_notes += 1
                by_category[category]["missing_evidence_notes"] += 1
                per_question_answer_overlap.append(False)
                per_question_no_memory.append(False)
                continue
            tag_tokens = note.semantic_tag_tokens
            no_memory = "system/no_memory_worthy_content" in note.semantic_tags
            question_overlap = bool(
                (tag_tokens - participant_tokens) & question_tokens
            )
            answer_overlap = bool(tag_tokens & answer_tokens)
            either_overlap = question_overlap or answer_overlap
            question_overlap_notes += int(question_overlap)
            answer_overlap_notes += int(answer_overlap)
            either_overlap_notes += int(either_overlap)
            no_memory_evidence_notes += int(no_memory)
            by_category[category]["question_overlap_notes"] += int(question_overlap)
            by_category[category]["answer_overlap_notes"] += int(answer_overlap)
            by_category[category]["either_overlap_notes"] += int(either_overlap)
            by_category[category]["no_memory_evidence_notes"] += int(no_memory)
            per_question_answer_overlap.append(answer_overlap)
            per_question_no_memory.append(no_memory)
        if per_question_answer_overlap and all(per_question_answer_overlap):
            all_evidence_answer_overlap_questions += 1
        if any(per_question_answer_overlap):
            any_evidence_answer_overlap_questions += 1
        if any(per_question_no_memory):
            any_no_memory_evidence_questions += 1

    category_rows = {}
    for category, counts in sorted(by_category.items()):
        total = counts["evidence_notes"]
        category_rows[category] = {
            **dict(counts),
            "question_overlap_rate_pct": _percent(counts["question_overlap_notes"], total),
            "answer_overlap_rate_pct": _percent(counts["answer_overlap_notes"], total),
            "either_overlap_rate_pct": _percent(counts["either_overlap_notes"], total),
            "no_memory_evidence_note_rate_pct": _percent(
                counts["no_memory_evidence_notes"], total
            ),
        }

    return {
        "evidence_questions": evidence_questions,
        "evidence_notes": evidence_notes,
        "missing_evidence_notes": missing_evidence_notes,
        "question_overlap_notes": question_overlap_notes,
        "question_overlap_rate_pct": _percent(question_overlap_notes, evidence_notes),
        "answer_overlap_notes": answer_overlap_notes,
        "answer_overlap_rate_pct": _percent(answer_overlap_notes, evidence_notes),
        "either_overlap_notes": either_overlap_notes,
        "either_overlap_rate_pct": _percent(either_overlap_notes, evidence_notes),
        "no_memory_evidence_notes": no_memory_evidence_notes,
        "no_memory_evidence_note_rate_pct": _percent(
            no_memory_evidence_notes, evidence_notes
        ),
        "any_no_memory_evidence_questions": any_no_memory_evidence_questions,
        "any_no_memory_evidence_question_rate_pct": _percent(
            any_no_memory_evidence_questions, evidence_questions
        ),
        "all_evidence_answer_overlap_questions": all_evidence_answer_overlap_questions,
        "all_evidence_answer_overlap_question_rate_pct": _percent(
            all_evidence_answer_overlap_questions, evidence_questions
        ),
        "any_evidence_answer_overlap_questions": any_evidence_answer_overlap_questions,
        "any_evidence_answer_overlap_question_rate_pct": _percent(
            any_evidence_answer_overlap_questions, evidence_questions
        ),
        "by_category": category_rows,
    }


def analyze_locomo_ingestion(
    *,
    dataset_path: Path,
    data_root: Path,
    models: Sequence[str] = DEFAULT_MODELS,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    adapter = LocomoAdapter()
    renderer = LocomoInteractionRenderer(mode="speaker_caption")
    cases = tuple(adapter.load_cases(dataset_path))
    queries = tuple(adapter.load_queries(dataset_path))
    participant_tokens_by_case = {
        case.case_id: frozenset(
            token
            for interaction in case.interactions
            for token in query_tokens(str(interaction.metadata.get("speaker", "")))
        )
        for case in cases
    }
    model_summaries: dict[str, Any] = {}
    turn_rows: list[dict[str, Any]] = []
    notes_by_model: dict[str, dict[str, dict[str, ParsedNoteRecord]]] = {}

    for model in models:
        model_root = data_root / model
        per_case_integrity = {}
        extraction_items = []
        notes_by_case: dict[str, dict[str, ParsedNoteRecord]] = {}
        tag_frequency: Counter[str] = Counter()
        category_frequency: Counter[str] = Counter()
        category_note_frequency: Counter[str] = Counter()
        depth_frequency: Counter[str] = Counter()
        total_tags = 0
        no_memory_notes = 0
        manifests = []

        for case in cases:
            case_dir = model_root / adapter.output_case_name(case)
            notes, integrity = _load_case_notes(case, case_dir, renderer=renderer)
            notes_by_case[case.case_id] = notes
            per_case_integrity[case.case_id] = integrity
            sources_by_hash = _source_texts_by_hash(case, renderer)
            extraction_items.append(
                _analyze_extraction_caches(
                    case_dir,
                    sources_by_hash=sources_by_hash,
                )
            )

            manifest_path = case_dir / "ingestion_manifest.json"
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                manifests.append(manifest)
            except Exception as error:
                manifests.append({"error": f"{type(error).__name__}: {error}"})

            for source_id, note in notes.items():
                tags = note.semantic_tags
                no_memory = "system/no_memory_worthy_content" in tags
                no_memory_notes += int(no_memory)
                total_tags += len(tags)
                if not no_memory:
                    category_note_frequency.update({category for category, _tag in note.tags})
                for category, tag in note.tags:
                    tag_frequency[tag] += 1
                    category_frequency[category] += 1
                    depth_frequency[str(len(tag.split("/")))] += 1
                turn_rows.append(
                    {
                        "model": model,
                        "case_id": case.case_id,
                        "source_id": source_id,
                        "filename": note.filename,
                        "tag_count": len(tags),
                        "no_memory_worthy_content": no_memory,
                        "tags": "|".join(tags),
                    }
                )

        notes_by_model[model] = notes_by_case
        expected_notes = sum(item["expected_notes"] for item in per_case_integrity.values())
        resolved_notes = sum(item["resolved_notes"] for item in per_case_integrity.values())
        body_mismatches = sum(len(item["body_mismatches"]) for item in per_case_integrity.values())
        parse_errors = sum(len(item["parse_errors"]) for item in per_case_integrity.values())
        invalid_tags = sum(len(item["invalid_tags"]) for item in per_case_integrity.values())
        orphan_tag_uses = sum(
            sum(item["orphan_tags"].values())
            for item in per_case_integrity.values()
        )
        unique_tags = len(tag_frequency)
        singleton_tags = sum(1 for count in tag_frequency.values() if count == 1)

        manifest_fields = (
            "benchmark",
            "ingestion_mode",
            "rendering_mode",
            "input_modality",
            "pipeline_version",
            "provider",
            "model",
            "note_identity_version",
        )
        manifest_values = {
            field: sorted({str(manifest.get(field)) for manifest in manifests})
            for field in manifest_fields
        }

        model_summaries[model] = {
            "integrity": {
                "expected_notes": expected_notes,
                "resolved_notes": resolved_notes,
                "coverage_rate_pct": _percent(resolved_notes, expected_notes),
                "body_mismatches": body_mismatches,
                "source_fidelity_rate_pct": _percent(
                    resolved_notes - body_mismatches,
                    resolved_notes,
                ),
                "parse_errors": parse_errors,
                "invalid_tags": invalid_tags,
                "duplicate_tags": sum(
                    item["duplicate_tags"] for item in per_case_integrity.values()
                ),
                "cross_category_tag_uses": sum(
                    item["cross_category_tag_uses"]
                    for item in per_case_integrity.values()
                ),
                "orphan_tag_uses": orphan_tag_uses,
                "ontology_errors": sum(
                    len(item["ontology_errors"])
                    for item in per_case_integrity.values()
                ),
                "manifest_values": manifest_values,
                "by_case": per_case_integrity,
            },
            "extraction": _merge_extraction_summaries(extraction_items),
            "tags": {
                "total_tag_assignments": total_tags,
                "mean_tags_per_note": total_tags / resolved_notes if resolved_notes else 0.0,
                "unique_tags": unique_tags,
                "singleton_tags": singleton_tags,
                "singleton_tag_rate_pct": _percent(singleton_tags, unique_tags),
                "reuse_assignments_per_unique_tag": (
                    total_tags / unique_tags if unique_tags else 0.0
                ),
                "no_memory_notes": no_memory_notes,
                "no_memory_note_rate_pct": _percent(no_memory_notes, resolved_notes),
                "category_assignments": dict(sorted(category_frequency.items())),
                "non_empty_notes_with_category": dict(
                    sorted(category_note_frequency.items())
                ),
                "non_empty_note_category_coverage_pct": {
                    category: _percent(
                        category_note_frequency[category],
                        resolved_notes - no_memory_notes,
                    )
                    for category in ("who", "what", "when", "where", "why")
                },
                "depth_assignments": dict(sorted(depth_frequency.items())),
                "most_frequent": tag_frequency.most_common(25),
            },
            "qa_tag_signal": _qa_tag_signal(
                queries=queries,
                notes_by_case=notes_by_case,
                participant_tokens_by_case=participant_tokens_by_case,
            ),
        }

    pairwise = {}
    for index, left in enumerate(models):
        for right in models[index + 1 :]:
            similarities = []
            exact_matches = 0
            compared = 0
            for case in cases:
                left_notes = notes_by_model[left].get(case.case_id, {})
                right_notes = notes_by_model[right].get(case.case_id, {})
                for source_id in set(left_notes) & set(right_notes):
                    left_tags = set(left_notes[source_id].semantic_tags)
                    right_tags = set(right_notes[source_id].semantic_tags)
                    union = left_tags | right_tags
                    similarity = 1.0 if not union else len(left_tags & right_tags) / len(union)
                    similarities.append(similarity)
                    exact_matches += int(left_tags == right_tags)
                    compared += 1
            pairwise[f"{left}__{right}"] = {
                "compared_notes": compared,
                "mean_exact_tag_jaccard": mean(similarities) if similarities else 0.0,
                "exact_tag_set_matches": exact_matches,
                "exact_tag_set_match_rate_pct": _percent(exact_matches, compared),
            }

    from src.evaluations.ingestion_canonical_reuse_quality import (
        _analyze_canonical_reuse_quality_from_filesystem_scoped,
    )
    case_filters = tuple({adapter.output_case_name(c) for c in cases} | {c.case_id for c in cases})
    canonical_reuse_summary = _analyze_canonical_reuse_quality_from_filesystem_scoped(
        data_root,
        models=tuple(models),
        case_ids=case_filters,
        strict=True,
    )

    summary = {
        "dataset": str(dataset_path),
        "data_root": str(data_root),
        "models": model_summaries,
        "pairwise": pairwise,
    }
    if canonical_reuse_summary is not None:
        summary["canonical_reuse"] = canonical_reuse_summary
    return summary, turn_rows


def write_turn_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    fields = (
        "model",
        "case_id",
        "source_id",
        "filename",
        "tag_count",
        "no_memory_worthy_content",
        "tags",
    )
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze completed LoCoMo ingestion outputs without modifying them."
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-turns-csv", type=Path)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    summary, rows = analyze_locomo_ingestion(
        dataset_path=args.dataset,
        data_root=args.data_root,
        models=tuple(args.models),
    )
    _write_json(args.output_json, summary)
    if args.output_turns_csv is not None:
        write_turn_rows(args.output_turns_csv, rows)
    print(f"Wrote ingestion quality summary to {args.output_json}")
    if args.output_turns_csv is not None:
        print(f"Wrote {len(rows)} turn rows to {args.output_turns_csv}")


if __name__ == "__main__":
    main()
