"""Audit exact LongMemEval evidence inside token-budgeted ranked note contexts.

This audit consumes an Experiment 5 ``selected_per_query.csv`` rather than
ranking notes again. It maps message-level ``has_answer`` annotations to their
role-aware notes and measures whether the marked source text is visible after
concatenating ranked notes and truncating at an ``o200k_base`` token budget.

Run ``uv run --extra semantic-ranking python -m
src.evaluations.tag_graph.retrieval.experiments.exact_evidence_packing --help``.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from src.benchmarks.contracts import BenchmarkCase, BenchmarkInteraction
from src.benchmarks.longmemeval import LongMemEvalAdapter
from src.evaluations.evaluation.note_index import build_note_source_index
from src.evaluations.tag_graph.retrieval.experiments.query_normalization import (
    _git_head,
    _sha256,
)


ROOT = Path(__file__).resolve().parents[5]
DEFAULT_DATASET = ROOT / "benchmark/longmemeval/longmemeval_s_cleaned.json"
DEFAULT_CORPUS_ROOT = (
    ROOT
    / "data/four_pass_ingestion/longmemeval/longmemeval_s_cleaned/tag_graph/openai"
)
DEFAULT_OUTPUT_DIR = (
    ROOT / "artifacts/evaluation_results/reviewer_full/exact_evidence_packing"
)
DEFAULT_BUDGETS = (2048, 4096, 8192)
NOTE_IDENTITY_VERSION = "role_aware_messages_v2"


@dataclass(frozen=True)
class RankingInput:
    model: str
    path: Path


@dataclass(frozen=True)
class EvidenceNote:
    filename: str
    answer_texts: tuple[str, ...]


def _portable_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)


def _mean(values: Iterable[float | int | bool]) -> float:
    clean = [float(value) for value in values]
    return statistics.fmean(clean) if clean else 0.0


def _parse_ranking(value: str) -> RankingInput:
    model, separator, raw_path = value.partition("=")
    if not separator or not model.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("ranking must be MODEL=PATH")
    return RankingInput(model.strip(), Path(raw_path).expanduser())


def _answer_texts(interaction: BenchmarkInteraction) -> tuple[str, ...]:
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


def _evidence_notes(
    case: BenchmarkCase, case_dir: Path
) -> tuple[dict[str, EvidenceNote], tuple[str, ...]]:
    index = build_note_source_index(case, note_identity_version=NOTE_IDENTITY_VERSION)
    interactions = {item.interaction_id: item for item in case.interactions}
    expected = {
        item.interaction_id
        for item in case.interactions
        if item.metadata.get("has_answer") is True
    }
    found: set[str] = set()
    notes: dict[str, EvidenceNote] = {}
    for path in sorted(case_dir.glob("*.md")):
        entry = index.resolve_filename(path.name)
        if entry is None or entry.interaction_id not in expected:
            continue
        texts = _answer_texts(interactions[entry.interaction_id])
        if not texts:
            continue
        notes[path.name] = EvidenceNote(path.name, texts)
        found.add(entry.interaction_id)
    return notes, tuple(sorted(expected - found))


def _token_length(encoding: Any, text: str) -> int:
    return len(encoding.encode(text, disallowed_special=()))


def _answer_end(
    encoding: Any, note_text: str, answer_texts: Sequence[str]
) -> tuple[int | None, tuple[str, ...]]:
    ends: list[int] = []
    unmatched: list[str] = []
    for answer in answer_texts:
        position = note_text.find(answer)
        if position < 0:
            unmatched.append(answer)
            continue
        ends.append(_token_length(encoding, note_text[: position + len(answer)]))
    return (max(ends) if len(ends) == len(answer_texts) else None), tuple(unmatched)


def _audit_budget(
    ranked: Sequence[str],
    *,
    evidence: Mapping[str, EvidenceNote],
    note_texts: Mapping[str, str],
    token_counts: Mapping[str, int],
    answer_ends: Mapping[str, int | None],
    budget: int,
) -> dict[str, Any]:
    started: set[str] = set()
    complete: set[str] = set()
    answer_visible: set[str] = set()
    used = 0
    notes_started = 0
    truncated_note = ""
    for filename in ranked:
        if used >= budget:
            break
        available = budget - used
        cost = token_counts[filename]
        visible = min(cost, available)
        if visible > 0:
            started.add(filename)
            notes_started += 1
            end = answer_ends.get(filename)
            if filename in evidence and end is not None and end <= visible:
                answer_visible.add(filename)
        if cost <= available:
            complete.add(filename)
            used += cost
        else:
            truncated_note = filename
            used = budget
            break
    gold = frozenset(evidence)
    return {
        f"started_any_evidence_{budget}": bool(started & gold),
        f"started_all_evidence_{budget}": gold <= started,
        f"full_note_any_evidence_{budget}": bool(complete & gold),
        f"full_note_all_evidence_{budget}": gold <= complete,
        f"answer_span_any_evidence_{budget}": bool(answer_visible & gold),
        f"answer_span_all_evidence_{budget}": gold <= answer_visible,
        f"answer_span_recall_{budget}": len(answer_visible & gold) / len(gold),
        f"tokens_used_{budget}": used,
        f"notes_started_{budget}": notes_started,
        f"truncated_note_{budget}": truncated_note,
        f"ranking_exhausted_{budget}": used < budget,
    }


def audit_ranking(
    ranking: RankingInput,
    *,
    dataset: Path,
    corpus_root: Path,
    budgets: Sequence[int],
    encoding_name: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import tiktoken

    adapter = LongMemEvalAdapter()
    cases = {case.case_id: case for case in adapter.load_cases(dataset)}
    encoding = tiktoken.get_encoding(encoding_name)
    with ranking.path.open(encoding="utf-8", newline="") as handle:
        source_rows = [
            row
            for row in csv.DictReader(handle)
            if row.get("benchmark") == "longmemeval_s_cleaned"
        ]
    ranking_column = (
        "ranked_note_ids"
        if source_rows and "ranked_note_ids" in source_rows[0]
        else "top_20_note_ids"
    )
    output: list[dict[str, Any]] = []
    status_counts: Counter[str] = Counter()
    unmatched_texts = 0
    corpus_model_root = corpus_root / ranking.model
    ranked_case_ids = {row["case_id"] for row in source_rows}
    for source in source_rows:
        case_id = source["case_id"]
        case = cases.get(case_id)
        case_dir = corpus_model_root / case_id
        if case is None:
            status_counts["case_not_in_dataset"] += 1
            continue
        if not case_dir.is_dir():
            status_counts["case_not_ingested"] += 1
            continue
        evidence, missing = _evidence_notes(case, case_dir)
        if missing:
            status = "gold_note_not_indexed"
        elif not evidence:
            status = "abstention"
        else:
            status = "evaluable"
        status_counts[status] += 1
        ranked_field = source.get(ranking_column, "")
        ranked = tuple(filter(None, ranked_field.split("|")))
        missing_ranked = tuple(name for name in ranked if not (case_dir / name).is_file())
        if missing_ranked:
            raise FileNotFoundError(
                f"{ranking.model}:{case_id} ranked notes are missing: {missing_ranked}"
            )
        needed_names = frozenset(ranked) | frozenset(evidence)
        note_texts = {
            name: (case_dir / name).read_text(encoding="utf-8") for name in needed_names
        }
        token_counts = {
            name: _token_length(encoding, text) for name, text in note_texts.items()
        }
        answer_ends: dict[str, int | None] = {}
        unmatched_names: list[str] = []
        for name, item in evidence.items():
            text = note_texts.get(name)
            if text is None:
                continue
            answer_ends[name], unmatched = _answer_end(
                encoding, text, item.answer_texts
            )
            if unmatched:
                unmatched_names.append(name)
                unmatched_texts += len(unmatched)
        row: dict[str, Any] = {
            "model": ranking.model,
            "case_id": case_id,
            "query_id": source.get("query_id", case_id),
            "question_type": source.get("question_type", ""),
            "status": status,
            "evidence_notes": len(evidence),
            "missing_evidence_interactions": "|".join(missing),
            "unmatched_evidence_notes": "|".join(sorted(unmatched_names)),
            "ranked_notes_available": len(ranked),
        }
        if status == "evaluable":
            gold = frozenset(evidence)
            top20 = ranked[:20]
            ranked_gold = tuple(name for name in top20 if name in gold)
            candidate_gold = tuple(name for name in ranked if name in gold)
            row.update({
                "top20_any_evidence": bool(ranked_gold),
                "top20_all_evidence": gold <= set(top20),
                "top20_evidence_recall": len(ranked_gold) / len(gold),
                "candidate_any_evidence": bool(candidate_gold),
                "candidate_all_evidence": gold <= set(ranked),
                "candidate_evidence_recall": len(candidate_gold) / len(gold),
                "first_evidence_rank": (
                    next(index for index, name in enumerate(ranked, 1) if name in gold)
                    if candidate_gold else None
                ),
            })
            for budget in budgets:
                row.update(_audit_budget(
                    ranked,
                    evidence=evidence,
                    note_texts=note_texts,
                    token_counts=token_counts,
                    answer_ends=answer_ends,
                    budget=budget,
                ))
        output.append(row)
    summary: dict[str, Any] = {
        "model": ranking.model,
        "ranking_path": _portable_path(ranking.path),
        "ranking_sha256": _sha256(ranking.path),
        "dataset_cases": len(cases),
        "rows": len(source_rows),
        "cases_without_ranking": len(set(cases) - ranked_case_ids),
        "case_ids_without_ranking": sorted(set(cases) - ranked_case_ids),
        "status_counts": dict(sorted(status_counts.items())),
        "unmatched_answer_texts": unmatched_texts,
        "ranking_scope": (
            "all_filtered_candidates"
            if ranking_column == "ranked_note_ids" else "top_20_only"
        ),
        "budgets": {},
    }
    evaluable = [row for row in output if row["status"] == "evaluable"]
    summary["top20"] = {
        "any_evidence": _mean(row["top20_any_evidence"] for row in evaluable),
        "all_evidence": _mean(row["top20_all_evidence"] for row in evaluable),
        "evidence_recall": _mean(row["top20_evidence_recall"] for row in evaluable),
    }
    summary["candidate_ceiling"] = {
        "any_evidence": _mean(row["candidate_any_evidence"] for row in evaluable),
        "all_evidence": _mean(row["candidate_all_evidence"] for row in evaluable),
        "evidence_recall": _mean(
            row["candidate_evidence_recall"] for row in evaluable
        ),
    }
    for budget in budgets:
        summary["budgets"][str(budget)] = {
            "evaluable_queries": len(evaluable),
            "answer_span_any_evidence": _mean(
                row[f"answer_span_any_evidence_{budget}"] for row in evaluable
            ),
            "answer_span_all_evidence": _mean(
                row[f"answer_span_all_evidence_{budget}"] for row in evaluable
            ),
            "answer_span_recall": _mean(
                row[f"answer_span_recall_{budget}"] for row in evaluable
            ),
            "full_note_any_evidence": _mean(
                row[f"full_note_any_evidence_{budget}"] for row in evaluable
            ),
            "full_note_all_evidence": _mean(
                row[f"full_note_all_evidence_{budget}"] for row in evaluable
            ),
            "started_any_evidence": _mean(
                row[f"started_any_evidence_{budget}"] for row in evaluable
            ),
            "started_all_evidence": _mean(
                row[f"started_all_evidence_{budget}"] for row in evaluable
            ),
            "mean_notes_started": _mean(
                row[f"notes_started_{budget}"] for row in evaluable
            ),
            "ranking_exhausted_queries": sum(
                bool(row[f"ranking_exhausted_{budget}"]) for row in evaluable
            ),
        }
    return output, summary


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(path: Path, summaries: Sequence[Mapping[str, Any]]) -> None:
    lines = [
        "# Exact evidence packing audit",
        "",
        "This audit maps LongMemEval message-level `has_answer` labels to the",
        "role-aware ingested notes. It concatenates ranked note text in order,",
        "truncates the final note at the token boundary, and checks whether the",
        "complete marked source span is visible. Abstention and incomplete cases",
        "are reported separately and excluded from the percentages.",
        "",
        "| Model | Complete cases | Budget | Any evidence span | All evidence spans | Evidence recall | Full-note any | Ranked-list exhausted |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for summary in summaries:
        complete = summary["status_counts"].get("evaluable", 0)
        for budget, metrics in summary["budgets"].items():
            lines.append(
                f"| {summary['model']} | {complete} | {budget} | "
                f"{metrics['answer_span_any_evidence']:.2%} | "
                f"{metrics['answer_span_all_evidence']:.2%} | "
                f"{metrics['answer_span_recall']:.2%} | "
                f"{metrics['full_note_any_evidence']:.2%} | "
                f"{metrics['ranking_exhausted_queries']} |"
            )
    lines.extend([
        "",
        "| Model | Scope | Any evidence | All evidence | Evidence recall |",
        "| --- | --- | ---: | ---: | ---: |",
    ])
    for summary in summaries:
        for label, key in (
            ("Fixed top 20", "top20"),
            ("Full filtered candidate list", "candidate_ceiling"),
        ):
            metrics = summary[key]
            lines.append(
                f"| {summary['model']} | {label} | "
                f"{metrics['any_evidence']:.2%} | "
                f"{metrics['all_evidence']:.2%} | "
                f"{metrics['evidence_recall']:.2%} |"
            )
    lines.extend([
        "",
        "`Ranked-list exhausted` means the saved ordering ended before the budget",
        "was filled. For a `top_20_only` input, that budget is a lower bound. For",
        "an `all_filtered_candidates` input, it means filtering produced no more",
        "notes and the result is exact for that pipeline.",
        "",
        "Ranking scope by input: " + ", ".join(
            f"`{summary['model']}` = `{summary['ranking_scope']}`"
            for summary in summaries
        ) + ".",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranking", action="append", type=_parse_ranking, required=True)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--corpus-root", type=Path, default=DEFAULT_CORPUS_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--token-budget", action="append", type=int)
    parser.add_argument("--encoding", default="o200k_base")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    budgets = tuple(sorted(set(args.token_budget or DEFAULT_BUDGETS)))
    if any(value < 1 for value in budgets):
        raise SystemExit("token budgets must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for ranking in args.ranking:
        rows, summary = audit_ranking(
            ranking,
            dataset=args.dataset,
            corpus_root=args.corpus_root,
            budgets=budgets,
            encoding_name=args.encoding,
        )
        all_rows.extend(rows)
        summaries.append(summary)
    _write_csv(args.output_dir / "per_query.csv", all_rows)
    (args.output_dir / "summary.json").write_text(
        json.dumps({
            "experiment": "exact_evidence_packing",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "git_head": _git_head(),
            "dataset": _portable_path(args.dataset),
            "dataset_sha256": _sha256(args.dataset),
            "corpus_root": _portable_path(args.corpus_root),
            "encoding": args.encoding,
            "budgets": budgets,
            "models": summaries,
        }, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown(args.output_dir / "summary.md", summaries)
    print(f"wrote {args.output_dir}")


if __name__ == "__main__":
    main()
