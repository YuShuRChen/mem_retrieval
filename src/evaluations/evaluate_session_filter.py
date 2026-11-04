"""Evaluate LongMemEval v6 session filtering without ranking or answer calls.

Usage: python -m src.evaluations.evaluate_session_filter --help
"""

import argparse
import csv
import hashlib
import json
import math
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from typing import Any

from src.evaluations.tag_graph.retrieval.filtering.longmemeval_v6 import (
    HISTORICAL_LONGMEMEVAL_NOTE_IDENTITY,
    cases_with_skipped_user_messages,
    load_longmemeval_session_features,
    validate_evaluation_manifest,
)
from src.methods.tag_graph.retrieval.filtering import SessionFilter, TokenNormalization


V6_CAVEAT = (
    "Some LongMemEval session fragments are assistant-first or otherwise "
    "non-alternating. The v6 normalization assumed user-first alternating "
    "turns, so role attribution and note coverage for those fragments are "
    "imperfect. We report the frozen v6 result as preliminary and will "
    "provide a role-aware rerun."
)


def _corpus_caveat(identity: dict[str, str] | None) -> str | None:
    if (
        identity is not None
        and identity.get("note_identity_version")
        == HISTORICAL_LONGMEMEVAL_NOTE_IDENTITY
    ):
        return V6_CAVEAT
    return None


def _git_head(directory: Path) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(directory), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _split(case_id: str, *, seed: str, test_fraction: float) -> str:
    digest = hashlib.sha256(f"{seed}:{case_id}".encode()).digest()
    value = int.from_bytes(digest[:8], "big") / 2**64
    return "test" if value < test_fraction else "development"


def _percentile(values: list[int], fraction: float) -> int:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = [row["candidate_count"] for row in rows]
    return {
        "queries": len(rows),
        "all_gold_retention": sum(row["all_gold_kept"] for row in rows) / len(rows),
        "any_gold_retention": sum(row["any_gold_kept"] for row in rows) / len(rows),
        "mean_candidates": mean(counts),
        "median_candidates": median(counts),
        "p95_candidates": _percentile(counts, 0.95),
        "mean_corpus_reduction": mean(
            1 - row["candidate_count"] / row["total_sessions"] for row in rows
        ),
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _configurations(max_overlap: int) -> tuple[tuple[str, int], ...]:
    return (("all", 1),) + tuple(
        (mode, overlap)
        for mode in ("lexical", "tags", "union")
        for overlap in range(1, max_overlap + 1)
    )


def evaluate(
    *,
    records: list[dict[str, Any]],
    corpus_root: Path,
    target_recall: float,
    test_fraction: float,
    seed: str,
    max_overlap: int,
    normalization: TokenNormalization = "morphological",
    expected_model: str | None = None,
    expected_note_identity_version: str | None = None,
) -> dict[str, Any]:
    """Run the candidate-set sweep; gold IDs are used only after filtering."""
    legacy_exclusions = set(cases_with_skipped_user_messages(records))
    excluded: set[str] = set()
    corpus_identity = None
    configs = _configurations(max_overlap)
    observations: list[dict[str, Any]] = []
    source_failures: list[dict[str, Any]] = []

    for record in records:
        case_id = str(record["question_id"])
        known_note_identity = (
            corpus_identity.note_identity_version
            if corpus_identity is not None
            else expected_note_identity_version
        )
        if (
            known_note_identity == HISTORICAL_LONGMEMEVAL_NOTE_IDENTITY
            and case_id in legacy_exclusions
        ):
            excluded.add(case_id)
            continue
        case_dir = corpus_root / case_id
        if not case_dir.is_dir():
            source_failures.append({"case_id": case_id, "reason": "case directory absent"})
            continue
        manifest_path = case_dir / "ingestion_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        corpus_identity = validate_evaluation_manifest(
            manifest,
            case_id=case_id,
            expected_model=expected_model,
            expected_note_identity_version=expected_note_identity_version,
            observed_identity=corpus_identity,
        )
        if (
            corpus_identity.note_identity_version
            == HISTORICAL_LONGMEMEVAL_NOTE_IDENTITY
            and case_id in legacy_exclusions
        ):
            excluded.add(case_id)
            continue

        sessions = load_longmemeval_session_features(
            record,
            case_dir,
            note_identity_version=corpus_identity.note_identity_version,
        )
        indexed_ids = {session.session_id for session in sessions}
        gold = frozenset(str(item) for item in record.get("answer_session_ids") or [])
        missing = sorted(gold - indexed_ids)
        if not gold or missing:
            source_failures.append({
                "case_id": case_id,
                "reason": "no gold session IDs" if not gold else "gold session has no note",
                "missing_gold_session_ids": missing,
            })
            continue

        session_filter = SessionFilter(sessions, normalization=normalization)
        query = str(record["question"])
        split = _split(case_id, seed=seed, test_fraction=test_fraction)
        for mode, overlap in configs:
            candidates = session_filter.filter(query, mode=mode, min_overlap=overlap)
            observations.append({
                "case_id": case_id,
                "question_type": str(record.get("question_type") or "unknown"),
                "split": split,
                "mode": mode,
                "min_overlap": overlap,
                "total_sessions": len(sessions),
                "gold_sessions": len(gold),
                "candidate_count": len(candidates),
                "all_gold_kept": gold <= candidates,
                "any_gold_kept": bool(gold & candidates),
                "gold_session_ids": sorted(gold),
                "candidate_session_ids": sorted(candidates),
                "missing_gold_session_ids": sorted(gold - candidates),
            })

    grouped: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in observations:
        grouped[(row["mode"], row["min_overlap"], row["split"])].append(row)

    curve = []
    for (mode, overlap, split), rows in sorted(grouped.items()):
        curve.append({
            "mode": mode,
            "min_overlap": overlap,
            "split": split,
            **_summarize_rows(rows),
        })

    subgroups: dict[tuple[str, int, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in observations:
        for dimension, value in (
            ("question_type", row["question_type"]),
            ("gold_session_count", "one" if row["gold_sessions"] == 1 else "multiple"),
        ):
            subgroups[(
                row["mode"], row["min_overlap"], row["split"], dimension, value
            )].append(row)
    subgroup_curve = [
        {
            "mode": mode,
            "min_overlap": overlap,
            "split": split,
            "dimension": dimension,
            "value": value,
            **_summarize_rows(rows),
        }
        for (mode, overlap, split, dimension, value), rows in sorted(subgroups.items())
    ]

    viable = [
        row for row in curve
        if row["split"] == "development" and row["all_gold_retention"] >= target_recall
    ]
    if not viable:
        raise ValueError("No configuration meets target recall, including the all-sessions ceiling")
    chosen = min(
        viable,
        key=lambda row: (
            row["mean_candidates"], row["p95_candidates"],
            row["mode"], row["min_overlap"],
        ),
    )
    chosen_key = (chosen["mode"], chosen["min_overlap"])
    nontrivial = [
        row for row in curve if row["split"] == "development" and row["mode"] != "all"
    ]
    best_nontrivial = min(
        nontrivial,
        key=lambda row: (-row["all_gold_retention"], row["mean_candidates"]),
    )
    selected_rows = [
        row for row in observations
        if (row["mode"], row["min_overlap"]) == chosen_key
    ]
    return {
        "excluded_case_ids": sorted(excluded),
        "source_failures": source_failures,
        "curve": curve,
        "subgroup_curve": subgroup_curve,
        "selected": {"mode": chosen_key[0], "min_overlap": chosen_key[1]},
        "best_nontrivial": {
            "mode": best_nontrivial["mode"],
            "min_overlap": best_nontrivial["min_overlap"],
        },
        "selected_rows": selected_rows,
        "all_rows": observations,
        "cases_in_source": len(records),
        "normalization": normalization,
        "corpus_identity": (
            corpus_identity.as_dict() if corpus_identity is not None else None
        ),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=columns, extrasaction="ignore", lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: "|".join(value) if isinstance(value, list) else value
                for key, value in row.items()
            })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--target-recall", type=float, default=0.99)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", default="longmemeval-v6-filter-v1")
    parser.add_argument("--max-overlap", type=int, default=5)
    parser.add_argument("--model")
    parser.add_argument("--note-identity-version")
    parser.add_argument(
        "--normalization", choices=("exact", "morphological"),
        default="morphological",
    )
    args = parser.parse_args()
    if not 0 < args.target_recall <= 1:
        parser.error("--target-recall must be in (0, 1]")
    if not 0 < args.test_fraction < 1:
        parser.error("--test-fraction must be in (0, 1)")
    if args.max_overlap < 1:
        parser.error("--max-overlap must be positive")

    records = json.loads(args.dataset.read_text(encoding="utf-8"))
    result = evaluate(
        records=records,
        corpus_root=args.corpus_root,
        target_recall=args.target_recall,
        test_fraction=args.test_fraction,
        seed=args.seed,
        max_overlap=args.max_overlap,
        normalization=args.normalization,
        expected_model=args.model,
        expected_note_identity_version=args.note_identity_version,
    )
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "retention_curve.csv", result["curve"], [
        "mode", "min_overlap", "split", "queries", "all_gold_retention",
        "any_gold_retention", "mean_candidates", "median_candidates",
        "p95_candidates", "mean_corpus_reduction",
    ])
    _write_csv(output / "subgroup_curve.csv", result["subgroup_curve"], [
        "mode", "min_overlap", "split", "dimension", "value", "queries",
        "all_gold_retention", "any_gold_retention", "mean_candidates",
        "median_candidates", "p95_candidates", "mean_corpus_reduction",
    ])
    _write_csv(output / "per_query_all_configs.csv", result["all_rows"], [
        "case_id", "question_type", "split", "mode", "min_overlap",
        "total_sessions", "gold_sessions", "candidate_count",
        "all_gold_kept", "any_gold_kept", "gold_session_ids",
        "candidate_session_ids", "missing_gold_session_ids",
    ])
    _write_csv(output / "selected_candidates.csv", result["selected_rows"], [
        "case_id", "question_type", "split", "mode", "min_overlap",
        "total_sessions", "gold_sessions", "candidate_count",
        "all_gold_kept", "any_gold_kept", "gold_session_ids",
        "candidate_session_ids", "missing_gold_session_ids",
    ])
    metadata = {
        "status": "preliminary",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "caveat": _corpus_caveat(result["corpus_identity"]),
        "dataset": str(args.dataset.resolve()),
        "dataset_sha256": _sha256_file(args.dataset),
        "corpus_root": str(args.corpus_root.resolve()),
        "corpus_git_commit": _git_head(args.corpus_root),
        "code_git_commit": _git_head(Path(__file__).resolve().parent),
        "code_file_sha256": {
            name: _sha256_file(path)
            for name, path in {
                "filter": Path(__file__).resolve().parents[1]
                / "methods/tag_graph/retrieval/filtering.py",
                "token_comparison": Path(__file__).resolve().parents[1]
                / "methods/tag_graph/token_comparison.py",
                "v6_session_index": Path(__file__).resolve().parent
                / "retrieval/filtering/longmemeval_v6.py",
                "evaluation": Path(__file__).resolve(),
            }.items()
        },
        "target_recall": args.target_recall,
        "test_fraction": args.test_fraction,
        "split_seed": args.seed,
        "max_overlap": args.max_overlap,
        "normalization": args.normalization,
        "corpus_identity": result["corpus_identity"],
        "cases_in_source": result["cases_in_source"],
        "excluded_case_ids": result["excluded_case_ids"],
        "source_failures": result["source_failures"],
        "selected": result["selected"],
        "best_nontrivial": result["best_nontrivial"],
        "curve": [
            row for row in result["curve"]
            if (row["mode"], row["min_overlap"]) == (
                result["selected"]["mode"], result["selected"]["min_overlap"]
            )
        ],
        "best_nontrivial_curve": [
            row for row in result["curve"]
            if (row["mode"], row["min_overlap"]) == (
                result["best_nontrivial"]["mode"],
                result["best_nontrivial"]["min_overlap"]
            )
        ],
    }
    (output / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "selected": result["selected"],
        "excluded_cases": len(result["excluded_case_ids"]),
        "source_failures": len(result["source_failures"]),
        "selected_metrics": metadata["curve"],
        "output_dir": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
