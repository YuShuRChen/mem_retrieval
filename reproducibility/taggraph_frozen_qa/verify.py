"""Verify frozen code and saved native QA references without model/API execution."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROFILE = Path(__file__).with_name("profile.json")


class VerificationError(Exception):
    pass


def require(condition, message):
    if not condition:
        raise VerificationError(message)


def sha256(path):
    require(path.is_file(), f"Missing required file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_files(root, expected):
    for relative, expected_hash in expected.items():
        actual = sha256(root / relative)
        require(actual == expected_hash, f"SHA-256 mismatch: {root / relative}")
    return len(expected)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def ids(value):
    return [item for item in value.split("|") if item]


def candidate_pools(path, candidate_format):
    """Independently cross-check saved exports; never generate new candidates."""
    rows = [r for r in read_csv(path) if r["benchmark"] == "longmemeval_s_cleaned"]
    if candidate_format == "standard":
        return {
            r["query_id"]: set(ids(r["candidate_unit_ids"]))
            for r in rows if r["policy"] == "standard"
        }
    require(candidate_format == "tags_gated_facet", "Unknown candidate export format")
    channels = {}
    for row in rows:
        channel = row["channel"]
        if channel == "body":
            channel = f"body_{row['min_overlap']}"
        channels.setdefault(row["query_id"], {}).setdefault(channel, set()).update(
            ids(row["candidate_unit_ids"])
        )
    pools = {}
    for query_id, by_channel in channels.items():
        lexical = by_channel.get("lexical_tags", set())
        body = by_channel.get("body_1", set())
        pool = lexical | by_channel.get("dense_tags", set())
        if not lexical and not body:
            pool |= by_channel.get("facet", set())
        pools[query_id] = pool
    return pools


def check_model(reference_root, model, spec, profile):
    count = check_files(reference_root, spec["artifacts_sha256"])
    qa_dir = reference_root / spec["qa_directory"]
    summary = json.loads((qa_dir / "summary.json").read_text())
    qa = read_csv(qa_dir / "per_query.csv")
    actual_population = [
        {key: row[key] for key in ("case_id", "query_id", "question_type")}
        for row in qa
    ]
    require(actual_population == spec["population"], f"{model}: population/order changed")
    require(len({r['query_id'] for r in qa}) == spec["questions"], f"{model}: duplicate/missing IDs")
    correct = sum(row["official_correct"].lower() == "true" for row in qa)
    require(correct == spec["correct"], f"{model}: saved answer count changed")
    for key in ("reader_model", "judge_model", "temperature", "max_notes"):
        require(summary[key] == profile["qa"][key], f"{model}: QA setting differs: {key}")
    require(summary["token_budget"] == profile["qa"]["body_token_ceiling"], f"{model}: QA budget differs")
    require(summary["ranking"] == spec["ranking_path"], f"{model}: ranking input differs")
    require(summary["ranking_sha256"] == sha256(reference_root / spec["ranking_path"]), f"{model}: ranking linkage differs")
    require(summary["dataset_sha256"] == profile["benchmark"]["sha256"], f"{model}: dataset linkage differs")
    ranking_rows = [
        r for r in read_csv(reference_root / spec["ranking_path"])
        if r["benchmark"] == "longmemeval_s_cleaned" and r["evaluation_split"] == "evaluation"
    ]
    require(len({r['query_id'] for r in ranking_rows}) == len(ranking_rows), f"{model}: duplicate rank rows")
    rankings = {r["query_id"]: r for r in ranking_rows}
    pools = candidate_pools(reference_root / spec["candidate_path"], spec["candidate_format"])
    every12 = 0
    for question in qa:
        query_id = question["query_id"]
        require(query_id in rankings and query_id in pools, f"{model}: missing query {query_id}")
        row = rankings[query_id]
        require(row["case_id"] == question["case_id"] and row["question"] == question["question"], f"{model}: query identity differs: {query_id}")
        for key in ("condition", "representation", "strategy", "session_mode", "deterministic_profile"):
            require(row[key] == profile["ranker"][key], f"{model}: ranker setting differs: {key}")
        for key in ("neural_weight", "session_prior_weight", "answer_weight", "temporal_weight", "duplicate_penalty", "aspect_coverage_bonus", "session_repeat_penalty"):
            require(float(row[key]) == profile["ranker"][key], f"{model}: ranker weight differs: {key}")
        order = ids(row["ranked_note_ids"])
        require(len(order) == len(set(order)), f"{model}: repeated note ID")
        require(set(order) == pools[query_id], f"{model}: saved candidate membership differs: {query_id}")
        require(len(order) == int(row["candidate_notes"]), f"{model}: candidate count differs")
        context = ids(question["context_note_ids"])
        require(context == order[:12] and len(context) == int(question["context_notes"]) == 12, f"{model}: QA context differs: {query_id}")
        require(0 < int(question["context_tokens"]) <= profile["qa"]["body_token_ceiling"], f"{model}: context token bound differs")
        gold = set(ids(row["gold_note_ids"]))
        every12 += bool(gold) and gold <= set(order[:12])
    require(every12 == spec["expected_every_at_12"], f"{model}: retrieval success count differs")
    return {
        "artifact_files_verified": count,
        "questions_verified": len(qa),
        "correct": correct,
        "accuracy": correct / len(qa),
        "complete_evidence_at_12": every12,
        "candidate_memberships_verified": len(qa),
        "saved_qa_context_ids_verified": len(qa),
        "mean_body_tokens": sum(int(r["context_tokens"]) for r in qa) / len(qa),
    }


def git(repo, *args):
    result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True)
    require(result.returncode == 0, f"Cannot read required Git object in {repo}: {' '.join(args)}")
    return result.stdout


def check_corpus(repo, profile):
    commit = profile["corpus"]["commit"]
    git(repo, "cat-file", "-e", f"{commit}^{{commit}}")
    count = 0
    for model, spec in profile["models"].items():
        entries = git(repo, "ls-tree", "-z", f"{commit}:{spec['corpus_case_prefix']}")
        trees = {}
        for entry in entries.split(b"\0"):
            if not entry:
                continue
            info, name = entry.split(b"\t", 1)
            _, kind, oid = info.decode().split()
            if kind == "tree":
                trees[name.decode()] = oid
        for case_id, oid in spec["corpus_case_trees"].items():
            require(trees.get(case_id) == oid, f"{model}: frozen corpus tree differs: {case_id}")
            git(repo, "cat-file", "-e", f"{oid}^{{tree}}")
            count += 1
    return {"status": "passed", "case_trees_verified": count, "basis": "immutable Git objects; not the mutable corpus working directory"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--source-only", action="store_true", help="Check only the frozen source; explicitly skips external references")
    parser.add_argument("--reference-root", type=Path, help="Checkout/archive root containing benchmark/ and saved artifacts/")
    parser.add_argument("--corpus-repo", type=Path, help="Optional separate ingestion Git repository with the pinned corpus objects")
    parser.add_argument("--model-cache", type=Path, help="Optional Hugging Face cache root with the pinned MiniLM snapshot")
    parser.add_argument("--output", type=Path, help="Write a verification result; stdout is used otherwise")
    args = parser.parse_args(argv)
    try:
        profile = json.loads(args.profile.read_text())
        require(profile["schema_version"] == 1, "Unsupported frozen profile schema")
        report = {
            "status": "passed",
            "scope": "source-only" if args.source_only else "saved-reference audit",
            "profile_sha256": sha256(args.profile),
            "source_base_commit": profile["source_base_commit"],
            "source_files_verified": check_files(ROOT, profile["source_sha256"]),
            "new_inference_calls": 0,
            "new_api_calls": 0,
            "models": {},
        }
        if not args.source_only:
            reference_root = (args.reference_root or ROOT).resolve()
            check_files(reference_root, {profile["benchmark"]["path"]: profile["benchmark"]["sha256"]})
            for model, spec in profile["models"].items():
                report["models"][model] = check_model(reference_root, model, spec, profile)
        if args.corpus_repo:
            report["corpus"] = check_corpus(args.corpus_repo.resolve(), profile)
        else:
            report["corpus"] = {"status": "not checked; pass --corpus-repo"}
        if args.model_cache:
            model_dir = args.model_cache / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots" / profile["encoder"]["revision"]
            report["encoder_files_verified"] = check_files(model_dir, profile["encoder_files_sha256"])
        else:
            report["encoder_files_verified"] = "not checked; pass --model-cache"
    except (VerificationError, OSError, ValueError, KeyError, TypeError) as error:
        print(f"Frozen verification FAILED: {error}", file=sys.stderr)
        return 1
    serialized = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized)
    print(serialized, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
