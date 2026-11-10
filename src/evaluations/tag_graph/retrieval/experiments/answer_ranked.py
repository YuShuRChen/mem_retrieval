"""Answer LongMemEval questions from a frozen Experiment 5 ranking.

The runner preserves every reader and judge response in an append-only cache,
so interrupted pilots resume without paying for completed API calls again.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import uuid
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.benchmarks.longmemeval import LongMemEvalAdapter
from src.evaluations.evaluate_benchmark import resolve_evaluation_api_key
from src.evaluations.evaluation.answer_generation import (
    build_longmemeval_prompt,
    render_note_body,
)
from src.evaluations.evaluation.answer_metrics import (
    build_longmemeval_judge_prompt,
    exact_match,
    token_f1,
)
from src.evaluations.evaluation.daily_token_budget import (
    DEFAULT_DAILY_LIMITS,
    DailyTokenLedger,
    complimentary_pool,
)
from src.evaluations.evaluation.note_index import build_note_source_index
from src.evaluations.evaluation.protocols import RawRetrievedItem
from src.evaluations.evaluation.runner import materialize_retrieved_note
from src.evaluations.tag_graph.retrieval.experiments.query_normalization import (
    _git_head,
    _sha256,
)
from src.llm.factory import get_llm


ROOT = Path(__file__).resolve().parents[5]
DEFAULT_DATASET = ROOT / "benchmark/longmemeval/longmemeval_s_cleaned.json"
DEFAULT_CORPUS_ROOT = (
    ROOT
    / "data/four_pass_ingestion/relation_hierarchy_v1/longmemeval/"
    "longmemeval_s_cleaned/tag_graph/openai/qwen3-small"
)
DEFAULT_USAGE_LEDGER = (
    ROOT / "artifacts/evaluation_results/api_usage/openai_daily_tokens.json"
)
READER_MAX_TOKENS = 800
JUDGE_MAX_TOKENS = 10
# Covers chat-message framing and tokenizer/accounting differences. Prompt
# tokens and the full configured output allowance are estimated separately.
REQUEST_TOKEN_OVERHEAD = 64


def _portable(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path.resolve())


def _cache_key(
    *, namespace: str, model: str, prompt: str, max_tokens: int, temperature: float
) -> str:
    payload = json.dumps(
        {
            "namespace": namespace,
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _load_cache(path: Path) -> dict[str, Mapping[str, Any]]:
    if not path.is_file():
        return {}
    output = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            output[str(record["key"])] = record
    return output


def _usage_record_id(record: Mapping[str, Any]) -> str:
    """Identify one actual API response while preserving cache-copy deduplication."""

    explicit = record.get("usage_record_id")
    if explicit:
        return str(explicit)
    # Historical caches predate usage_record_id. A copied/seeded response keeps
    # the same key and response timestamp, while a separately billed call has a
    # different response timestamp even when its prompt cache key is identical.
    payload = json.dumps(
        {
            "key": record.get("key"),
            "response_date": record.get("response_date"),
            "prompt_tokens": record.get("prompt_tokens"),
            "completion_tokens": record.get("completion_tokens"),
            "response": record.get("response"),
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _merge_seed_caches(
    *, cache_path: Path, cache: dict[str, Mapping[str, Any]], seed_paths: Sequence[Path]
) -> int:
    """Copy unique cached responses into a self-contained run cache."""

    added = []
    for seed_path in seed_paths:
        for key, record in _load_cache(seed_path).items():
            if key not in cache:
                cache[key] = record
                added.append(record)
    if added:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("a", encoding="utf-8") as handle:
            for record in added:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return len(added)


def _cached_generate(
    llm: Any,
    *,
    cache_path: Path,
    cache: dict[str, Mapping[str, Any]],
    namespace: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float = 0.0,
) -> Mapping[str, Any]:
    key = _cache_key(
        namespace=namespace,
        model=model,
        prompt=prompt,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    if key in cache:
        return cache[key]
    response = llm.generate(
        prompt, max_tokens=max_tokens, temperature=temperature
    )
    record = {
        "key": key,
        "usage_record_id": str(uuid.uuid4()),
        "namespace": namespace,
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "response": response.text.strip(),
        "response_date": response.date,
        "prompt_tokens": response.prompt_tokens,
        "completion_tokens": response.completion_tokens,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    cache[key] = record
    return record


def _pack_notes(
    ranked: Sequence[Any],
    *,
    encoding: Any,
    token_budget: int,
    max_notes: int | None = None,
) -> tuple[tuple[Any, ...], int]:
    """Pack complete reader-visible note bodies under a hard token cap.

    Generated TagGraph heading tags are retrieval metadata and are removed by
    the reader prompt.  Budgeting them here would underfill the actual model
    context.  Notes that do not fit are skipped rather than cut mid-sentence;
    later shorter notes may still be admitted.  ``max_notes`` supports the
    fixed top-k view while the token cap keeps API cost bounded.
    """

    packed = []
    used = 0
    for note in ranked:
        if used >= token_budget or (
            max_notes is not None and len(packed) >= max_notes
        ):
            break
        body = render_note_body(note)
        tokens = encoding.encode(body, disallowed_special=())
        available = token_budget - used
        if not tokens or len(tokens) > available:
            continue
        packed.append(replace(note, text=body))
        used += len(tokens)
    return tuple(packed), used


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _stable_sample_order(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Return a reproducible benchmark-wide order for progressive pilots."""

    return sorted(
        rows,
        key=lambda row: hashlib.sha256(
            f"{row.get('benchmark', '')}:{row.get('query_id', '')}".encode("utf-8")
        ).hexdigest(),
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranking", type=Path, required=True)
    parser.add_argument(
        "--ranking-benchmark",
        help="select one benchmark from a multi-benchmark ranking CSV",
    )
    parser.add_argument(
        "--evaluation-split",
        choices=("development", "evaluation", "all"),
        default="all",
        help="select ranking rows from one frozen development/evaluation split",
    )
    parser.add_argument(
        "--evaluable-only",
        action="store_true",
        help="exclude rows without exact gold-note annotations",
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--corpus-root", type=Path, default=DEFAULT_CORPUS_ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--token-budget", type=int, default=2048)
    parser.add_argument(
        "--max-notes",
        type=int,
        help="optional top-k ceiling applied in addition to the token budget",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--sample-order",
        choices=("stable-hash", "source"),
        default="stable-hash",
        help="ordering used before --limit; stable-hash avoids source-order bias",
    )
    parser.add_argument(
        "--case-id-file",
        type=Path,
        help="optional ordered case/query ID manifest; overrides sample ordering",
    )
    parser.add_argument(
        "--budget-check-only",
        action="store_true",
        help="write the daily token preflight without making API requests",
    )
    parser.add_argument("--reader-model", default="gpt-4.1-mini")
    parser.add_argument("--judge-model", default="gpt-4o-2024-08-06")
    parser.add_argument("--api-url", default="https://api.openai.com/v1")
    parser.add_argument("--usage-ledger", type=Path, default=DEFAULT_USAGE_LEDGER)
    parser.add_argument(
        "--seed-response-cache",
        type=Path,
        action="append",
        default=[],
        help=(
            "copy reusable reader/judge responses from another responses.jsonl; "
            "may be repeated, and never overwrites responses already in this run"
        ),
    )
    parser.add_argument(
        "--small-model-daily-limit",
        type=int,
        default=DEFAULT_DAILY_LIMITS["small"],
    )
    parser.add_argument(
        "--large-model-daily-limit",
        type=int,
        default=DEFAULT_DAILY_LIMITS["large"],
    )
    return parser.parse_args(argv)


def _cached_response_utc_day(record: Mapping[str, Any]) -> str | None:
    value = record.get("response_date")
    if not value:
        return None
    timestamp = datetime.fromisoformat(str(value))
    if timestamp.tzinfo is None:
        timestamp = timestamp.astimezone()
    return timestamp.astimezone(timezone.utc).date().isoformat()


def main(argv: list[str] | None = None) -> None:
    import re
    import tiktoken

    args = parse_args(argv)
    if args.token_budget < 1:
        raise SystemExit("--token-budget must be positive")
    if args.max_notes is not None and args.max_notes < 1:
        raise SystemExit("--max-notes must be positive")
    if args.small_model_daily_limit < 1 or args.large_model_daily_limit < 1:
        raise SystemExit("daily token limits must be positive")
    api_key = resolve_evaluation_api_key("openai", explicit=None)
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is not configured")
    adapter = LongMemEvalAdapter()
    cases = {case.case_id: case for case in adapter.load_cases(args.dataset)}
    queries = {query.query_id: query for query in adapter.load_queries(args.dataset)}
    with args.ranking.open(encoding="utf-8", newline="") as handle:
        ranking_rows = list(csv.DictReader(handle))
    if args.ranking_benchmark is not None:
        ranking_rows = [
            row for row in ranking_rows
            if row.get("benchmark") == args.ranking_benchmark
        ]
    if args.evaluation_split != "all":
        ranking_rows = [
            row for row in ranking_rows
            if row.get("evaluation_split") == args.evaluation_split
        ]
    if args.evaluable_only:
        ranking_rows = [
            row for row in ranking_rows
            if str(row.get("evaluable", "")).strip().lower() == "true"
        ]
    sample_order = args.sample_order
    if args.case_id_file is not None:
        requested = [
            line.strip()
            for line in args.case_id_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        rows_by_id = {
            str(row.get("query_id") or row.get("case_id")): row
            for row in ranking_rows
        }
        missing = [item for item in requested if item not in rows_by_id]
        if missing:
            raise SystemExit(
                "case/query IDs are absent from the selected ranking rows: "
                + ", ".join(missing)
            )
        ranking_rows = [rows_by_id[item] for item in requested]
        sample_order = f"manifest:{_portable(args.case_id_file)}"
    elif args.sample_order == "stable-hash":
        ranking_rows = _stable_sample_order(ranking_rows)
    if args.limit is not None:
        ranking_rows = ranking_rows[: args.limit]
    if not ranking_rows:
        raise SystemExit("no ranking rows matched the requested benchmark/limit")
    encoding = tiktoken.get_encoding("o200k_base")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.output_dir / "responses.jsonl"
    cache = _load_cache(cache_path)
    seed_cache_keys = {
        key
        for seed_path in args.seed_response_cache
        for key in _load_cache(seed_path)
    }
    seeded_responses_this_invocation = _merge_seed_caches(
        cache_path=cache_path,
        cache=cache,
        seed_paths=args.seed_response_cache,
    )
    seeded_responses = len(seed_cache_keys.intersection(cache))
    ledger = DailyTokenLedger(
        args.usage_ledger,
        limits={
            "small": args.small_model_daily_limit,
            "large": args.large_model_daily_limit,
        },
    )
    source_name = _portable(args.output_dir)
    # Bootstrap the ledger from this run's durable cache. Deduplication by cache
    # key makes this safe on every resume.
    for cached in cache.values():
        ledger.record_usage(
            record_id=_usage_record_id(cached),
            model=str(cached["model"]),
            namespace=str(cached["namespace"]),
            prompt_tokens=cached.get("prompt_tokens"),
            completion_tokens=cached.get("completion_tokens"),
            source=source_name,
            day_utc=_cached_response_utc_day(cached),
        )

    plans = []
    estimates = {"small": 0, "large": 0}
    for source in ranking_rows:
        case = cases[source["case_id"]]
        query = queries[source["query_id"]]
        case_dir = args.corpus_root / case.case_id
        source_index = build_note_source_index(
            case, note_identity_version="role_aware_messages_v2"
        )
        ranked = []
        for rank, filename in enumerate(
            filter(None, source["ranked_note_ids"].split("|")), start=1
        ):
            ranked.append(materialize_retrieved_note(
                RawRetrievedItem(filename=filename, path=case_dir / filename, score=0.0),
                case_dir=case_dir,
                source_index=source_index,
                rank=rank,
            ))
        packed, used_tokens = _pack_notes(
            ranked,
            encoding=encoding,
            token_budget=args.token_budget,
            max_notes=args.max_notes,
        )
        reader_prompt = build_longmemeval_prompt(query=query, notes=packed)
        reader_key = _cache_key(
            namespace="reader", model=args.reader_model, prompt=reader_prompt,
            max_tokens=READER_MAX_TOKENS, temperature=0.0,
        )
        if reader_key not in cache:
            estimates[complimentary_pool(args.reader_model)] += (
                len(encoding.encode(reader_prompt, disallowed_special=()))
                + READER_MAX_TOKENS
                + REQUEST_TOKEN_OVERHEAD
            )
            # The future response can use the full reader allowance. Add that
            # allowance to the judge prompt's known fixed portion.
            empty_judge_prompt = build_longmemeval_judge_prompt(
                query=query, predicted="", gold=query.gold_answer
            )
            estimates[complimentary_pool(args.judge_model)] += (
                len(encoding.encode(empty_judge_prompt, disallowed_special=()))
                + READER_MAX_TOKENS
                + JUDGE_MAX_TOKENS
                + REQUEST_TOKEN_OVERHEAD
            )
        else:
            predicted = str(cache[reader_key]["response"])
            judge_prompt = build_longmemeval_judge_prompt(
                query=query, predicted=predicted, gold=query.gold_answer
            )
            judge_key = _cache_key(
                namespace="judge", model=args.judge_model, prompt=judge_prompt,
                max_tokens=JUDGE_MAX_TOKENS, temperature=0.0,
            )
            if judge_key not in cache:
                estimates[complimentary_pool(args.judge_model)] += (
                    len(encoding.encode(judge_prompt, disallowed_special=()))
                    + JUDGE_MAX_TOKENS
                    + REQUEST_TOKEN_OVERHEAD
                )
        plans.append((source, case, query, packed, used_tokens, reader_prompt))

    reservation_id, preflight = ledger.reserve(estimates, source=source_name)
    preflight.update({
        "queries": len(plans),
        "reader_model": args.reader_model,
        "judge_model": args.judge_model,
        "reader_max_tokens_per_call": READER_MAX_TOKENS,
        "judge_max_tokens_per_call": JUDGE_MAX_TOKENS,
        "request_token_overhead": REQUEST_TOKEN_OVERHEAD,
        "status": "approved",
    })
    (args.output_dir / "token_budget_preflight.json").write_text(
        json.dumps(preflight, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        "token preflight approved: "
        + ", ".join(f"{pool}={tokens:,}" for pool, tokens in estimates.items()),
        flush=True,
    )
    if args.budget_check_only:
        ledger.release(reservation_id)
        print(f"wrote {args.output_dir / 'token_budget_preflight.json'}")
        return

    reader = get_llm(
        "openai", model=args.reader_model, api_key=api_key,
        base_url=args.api_url, json_mode=False,
    )
    judge = get_llm(
        "openai", model=args.judge_model, api_key=api_key,
        base_url=args.api_url, json_mode=False,
    )
    output = []
    try:
        for position, (
            source, case, query, packed, used_tokens, reader_prompt
        ) in enumerate(
            plans, start=1
        ):
            reader_record = _cached_generate(
                reader,
                cache_path=cache_path,
                cache=cache,
                namespace="reader",
                model=args.reader_model,
                prompt=reader_prompt,
                max_tokens=READER_MAX_TOKENS,
            )
            ledger.record_usage(
                record_id=_usage_record_id(reader_record),
                model=args.reader_model,
                namespace="reader",
                prompt_tokens=reader_record.get("prompt_tokens"),
                completion_tokens=reader_record.get("completion_tokens"),
                source=source_name,
                day_utc=_cached_response_utc_day(reader_record),
            )
            predicted = str(reader_record["response"])
            judge_prompt = build_longmemeval_judge_prompt(
                query=query, predicted=predicted, gold=query.gold_answer
            )
            judge_record = _cached_generate(
                judge,
                cache_path=cache_path,
                cache=cache,
                namespace="judge",
                model=args.judge_model,
                prompt=judge_prompt,
                max_tokens=JUDGE_MAX_TOKENS,
            )
            ledger.record_usage(
                record_id=_usage_record_id(judge_record),
                model=args.judge_model,
                namespace="judge",
                prompt_tokens=judge_record.get("prompt_tokens"),
                completion_tokens=judge_record.get("completion_tokens"),
                source=source_name,
                day_utc=_cached_response_utc_day(judge_record),
            )
            judge_text = str(judge_record["response"])
            output.append({
                "case_id": case.case_id,
                "query_id": query.query_id,
                "evaluation_split": source.get("evaluation_split"),
                "evaluable": source.get("evaluable"),
                "question_type": query.question_type,
                "question": query.question,
                "gold_answer": query.gold_answer,
                "predicted_answer": predicted,
                "official_correct": bool(re.match(r"^\s*yes\b", judge_text, re.I)),
                "judge_response": judge_text,
                "token_f1": token_f1(predicted, query.gold_answer),
                "exact_match": exact_match(predicted, query.gold_answer),
                "context_note_ids": "|".join(note.filename for note in packed),
                "context_notes": len(packed),
                "context_tokens": used_tokens,
                "reader_prompt_tokens": reader_record.get("prompt_tokens"),
                "reader_completion_tokens": reader_record.get("completion_tokens"),
                "judge_prompt_tokens": judge_record.get("prompt_tokens"),
                "judge_completion_tokens": judge_record.get("completion_tokens"),
            })
            _write_csv(args.output_dir / "per_query.csv", output)
            print(
                f"answered {position}/{len(plans)} case={case.case_id} "
                f"correct={output[-1]['official_correct']}",
                flush=True,
            )
    finally:
        ledger.release(reservation_id)
    accuracy = statistics.fmean(row["official_correct"] for row in output)
    question_type_rows = []
    by_type: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in output:
        by_type[str(row["question_type"])].append(row)
    for question_type, rows in sorted(by_type.items()):
        question_type_rows.append({
            "question_type": question_type,
            "queries": len(rows),
            "official_accuracy": statistics.fmean(
                row["official_correct"] for row in rows
            ),
            "mean_context_notes": statistics.fmean(
                row["context_notes"] for row in rows
            ),
            "mean_context_tokens": statistics.fmean(
                row["context_tokens"] for row in rows
            ),
            "mean_reader_prompt_tokens": statistics.fmean(
                row["reader_prompt_tokens"] for row in rows
            ),
            "mean_reader_completion_tokens": statistics.fmean(
                row["reader_completion_tokens"] for row in rows
            ),
        })
    _write_csv(args.output_dir / "question_type_summary.csv", question_type_rows)
    usage = {
        "mean_context_notes": statistics.fmean(
            row["context_notes"] for row in output
        ),
        "mean_context_tokens": statistics.fmean(
            row["context_tokens"] for row in output
        ),
        "mean_reader_prompt_tokens": statistics.fmean(
            row["reader_prompt_tokens"] for row in output
        ),
        "mean_reader_completion_tokens": statistics.fmean(
            row["reader_completion_tokens"] for row in output
        ),
        "mean_judge_prompt_tokens": statistics.fmean(
            row["judge_prompt_tokens"] for row in output
        ),
        "mean_judge_completion_tokens": statistics.fmean(
            row["judge_completion_tokens"] for row in output
        ),
    }
    summary = {
        "experiment": "ranking_answer_pilot",
        "benchmark": args.ranking_benchmark or "longmemeval_s_cleaned",
        "ingestion_model": args.corpus_root.name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_head": _git_head(),
        "ranking": _portable(args.ranking),
        "ranking_sha256": _sha256(args.ranking),
        "dataset": _portable(args.dataset),
        "dataset_sha256": _sha256(args.dataset),
        "corpus_root": _portable(args.corpus_root),
        "queries": len(output),
        "token_budget": args.token_budget,
        "max_notes": args.max_notes,
        "packing": "complete_reader_visible_note_bodies",
        "sample_order": sample_order,
        "evaluation_split": args.evaluation_split,
        "evaluable_only": args.evaluable_only,
        "case_id_file": (
            _portable(args.case_id_file) if args.case_id_file is not None else None
        ),
        "case_id_file_sha256": (
            _sha256(args.case_id_file) if args.case_id_file is not None else None
        ),
        "reader_model": args.reader_model,
        "judge_model": args.judge_model,
        "temperature": 0.0,
        "official_accuracy": accuracy,
        "mean_token_f1": statistics.fmean(row["token_f1"] for row in output),
        "exact_match": statistics.fmean(row["exact_match"] for row in output),
        "usage": usage,
        "question_types": question_type_rows,
        "response_cache": _portable(cache_path),
        "seed_response_caches": [
            _portable(path) for path in args.seed_response_cache
        ],
        "seeded_responses": seeded_responses,
        "seeded_responses_this_invocation": seeded_responses_this_invocation,
        "daily_token_ledger": _portable(args.usage_ledger),
        "token_budget_preflight": _portable(
            args.output_dir / "token_budget_preflight.json"
        ),
    }
    serialized_summary = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    (args.output_dir / "summary.json").write_text(
        serialized_summary, encoding="utf-8"
    )
    # The evaluation-results publisher treats run.json as the immutable run
    # manifest. Keep summary.json for analysis compatibility while making a
    # freshly generated answer run directly publishable without restaging it.
    (args.output_dir / "run.json").write_text(
        serialized_summary, encoding="utf-8"
    )
    question_type_table = [
        "| Question type | Cases | Accuracy | Mean notes | Mean body tokens | Mean reader prompt tokens |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    question_type_table.extend(
        f"| {row['question_type']} | {row['queries']} | "
        f"{row['official_accuracy']:.1%} | {row['mean_context_notes']:.2f} | "
        f"{row['mean_context_tokens']:.0f} | {row['mean_reader_prompt_tokens']:.0f} |"
        for row in question_type_rows
    )
    (args.output_dir / "summary.md").write_text(
        "# Experiment 5 answer pilot\n\n"
        f"- Benchmark: `{summary['benchmark']}`\n"
        f"- Dataset: `{summary['dataset']}`\n"
        f"- Ingestion model: `{summary['ingestion_model']}`\n"
        f"- Queries: {len(output)} evaluated benchmark questions\n"
        f"- Context budget: {args.token_budget:,} reader-visible body tokens\n"
        f"- Note ceiling: {args.max_notes if args.max_notes is not None else 'none'}\n"
        "- Packing: complete note bodies; generated tag headings excluded; "
        "oversized notes skipped\n"
        f"- Reader: `{args.reader_model}` with Chain-of-Note, temperature 0\n"
        f"- Judge: `{args.judge_model}` with the official binary prompt\n"
        f"- Daily API budget preflight: `{_portable(args.output_dir / 'token_budget_preflight.json')}`\n"
        f"- Shared UTC usage ledger: `{_portable(args.usage_ledger)}`\n"
        f"- Official answer accuracy: **{accuracy:.1%}**\n"
        f"- Mean token F1: **{summary['mean_token_f1']:.3f}**\n"
        f"- Exact match: **{summary['exact_match']:.1%}**\n"
        f"- Mean complete notes: **{usage['mean_context_notes']:.2f}**\n"
        f"- Mean note-body tokens: **{usage['mean_context_tokens']:.0f}**\n"
        f"- Mean reader prompt tokens: **{usage['mean_reader_prompt_tokens']:.0f}**\n\n"
        "## By question type\n\n"
        + "\n".join(question_type_table)
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {args.output_dir}")


if __name__ == "__main__":
    main()
