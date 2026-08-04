"""CLI driver for the graph-memory benchmark.

Usage examples:

  # 10-case smoke test, no GPU needed (dummy LLM)
  python -m eval.run_experiment \
      --dataset data/longmemeval_s.json \
      --system graph_memory --llm dummy --limit 10 \
      --output eval/results/smoke.csv

  # Real run on Colab with vLLM + Qwen2.5
  python -m eval.run_experiment \
      --dataset data/longmemeval_s.json \
      --system graph_memory --llm vllm \
      --vllm-model Qwen/Qwen2.5-7B-Instruct-AWQ \
      --output eval/results/qwen25_graph.csv

  # Compare three systems back-to-back
  for sys in no_memory full_history graph_memory; do
    python -m eval.run_experiment --dataset ... --system $sys \
       --output eval/results/$sys.csv --limit 50
  done
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

# Make imports work when invoked as `python -m eval.run_experiment`.
_HERE = Path(__file__).resolve().parent
_SVC = _HERE.parent
if str(_SVC) not in sys.path:
    sys.path.insert(0, str(_SVC))

from .llm_client import build_client  # noqa: E402
from .longmemeval_loader import iter_cases  # noqa: E402
from .metrics import aggregate  # noqa: E402
from .runner import RunnerConfig, run_case  # noqa: E402

log = logging.getLogger("eval")


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="LongMemEval driver for graph-memory")
    p.add_argument("--dataset", required=True, help="path to longmemeval_{s,m,l}.json")
    p.add_argument("--system", default="graph_memory",
                   choices=["graph_memory", "openclaw", "openclaw_ts", "no_memory", "full_history", "a_mem"])
    p.add_argument("--limit", type=int, default=None, help="cap N cases (pilot mode)")
    p.add_argument("--k", type=int, default=5, help="methods top-k")
    p.add_argument("--ingest", default="session", choices=["session", "turn"],
                   help="ingest granularity for graph_memory")
    p.add_argument("--llm", default="dummy", choices=["dummy", "vllm", "openai"])
    p.add_argument("--vllm-model", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    p.add_argument("--vllm-quant", default="awq", help="awq, gptq, or empty for fp16")
    p.add_argument("--vllm-max-len", type=int, default=8192)
    p.add_argument("--openai-model", default="gpt-4o-mini")
    p.add_argument("--openai-base-url", default=None)
    p.add_argument("--output", required=True, help="CSV output path")
    p.add_argument("--summary", default=None, help="optional JSON summary path")
    p.add_argument("--memory-root", default=None,
                   help="where to put each case's notes/ + ontology.md "
                        "(default: a temp dir, wiped per case)")
    p.add_argument("--trace-dir", default=None,
                   help="if set, write per-case trace JSON (ingested 5W, methods "
                        "hits + scores, answer prompt + raw output) and keep the "
                        "memory dir alongside each trace, instead of a temp dir.")
    p.add_argument("--resume", action="store_true",
                   help="skip cases whose question_id is already in --output. "
                        "Combined with per-case CSV flushing this makes long runs "
                        "crash-safe — restart with the same flags to continue.")
    p.add_argument("--no-answer", dest="no_answer", action="store_true",
                   help="retrieval-only: skip the answer LLM call. Ingest + "
                        "retrieve still run (graph_memory still needs an "
                        "extraction LLM), but only retrieval metrics "
                        "(recall@k/mrr/precision) are meaningful — answer_f1/em "
                        "will be 0.")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    llm = _build_llm(args)
    cfg = RunnerConfig(system=args.system, k=args.k, ingest_granularity=args.ingest,
                       retrieval_only=args.no_answer)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    memory_root = Path(args.memory_root) if args.memory_root else None
    trace_dir = Path(args.trace_dir) if args.trace_dir else None
    if trace_dir is not None:
        trace_dir.mkdir(parents=True, exist_ok=True)
        # When tracing, anchor memory dirs under trace_dir so traces and
        # the on-disk .md notes for each case live together.
        if memory_root is None:
            memory_root = trace_dir

    # Load previously-completed rows when resuming.
    rows: List[Dict[str, object]] = _load_existing_rows(out_path) if args.resume else []
    done_qids = {str(r.get("question_id", "")) for r in rows}

    all_cases = list(iter_cases(args.dataset, limit=args.limit))
    cases = [c for c in all_cases if c.question_id not in done_qids]
    total = len(all_cases)
    skipped = total - len(cases)
    log.info("running %d case(s) (skipped %d already-done) with system=%s llm=%s",
             len(cases), skipped, args.system, args.llm)
    if skipped:
        print(f"resume: skipping {skipped} already-completed case(s) in {out_path}")

    try:
        from tqdm import tqdm  # type: ignore
        iterator = tqdm(cases, desc=f"{args.system}/{args.llm}", initial=skipped, total=total)
    except ImportError:
        iterator = cases

    from .runner import CaseResult, Trace
    for i, case in enumerate(iterator, start=skipped):
        case_root = _per_case_root(memory_root, case.question_id, i)
        trace = Trace() if trace_dir is not None else None
        try:
            res = run_case(case, llm=llm, cfg=cfg, notes_root=case_root, trace=trace)
        except Exception as e:
            log.exception("case %s failed", case.question_id)
            res = CaseResult(
                question_id=case.question_id,
                question_type=case.question_type,
                question=case.question,
                system=args.system,
                predicted="",
                gold=case.gold_answer,
                error=str(e),
            )
        rows.append(res.as_row())
        if trace is not None and trace_dir is not None:
            _write_trace(trace_dir, case.question_id, i, trace)
        # Per-case flush so crashes don't lose progress.
        _write_csv(rows, out_path)

    _write_csv(rows, out_path)

    # Tear down the openclaw TS daemon if we spun one up.
    if args.system == "openclaw_ts":
        try:
            from .runner import close_openclaw_ts_daemon
            close_openclaw_ts_daemon()
        except Exception as e:
            log.warning("close_openclaw_ts_daemon failed: %s", e)

    summary = _summarize(rows)
    summary_path = Path(args.summary) if args.summary else out_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n=== {args.system} / {args.llm}  (n={len(rows)}/{total}) ===")
    for k, v in summary.items():
        if isinstance(v, float):
            print(f"  {k:<30} {v:.4f}")
        else:
            print(f"  {k:<30} {v}")
    print(f"\nrows  → {out_path}")
    print(f"stats → {summary_path}")
    return 0


def _build_llm(args):
    if args.llm == "dummy":
        return build_client("dummy")
    if args.llm == "vllm":
        return build_client(
            "vllm",
            model=args.vllm_model,
            quantization=args.vllm_quant or None,
            max_model_len=args.vllm_max_len,
        )
    if args.llm == "openai":
        return build_client("openai", model=args.openai_model, base_url=args.openai_base_url)
    raise ValueError(f"unknown llm: {args.llm}")


def _per_case_root(base: Path | None, qid: str, i: int) -> Path:
    if base is None:
        d = Path(tempfile.mkdtemp(prefix=f"gm-{i:04d}-"))
        return d
    safe = "".join(c for c in qid if c.isalnum() or c in "-_") or f"case_{i}"
    d = base / safe
    d.mkdir(parents=True, exist_ok=True)
    return d


def _write_trace(trace_dir: Path, qid: str, i: int, trace) -> None:
    safe = "".join(c for c in qid if c.isalnum() or c in "-_") or f"case_{i}"
    p = trace_dir / safe / "trace.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(trace.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


def _load_existing_rows(path: Path) -> List[Dict[str, object]]:
    """Read prior CSV (for --resume). Returns [] if file is missing or empty."""
    if not path.exists() or path.stat().st_size == 0:
        return []
    import csv
    with path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # Coerce numeric-looking columns back to floats so aggregation still works.
    for r in rows:
        for k, v in list(r.items()):
            if isinstance(v, str) and v not in ("", None):
                try:
                    r[k] = float(v)
                except ValueError:
                    pass
    return rows  # type: ignore[return-value]


def _write_csv(rows: List[Dict[str, object]], path: Path) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    # Union of keys across rows so different systems' columns line up.
    keys: List[str] = []
    seen = set()
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    import csv
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _summarize(rows: List[Dict[str, object]]) -> Dict[str, float]:
    metric_keys = [
        "recall_at_1", "recall_at_3", "recall_at_5", "precision_at_5",
        "mrr", "answer_f1", "answer_em",
    ]
    latency_keys = [k for k in (rows[0].keys() if rows else []) if k.startswith("latency_")]
    token_keys = [k for k in (rows[0].keys() if rows else []) if k.startswith("tokens_")]
    summary: Dict[str, float] = {"n_cases": float(len(rows))}
    summary.update(aggregate(rows, metric_keys))
    summary.update(aggregate(rows, latency_keys))
    summary.update(aggregate(rows, token_keys))
    return summary


if __name__ == "__main__":
    raise SystemExit(main())
