"""Parallel pre-tagging pass for the tag_graph benchmark.

The six sweep scripts call the LLM 5W-tagger one session at a time (serial),
which wastes a batching-capable backend like vLLM on an A100. This script
collects every unique session text the chosen scope will need and tags them
*concurrently* (ThreadPool → many in-flight requests → vLLM continuous
batching), writing each result into the shared disk cache
(`.eval_out/tagcache/`). Afterwards the six scripts run with the same `--llm`
and every `tag()` is a cache hit, so they finish in seconds.

It is resumable: already-cached sessions are skipped, so re-running after a
Colab disconnect only does the remaining work. Use `--dry-run` to just count
the unique LLM calls a scope needs (no backend required).

Examples
--------
    # count calls only (no LLM):
    python pretag.py --dataset DATA.json --scope all --dry-run

    # pre-tag everything the six default-scale runs need, 32 concurrent:
    python pretag.py --dataset DATA.json --llm lmstudio --scope all --workers 32

Scopes: sweeps | type_breakdown | type_natural | types | entity | all
(the scale flags mirror the scripts and must match the values you run them with,
including --seed, or the cache keys won't line up).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Set

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from eval.longmemeval_loader import load_dataset
from eval.tag_graph_adapter import make_tagger

TYPES_ALL = [
    "single-session-user", "single-session-assistant", "single-session-preference",
    "multi-session", "temporal-reasoning", "knowledge-update",
]
TYPES_HARD = ["multi-session", "temporal-reasoning", "knowledge-update"]


def _case_texts(case) -> List[str]:
    return [s.as_text() for s in case.sessions if s.as_text().strip()]


def _sampled_by_type(cases, types, per_type_limit, seed) -> List:
    """Replicate the type scripts' deterministic per-type sampling."""
    by_type = defaultdict(list)
    for c in cases:
        by_type[c.question_type].append(c)
    rng = random.Random(seed)
    out = []
    for t in types:
        pool = by_type.get(t, [])
        n = min(per_type_limit, len(pool))
        out.extend(rng.sample(pool, n) if len(pool) > n else pool)
    return out


def collect_texts(dataset, scope, *, limit, per_type_limit, per_name_limit,
                  inject_counts, names, seed) -> Set[str]:
    cases = load_dataset(dataset)
    texts: Set[str] = set()

    if scope in ("all", "sweeps"):
        # corpus_sweep / natural_decay / temporal_sweep all draw only from the
        # first `limit` cases (focus + distractor pool), so their union is just
        # every session of those cases.
        for c in cases[:limit]:
            texts.update(_case_texts(c))

    if scope in ("all", "types", "type_breakdown"):
        for c in _sampled_by_type(cases, TYPES_ALL, per_type_limit, seed):
            texts.update(_case_texts(c))

    if scope in ("all", "types", "type_natural"):
        for c in _sampled_by_type(cases, TYPES_HARD, per_type_limit, seed):
            texts.update(_case_texts(c))

    if scope in ("all", "entity"):
        from entity_disambiguation import find_focus_cases, build_distractor_pool
        raw = json.loads(Path(dataset).read_text(encoding="utf-8"))
        rng = random.Random(seed)  # single rng across names, as in the script
        for name in names:
            focus = find_focus_cases(raw, name)
            if not focus:
                continue
            sampled = rng.sample(focus, min(per_name_limit, len(focus)))
            for item in sampled:
                for turns in item.get("haystack_sessions") or []:
                    txt = "\n".join(f"{t.get('role', 'user')}: {t.get('content', '')}" for t in turns)
                    if txt.strip():
                        texts.add(txt)
                pool = build_distractor_pool(raw, name, item["question_id"])
                for n_inject in inject_counts:
                    if n_inject > len(pool):
                        continue
                    inj = random.Random(seed + n_inject).sample(pool, min(n_inject, len(pool)))
                    for d in inj:
                        texts.add(d["text"])

    return texts


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--llm", default="lmstudio", help="dummy | lmstudio | gemini | openai")
    p.add_argument("--scope", default="all",
                   choices=["sweeps", "type_breakdown", "type_natural", "types", "entity", "all"])
    p.add_argument("--workers", type=int, default=32, help="concurrent in-flight requests")
    p.add_argument("--dry-run", action="store_true", help="only count unique calls; no backend")
    # scale flags — must match the values you pass to the six scripts (incl. seed)
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--per-type-limit", type=int, default=20)
    p.add_argument("--per-name-limit", type=int, default=10)
    p.add_argument("--inject-counts", default="0,5,15,30")
    p.add_argument("--names", default="Rachel,Alex,Sarah,Emily")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    inject_counts = [int(x) for x in args.inject_counts.split(",")]
    names = [n.strip() for n in args.names.split(",")]

    print(f"Collecting unique session texts for scope='{args.scope}' (seed={args.seed})...")
    texts = sorted(collect_texts(
        args.dataset, args.scope,
        limit=args.limit, per_type_limit=args.per_type_limit,
        per_name_limit=args.per_name_limit, inject_counts=inject_counts,
        names=names, seed=args.seed,
    ))
    print(f"Unique session texts to tag: {len(texts)}")

    if args.dry_run:
        print("(dry-run) no LLM calls made.")
        return 0

    tagger = make_tagger(args.llm)
    if not hasattr(tagger, "dir"):
        print(f"--llm {args.llm} is not cached/parallelizable here; nothing to pre-tag.")
        return 0

    # Skip sessions already in the cache (resumability).
    import hashlib
    from eval.tag_graph_adapter import CATEGORIES
    def cache_path(t: str) -> Path:
        h = hashlib.sha1(f"{tagger.name}\x00{t}".encode("utf-8")).hexdigest()
        return tagger.dir / f"{h}.json"

    def needs_tagging(t: str) -> bool:
        f = cache_path(t)
        if not f.exists():
            return True
        try:
            cached = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            return True  # corrupt cache → re-tag
        # all-empty 5W is usually a transient failure → retry it
        return not any(cached.get(c) for c in CATEGORIES)

    todo = [t for t in texts if needs_tagging(t)]
    print(f"Already cached: {len(texts) - len(todo)}. To tag now: {len(todo)} "
          f"(workers={args.workers}, model={tagger.name})")
    if not todo:
        print("Nothing to do — cache is complete for this scope.")
        return 0

    done = 0
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(tagger.tag, t) for t in todo]
        for _ in as_completed(futs):
            done += 1
            if done % 25 == 0 or done == len(todo):
                elapsed = time.perf_counter() - t0
                rate = done / elapsed if elapsed > 0 else 0.0
                eta = (len(todo) - done) / rate if rate > 0 else 0.0
                print(f"  {done}/{len(todo)}  {rate:.1f} calls/s  elapsed {elapsed/60:.1f}m  ETA {eta/60:.1f}m")

    print(f"Done. Tagged {len(todo)} sessions in {(time.perf_counter()-t0)/60:.1f}m. "
          f"Cache → {tagger.dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
