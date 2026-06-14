"""Token + cost audit for the tag_graph extraction pipeline.

Estimates what it costs to *ingest* (5W-extract) each benchmark with the
commercial APIs we're considering. The pipeline (see
``longmemeval_to_taggraph.py``) extracts **once per interaction pair**
(user+assistant turn) and injects the **growing ontology** into every prompt,
so cost has three parts per call:

    input  = fixed_template (~965 tok) + dialogue_text + ontology_in_prompt
    output = ~one small 5W JSON per call

The ontology term is the dominant uncertainty: it grows within a
case/conversation (and resets at the next one), so we report a low/mid/high
band rather than a single number.

Two benchmarks:
  - LongMemEval-S : data/longmemeval_s_cleaned.json  (per-case ontology reset)
  - LoCoMo (ATANT): data/locomo10.json               (per-conversation reset)

LoCoMo is the corpus the ATANT v1.1 artifacts analyse
(github.com/Kenotic-Labs/ATANT); the data ships with the LoCoMo benchmark
(github.com/snap-research/locomo, data/locomo10.json).

Run:
    python -m src.evaluations.token_audit
    python -m src.evaluations.token_audit --out-per-call 200 --ontology 0,1000,2000
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from src.evaluations.longmemeval_loader import load_dataset
from src.methods.tag_graph.prompts import format_extraction_prompt

# --- cost model constants ---------------------------------------------------
CHARS_PER_TOKEN = 4.0  # rough English heuristic; ±15% vs a real tokenizer
DEFAULT_OUT_PER_CALL = 180  # 5W+extra+summary JSON, measured ~120-250
DEFAULT_ONTOLOGY = (0, 1000, 2000)  # avg ontology tokens injected per call (low/mid/high)

# $ per 1M tokens (input, output). VERIFY against current pricing pages.
PRICES = {
    "Claude Haiku 4.5": (1.00, 5.00),   # est. — confirm on anthropic.com/pricing
    "gpt-4o-mini":      (0.15, 0.60),   # stable
}
BATCH_DISCOUNT = 0.50  # both vendors offer ~50% off async batch

# fixed instruction template size, measured live from the real prompt
TEMPLATE_TOKENS = len(format_extraction_prompt("", "", [])) / CHARS_PER_TOKEN


@dataclass
class Audit:
    name: str
    groups: int          # ontology-reset boundaries (cases / conversations)
    calls: int           # extraction calls = non-empty interaction pairs
    text_tokens: float   # dialogue (user+assistant) input tokens
    questions: int       # QA pairs (for the separate answering phase)


# --- loaders: both reduce to (group, [(user_text, assistant_text), ...]) -----

def audit_longmemeval(path: Path) -> Audit:
    cases = load_dataset(str(path))
    calls = 0
    text_chars = 0
    questions = len(cases)  # one question per case
    for c in cases:
        for s in c.sessions:
            t = s.turns
            for i in range(0, len(t), 2):
                user = t[i].content.strip()
                asst = t[i + 1].content.strip() if i + 1 < len(t) else ""
                if not user:
                    continue
                calls += 1
                text_chars += len(user) + len(asst)
    return Audit("LongMemEval-S", len(cases), calls, text_chars / CHARS_PER_TOKEN, questions)


_SESSION_RE = re.compile(r"^session_(\d+)$")


def audit_locomo(path: Path) -> Audit:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("conversations") or list(data.values())
    calls = 0
    text_chars = 0
    questions = 0
    for conv in data:
        questions += len(conv.get("qa") or conv.get("qa_pairs") or [])
        cc = conv.get("conversation", {})
        # gather session turn-lists in session order
        sessions = sorted(
            ((int(m.group(1)), v) for k, v in cc.items()
             if (m := _SESSION_RE.match(k)) and isinstance(v, list)),
            key=lambda kv: kv[0],
        )
        for _, turns in sessions:
            for i in range(0, len(turns), 2):
                a = (turns[i].get("text") or "").strip()
                b = (turns[i + 1].get("text") or "").strip() if i + 1 < len(turns) else ""
                if not a:
                    continue
                calls += 1
                text_chars += len(a) + len(b)
    return Audit("LoCoMo (ATANT)", len(data), calls, text_chars / CHARS_PER_TOKEN, questions)


# --- estimation + reporting --------------------------------------------------

def input_tokens(a: Audit, ontology_per_call: float) -> float:
    return a.text_tokens + (TEMPLATE_TOKENS + ontology_per_call) * a.calls


def fmt_usd(x: float) -> str:
    return f"${x:,.2f}"


def report(audits: list[Audit], out_per_call: int, ontologies: tuple[int, ...]) -> None:
    print("=" * 78)
    print("TAG_GRAPH EXTRACTION — TOKEN & COST AUDIT")
    print("=" * 78)
    print(f"cost model: input = template({TEMPLATE_TOKENS:.0f} tok) + dialogue + ontology(growing);"
          f" output = {out_per_call} tok/call")
    print(f"pricing ($/1M in,out): " + "  ".join(f"{m} {i}/{o}" for m, (i, o) in PRICES.items())
          + f"   | batch -{BATCH_DISCOUNT:.0%}")

    for a in audits:
        out_tokens = out_per_call * a.calls
        print("\n" + "-" * 78)
        print(f"{a.name}")
        print(f"  groups (ontology resets) : {a.groups:,}")
        print(f"  extraction calls (pairs) : {a.calls:,}")
        print(f"  dialogue input tokens    : {a.text_tokens/1e6:.2f}M (avg {a.text_tokens/max(a.calls,1):.0f}/call)")
        print(f"  output tokens            : {out_tokens/1e6:.2f}M")
        print(f"  questions (answer phase) : {a.questions:,}")
        print(f"  {'ontology/call':>16} | {'input tok':>10} | "
              + " | ".join(f"{m:>22}" for m in PRICES))
        for onto in ontologies:
            in_tok = input_tokens(a, onto)
            cells = []
            for _m, (pi, po) in PRICES.items():
                cost = in_tok / 1e6 * pi + out_tokens / 1e6 * po
                cells.append(f"{fmt_usd(cost)} (batch {fmt_usd(cost*BATCH_DISCOUNT)})".rjust(22))
            label = "none" if onto == 0 else f"~{onto}"
            print(f"  {label:>16} | {in_tok/1e6:9.1f}M | " + " | ".join(cells))

    # combined (both benchmarks), at the mid ontology scenario
    mid = ontologies[len(ontologies) // 2]
    print("\n" + "=" * 78)
    print(f"COMBINED (both benchmarks) @ mid ontology ~{mid} tok/call, out {out_per_call}/call")
    print("=" * 78)
    tot_in = sum(input_tokens(a, mid) for a in audits)
    tot_out = sum(out_per_call * a.calls for a in audits)
    tot_calls = sum(a.calls for a in audits)
    print(f"  total extraction calls : {tot_calls:,}")
    print(f"  total input tokens     : {tot_in/1e6:.1f}M")
    print(f"  total output tokens    : {tot_out/1e6:.1f}M")
    for m, (pi, po) in PRICES.items():
        cost = tot_in / 1e6 * pi + tot_out / 1e6 * po
        print(f"  {m:18s}: {fmt_usd(cost)}   (batch {fmt_usd(cost*BATCH_DISCOUNT)})")
    print("\nnotes:")
    print("  * extraction only; the answer phase adds ~1 small call per question")
    print("    (input ≈ retrieved notes + question, output ≈ short answer) — minor vs ingestion.")
    print("  * ontology band is the dominant uncertainty; run a few cases to pin the real avg.")
    print("  * prompt caching can cut the fixed template (~965 tok) further if enabled.")


def main() -> int:
    ap = argparse.ArgumentParser(description="Token/cost audit for tag_graph extraction.")
    ap.add_argument("--longmemeval", type=Path, default=_REPO / "data" / "longmemeval_s_cleaned.json")
    ap.add_argument("--locomo", type=Path, default=_REPO / "data" / "locomo10.json")
    ap.add_argument("--out-per-call", type=int, default=DEFAULT_OUT_PER_CALL)
    ap.add_argument("--ontology", default=",".join(map(str, DEFAULT_ONTOLOGY)),
                    help="comma-separated avg ontology tokens/call scenarios (default: %(default)s)")
    args = ap.parse_args()

    ontologies = tuple(int(x) for x in args.ontology.split(",") if x.strip() != "")

    audits: list[Audit] = []
    if args.longmemeval.exists():
        audits.append(audit_longmemeval(args.longmemeval))
    else:
        print(f"skip LongMemEval (not found: {args.longmemeval})", file=sys.stderr)
    if args.locomo.exists():
        audits.append(audit_locomo(args.locomo))
    else:
        print(f"skip LoCoMo (not found: {args.locomo})", file=sys.stderr)

    if not audits:
        print("no benchmarks found", file=sys.stderr)
        return 2
    report(audits, args.out_per_call, ontologies)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
