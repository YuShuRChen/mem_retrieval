"""Retrieval-only offline eval for ATANT over pre-extracted TagGraph notes.

ATANT questions carry no gold session labels — only ``expected_contains``
(answer substrings). Retrieval relevance is therefore judged by content match:
a retrieved note is *relevant* when its text contains the expected strings
(case-insensitive). We report both matching modes:

  * strict — the note contains ALL expected strings (primary)
  * any    — the note contains at least one expected string (lenient)

Metrics per question: MRR (reciprocal rank of first relevant note) and
recall@5 (1 if a relevant note appears in the top 5). Aggregated per split.

Usage:
  python3 references/evaluations/atant_offline_eval.py \
      --split core --model gpt-oss --lexical-variant tfidf \
      --output eval/results/paper_lexical/atant_core_tfidf_gpt-oss.csv
"""
import argparse
import csv
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
for p in (str(_REPO), str(_HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.methods.tag_graph.graph import TagGraph  # noqa: E402

SPLITS = ("core", "stress_round_2", "stress_round_3", "stress_round_4",
          "stress_round_5")


def load_stories(corpus_path: Path, split: str):
    stories = []
    with open(corpus_path) as f:
        for line in f:
            d = json.loads(line)
            if d.get("split") == split:
                stories.append(d)
    return stories


def story_dir_index(notes_root: Path):
    """Map story_id (int) -> note directory, using the NNN_ prefix."""
    idx = {}
    if not notes_root.is_dir():
        return idx
    for d in notes_root.iterdir():
        if d.is_dir() and d.name[:3].isdigit():
            idx[int(d.name[:3])] = d
    return idx


def first_relevant_rank(hits, expected, mode):
    """1-based rank of the first hit whose content matches, else None."""
    exp = [e.lower() for e in expected]
    for i, h in enumerate(hits):
        content = (h.content or "").lower()
        ok = all(e in content for e in exp) if mode == "strict" \
            else any(e in content for e in exp)
        if ok:
            return i + 1
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="benchmark/ATANT/atant-corpus.jsonl")
    ap.add_argument("--split", required=True, choices=SPLITS)
    ap.add_argument("--provider", default="openai")
    ap.add_argument("--model", default="gpt-oss")
    ap.add_argument("--lexical-variant", default="tfidf",
                    choices=["basic", "stopwords", "tfidf"])
    ap.add_argument("--retrieval", default="lexical", choices=["lexical", "bm25"],
                    help="lexical (TagGraph variant) or bm25 (Okapi floor)")
    ap.add_argument("--depth", type=int, default=40)
    ap.add_argument("--limit", type=int, default=None, help="Max stories")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    corpus = _REPO / args.corpus
    notes_root = (_REPO / "data" / "atant" / args.split / "tag_graph"
                  / args.provider / args.model)
    stories = load_stories(corpus, args.split)
    if args.limit:
        stories = stories[:args.limit]
    dirs = story_dir_index(notes_root)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    skipped = 0
    for story in stories:
        sdir = dirs.get(story["story_id"])
        if sdir is None:
            skipped += 1
            continue
        tg = TagGraph(storage_dir=sdir, llm=None)
        # The engine builds lazily inside query(); we read tg.engine directly,
        # so load the notes explicitly or every search returns nothing.
        tg._refresh_engine()
        bm25 = None
        if args.retrieval == "bm25":
            from src.methods.tag_graph.bm25 import BM25Scorer, bm25_search
            notes = {n: d.get("content", "")
                     for n, d in tg.engine.kg.nodes(data=True)
                     if d.get("kind") == "file"}
            bm25 = BM25Scorer()
            bm25.index(notes)
        for q in story["questions"]:
            if bm25 is not None:
                hits = bm25_search(bm25, q["question"], k=args.depth,
                                   depth=args.depth)
            else:
                hits = tg.engine.search(q["question"], k=args.depth,
                                        variant=args.lexical_variant)
            row = {
                "story_id": story["story_id"],
                "category": story["category"],
                "question_id": q["question_id"],
                "question": q["question"],
                "expected": "|".join(q["expected_contains"]),
                "n_hits": len(hits),
            }
            for mode in ("strict", "any"):
                rank = first_relevant_rank(hits, q["expected_contains"], mode)
                row[f"rank_{mode}"] = rank if rank else ""
                row[f"mrr_{mode}"] = 1.0 / rank if rank else 0.0
                row[f"recall5_{mode}"] = 1.0 if rank and rank <= 5 else 0.0
            rows.append(row)

    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    n = len(rows)
    print(f"split={args.split} variant={args.lexical_variant} "
          f"model={args.model} questions={n} skipped_stories={skipped}")
    for mode in ("strict", "any"):
        mrr = sum(r[f"mrr_{mode}"] for r in rows) / n
        r5 = 100 * sum(r[f"recall5_{mode}"] for r in rows) / n
        print(f"  {mode:6s}: MRR={mrr:.3f} recall@5={r5:.1f}")


if __name__ == "__main__":
    main()
