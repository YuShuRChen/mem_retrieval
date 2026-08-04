import sys
import json
import argparse
import csv
from pathlib import Path
from datetime import date, datetime
from typing import Dict, List, Set, Optional, Tuple, Any

# Add project root + this dir to sys.path. The eval package now lives under
# references/evaluations/ (gitignored archive), so the loader/metrics siblings
# are imported by their own dir, while src.methods/src.llm resolve via repo root.
_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
for _p in (str(_REPO), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.methods.tag_graph.graph import TagGraph
from src.methods.tag_graph.retrieval import VARIANTS
from longmemeval_loader import load_dataset, TestCase
from metrics import recall_at_k, mrr, precision_at_k, token_f1, exact_match

# Import LLM clients from src.llm
from src.llm.dummy import DummyLLMClient

_EMBED_FN = None


def get_llm_client(provider: str, model: Optional[str], api_key: Optional[str], url: Optional[str]) -> Any:
    provider = provider.lower()
    if provider == "dummy":
        return DummyLLMClient()
    elif provider == "gemini":
        from src.llm.gemini import Gemini
        import os
        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise ValueError("GEMINI_API_KEY missing. Provide via --api-key or environment.")
        model_name = model or "gemini-3.5-flash"
        return Gemini(api_key=key, model_name=model_name)
    elif provider in ["openai", "lmstudio"]:
        from src.llm.openai import OpenAILikeClient
        import os
        key = api_key or os.environ.get("OPENAI_API_KEY") or "EMPTY"
        if provider == "openai" and key == "EMPTY":
            raise ValueError("OPENAI_API_KEY missing. Provide via --api-key or environment.")
        
        # Determine defaults
        if provider == "lmstudio":
            base_url = url or "http://localhost:1234/v1"
            model_name = model or "qwen2.5-coder-7b-instruct"
        else:
            base_url = url or "https://ellm.nrp-nautilus.io/v1"
            model_name = model or "gpt-4o-mini"
            
        return OpenAILikeClient(model=model_name, base_url=base_url, api_key=key, json_mode=False)
    else:
        raise ValueError(f"Unknown LLM provider: {provider}")


def map_notes_to_sessions(case: TestCase, case_dir: Path) -> Dict[str, str]:
    """Deterministic prefix-matching to map note filenames to original session_ids."""
    note_to_session = {}
    
    # Sort sessions by full datetime (matching ingestion order)
    sorted_sessions = sorted(case.sessions, key=lambda s: s.as_datetime())
    day_counters = {}
    
    for session in sorted_sessions:
        s_date = session.as_date()
        if not s_date:
            continue
        s_date_str = s_date.isoformat()
        
        # Turn list contains pairs of [User, Assistant]
        turns = session.turns
        for t_idx in range(0, len(turns), 2):
            # Increment the counter for this specific date
            day_counters[s_date_str] = day_counters.get(s_date_str, 0) + 1
            turn_num = day_counters[s_date_str]
            prefix = f"{s_date_str}-{turn_num:03d}-"
            
            # Find the actual note file on disk that starts with this prefix
            for file_path in case_dir.glob(f"{prefix}*.md"):
                if file_path.name != "ontology.md":
                    note_to_session[file_path.name] = session.session_id
                    
    return note_to_session


def build_qa_prompt(question: str, context: str) -> str:
    return f"""You are a helpful AI assistant. Answer the user's query using only the retrieved context below.
If the answer cannot be found in the context, say "I don't know" or that you do not have a record of it.
Do not invent information.

<context>
{context}
</context>

Question: {question}
Answer:"""


def main():
    parser = argparse.ArgumentParser(description="Offline evaluation for TagGraph on pre-extracted datasets.")
    parser.add_argument("--dataset", default="benchmark/longmemeval/longmemeval_oracle.json",
                        help="Path to dataset JSON file")
    parser.add_argument("--preextracted-dir", 
                        default="/Users/ambery/mem_retrieval/data/longmemeval/longmemeval_oracle/tag_graph/openai/gpt-oss",
                        help="Directory containing pre-extracted TagGraph cases")
    parser.add_argument("--output", default="src/evaluations/results/offline_eval.csv",
                        help="CSV output path for recording results")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit the number of cases to process")
    parser.add_argument("--k", type=int, default=5,
                        help="Evaluation top-k (recall@k / context size)")
    parser.add_argument("--retrieval-depth", type=int, default=40,
                        help="File-level retrieval depth before de-dup. Hits are "
                             "collapsed to sessions then scored at --k. Decoupling "
                             "depth from k stops the top-k session budget from "
                             "collapsing under de-dup (recall@5 0.328 -> 0.389 on "
                             "qwen3-small N=500). Set == --k for the old behavior.")
    parser.add_argument("--llm", default="dummy", choices=["dummy", "gemini", "openai", "lmstudio"],
                        help="LLM provider for generating final answers")
    parser.add_argument("--model", default=None, help="LLM model name for QA")
    parser.add_argument("--api-key", default=None, help="API key for the LLM")
    parser.add_argument("--url", default=None, help="Base URL for local/custom OpenAI endpoint")
    parser.add_argument("--retrieval", default="lexical",
                        choices=["lexical", "dense", "hybrid"],
                        help="Retrieval method: lexical (TagGraph graph walk), "
                             "dense (nomic cosine over notes), hybrid (RRF of both).")
    parser.add_argument("--lexical-variant", default="tfidf", choices=list(VARIANTS),
                        help="Lexical ablation variant (--retrieval lexical only): "
                             "basic (tag overlap), stopwords (+ generic-token "
                             "filtering), tfidf (+ TF-IDF-weighted content overlap).")
    parser.add_argument("--embed-model", default="text-embedding-nomic-embed-text-v1.5",
                        help="Embedding model for dense/hybrid (LM Studio).")
    parser.add_argument("--embed-url", default="http://localhost:1234/v1",
                        help="OpenAI-compatible embeddings base URL.")
    parser.add_argument("--rrf-k", type=int, default=60, help="RRF K constant.")

    args = parser.parse_args()
    
    dataset_path = Path(args.dataset)
    preextracted_root = Path(args.preextracted_dir)
    output_path = Path(args.output)
    
    if args.output == "src/evaluations/results/offline_eval.csv":
        model_name = preextracted_root.name
        if model_name:
            tag = "" if args.retrieval == "lexical" else f"{args.retrieval}_"
            output_path = output_path.parent / f"offline_eval_{tag}{model_name}.csv"
    
    if not dataset_path.exists():
        print(f"Dataset path not found: {dataset_path}")
        return
        
    if not preextracted_root.exists():
        print(f"Pre-extracted directory not found: {preextracted_root}")
        return
        
    print(f"Loading dataset: {dataset_path}")
    cases = load_dataset(dataset_path)
    if args.limit:
        cases = cases[:args.limit]
        
    print(f"Loaded {len(cases)} cases. Initializing {args.llm} client for answer evaluation...")
    llm = get_llm_client(args.llm, args.model, args.api_key, args.url)

    global _EMBED_FN
    _EMBED_FN = None
    if args.retrieval in ("dense", "hybrid"):
        from src.methods.tag_graph.dense import make_lmstudio_embedder
        _EMBED_FN = make_lmstudio_embedder(args.embed_model, base_url=args.embed_url)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    headers = [
        "question_id", "question_type", "question_category", "question", "predicted", "gold", 
        "recall_at_1", "recall_at_3", "recall_at_5", "mrr", "answer_f1", "answer_em"
    ]
    for i in range(1, args.k + 1):
        headers.extend([f"file_{i}", f"score_{i}", f"session_{i}"])
    headers.append("error")
    
    rows = []
    
    try:
        from tqdm import tqdm
        iterator = tqdm(cases, desc="Offline Eval")
    except ImportError:
        iterator = cases
        
    for case in iterator:
        case_dir = preextracted_root / case.question_id
        if not case_dir.is_dir():
            print(f"\n[Warning] Case directory not found: {case_dir}. Skipping.")
            continue
            
        error_msg = ""
        predicted_answer = ""
        r1, r3, r5, mrr_val = 0.0, 0.0, 0.0, 0.0
        f1_val, em_val = 0.0, 0.0
        retrieved_sessions = []
        retrieved_scores = []
        retrieved_files = []
        
        try:
            # 1. Initialize TagGraph for the case (read-only, no LLM required for setup)
            tg = TagGraph(storage_dir=case_dir, llm=None)
            
            # 2. Build note -> session_id map
            note_to_session = map_notes_to_sessions(case, case_dir)
            
            # 3. Retrieve matching turns. Pull a deeper file-level list so that
            #    after de-dup to sessions we still have >= k distinct sessions.
            if args.retrieval == "lexical":
                hits = tg.engine.search(case.question, k=max(args.retrieval_depth, args.k),
                                        variant=args.lexical_variant)
            else:
                from src.methods.tag_graph.dense import DenseScorer
                from src.methods.tag_graph.hybrid import dense_search, hybrid_search
                notes = {n: d.get("content", "")
                         for n, d in tg.engine.kg.nodes(data=True) if d.get("kind") == "file"}
                dense_scorer = DenseScorer(_EMBED_FN)
                dense_scorer.index(notes)
                depth = max(args.retrieval_depth, args.k)
                if args.retrieval == "dense":
                    hits = dense_search(dense_scorer, case.question, k=depth, depth=depth)
                else:  # hybrid
                    hits = hybrid_search(tg.engine, dense_scorer, case.question,
                                         k=depth, depth=depth, k_rrf=args.rrf_k)

            # 4. Map back to sessions and de-duplicate
            seen = set()
            for hit in hits:
                filename = Path(hit.path).name
                session_id = note_to_session.get(filename)
                if session_id and session_id not in seen:
                    retrieved_sessions.append(session_id)
                    retrieved_scores.append(f"{hit.score:.4f}")
                    retrieved_files.append(filename)
                    seen.add(session_id)
            
            # 5. Compute retrieval metrics
            r1 = recall_at_k(retrieved_sessions, case.answer_session_ids, k=1)
            r3 = recall_at_k(retrieved_sessions, case.answer_session_ids, k=3)
            r5 = recall_at_k(retrieved_sessions, case.answer_session_ids, k=5)
            mrr_val = mrr(retrieved_sessions, case.answer_session_ids)
            
            # 6. Synthesize context and generate answer. Cap at --k segments so the
            #    deeper retrieval doesn't flood the QA prompt (retrieval used the
            #    full depth above; the answerer only needs the top-k).
            context_parts = []
            for hit in hits[:args.k]:
                filename = Path(hit.path).name
                file_path = case_dir / filename
                if file_path.exists():
                    content = file_path.read_text(encoding="utf-8")
                    lines = content.splitlines()
                    body = "\n".join(lines[1:]).strip() if len(lines) > 1 else content
                    context_parts.append(f"### Session Segment ({filename})\n{body}")
                    
            context = "\n\n".join(context_parts)
            qa_prompt = build_qa_prompt(case.question, context)
            
            resp = llm.generate(qa_prompt, max_tokens=256, temperature=0.0)
            predicted_answer = resp.text.strip()
            
            # 7. Compute QA metrics
            f1_val = token_f1(predicted_answer, case.gold_answer)
            em_val = exact_match(predicted_answer, case.gold_answer)
            
        except Exception as e:
            error_msg = str(e)
            print(f"\n[Error] Failed case {case.question_id}: {e}")
            
        row = {
            "question_id": case.question_id,
            "question_type": case.question_type,
            "question_category": "single-session" if "single-session" in case.question_type else "multi-session",
            "question": case.question,
            "predicted": predicted_answer,
            "gold": case.gold_answer,
            "recall_at_1": r1,
            "recall_at_3": r3,
            "recall_at_5": r5,
            "mrr": mrr_val,
            "answer_f1": f1_val,
            "answer_em": em_val,
            "error": error_msg
        }
        for i in range(1, args.k + 1):
            idx = i - 1
            if idx < len(retrieved_files):
                row[f"file_{i}"] = retrieved_files[idx]
                row[f"score_{i}"] = retrieved_scores[idx]
                row[f"session_{i}"] = retrieved_sessions[idx]
            else:
                row[f"file_{i}"] = ""
                row[f"score_{i}"] = ""
                row[f"session_{i}"] = ""
        rows.append(row)
        
    # Write to CSV
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
            
    print(f"\nResults successfully written to {output_path}")
    
    # Print Summary Table
    num_processed = len(rows)
    if num_processed > 0:
        avg_r1 = sum(r["recall_at_1"] for r in rows) / num_processed
        avg_r3 = sum(r["recall_at_3"] for r in rows) / num_processed
        avg_r5 = sum(r["recall_at_5"] for r in rows) / num_processed
        avg_mrr = sum(r["mrr"] for r in rows) / num_processed
        avg_f1 = sum(r["answer_f1"] for r in rows) / num_processed
        avg_em = sum(r["answer_em"] for r in rows) / num_processed
        
        print("\n" + "="*50)
        print(f"OFFLINE EVALUATION SUMMARY (N = {num_processed})")
        print("="*50)
        print(f"  Recall@1:        {avg_r1:.4f}")
        print(f"  Recall@3:        {avg_r3:.4f}")
        print(f"  Recall@5:        {avg_r5:.4f}")
        print(f"  MRR:             {avg_mrr:.4f}")
        print(f"  Answer F1:       {avg_f1:.4f}")
        print(f"  Exact Match:     {avg_em:.4f}")
        print("="*50)


if __name__ == "__main__":
    main()
