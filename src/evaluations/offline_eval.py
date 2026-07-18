import sys
import json
import argparse
import csv
from pathlib import Path
from datetime import date, datetime
from typing import Dict, List, Set, Optional, Tuple, Any

# Add project root to sys.path
_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from src.methods.tag_graph.graph import TagGraph
from src.evaluations.longmemeval_loader import load_dataset, TestCase
from src.evaluations.longmemeval_to_taggraph import map_notes_to_sessions
from src.evaluations.metrics import recall_at_k, mrr, precision_at_k, token_f1, exact_match

# Import LLM clients from src.llm
from src.llm.dummy import DummyLLMClient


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
    parser.add_argument("--dataset", default="benchmark/longmemeval/longmemeval_s_cleaned.json",
                        help="Path to dataset JSON file")
    parser.add_argument("--preextracted-dir", 
                        default="data/longmemeval/longmemeval_s_cleaned/tag_graph/gemini/gemini-3.5-flash",
                        help="Directory containing pre-extracted TagGraph cases")
    parser.add_argument("--output", default="src/evaluations/results/offline_eval.csv",
                        help="CSV output path for recording results")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit the number of cases to process")
    parser.add_argument("--k", type=int, default=5,
                        help="Retrieval top-k limit")
    parser.add_argument("--llm", default="dummy", choices=["dummy", "gemini", "openai", "lmstudio"],
                        help="LLM provider for generating final answers")
    parser.add_argument("--model", default=None, help="LLM model name for QA")
    parser.add_argument("--api-key", default=None, help="API key for the LLM")
    parser.add_argument("--url", default=None, help="Base URL for local/custom OpenAI endpoint")
    parser.add_argument("--method", default="tag_graph", choices=["tag_graph", "adaptive_graph"],
                        help="Graph retrieval method to evaluate")
    
    args = parser.parse_args()
    
    dataset_path = Path(args.dataset)
    preextracted_root = Path(args.preextracted_dir)
    output_path = Path(args.output)
    
    if args.output == "src/evaluations/results/offline_eval.csv":
        model_name = preextracted_root.name
        if model_name:
            output_path = output_path.parent / f"offline_eval_{args.method}_{model_name}.csv"
    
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
            # 1. Initialize the selected graph method for the case (read-only, no LLM required for setup)
            if args.method == "adaptive_graph":
                from src.methods.adaptive_graph.graph import AdaptiveGraph
                tg = AdaptiveGraph(storage_dir=case_dir, llm=None)
            else:
                tg = TagGraph(storage_dir=case_dir, llm=None)
            
            # 2. Build note -> session_id map
            note_to_session = map_notes_to_sessions(case, case_dir)
            
            # 3. Retrieve matching turns
            hits = tg.engine.search(case.question, k=args.k)
            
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
            
            # 6. Synthesize context and generate answer
            context_parts = []
            for hit in hits:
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
