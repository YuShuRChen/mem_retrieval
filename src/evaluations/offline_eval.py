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


from src.evaluations.benchmarking.llm_factory import get_llm as get_llm_client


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
    parser.add_argument("--benchmark", default="longmemeval", choices=["longmemeval", "atant", "locomo"],
                        help="Benchmark name to evaluate")
    parser.add_argument("--dataset", default="benchmark/longmemeval/longmemeval_s_cleaned.json",
                        help="Path to dataset JSON file")
    parser.add_argument("--preextracted-dir", 
                        default="data/longmemeval/longmemeval_s_cleaned/tag_graph/gemini/gemini-3.5-flash",
                        help="Directory containing pre-extracted TagGraph cases")
    parser.add_argument("--output", default="src/evaluations/results/offline_eval.csv",
                        help="CSV output path for recording results")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit the number of cases to process")
    parser.add_argument("--split", default=None,
                        help="Benchmark dataset split filter")
    parser.add_argument("--k", type=int, default=5,
                        help="Retrieval top-k limit")
    parser.add_argument("--llm", default="dummy", choices=["dummy", "gemini", "openai", "lmstudio"],
                        help="LLM provider for generating final answers")
    parser.add_argument("--model", default=None, help="LLM model name for QA")
    parser.add_argument("--api-key", default=None, help="API key for the LLM")
    parser.add_argument("--url", default=None, help="Base URL for local/custom OpenAI endpoint")
    parser.add_argument("--method", default="tag_graph_tfidf", choices=["tag_graph", "tag_graph_tfidf", "adaptive_graph"],
                        help="Graph retrieval method to evaluate")
    parser.add_argument("--note-identity-version", default=None, choices=["compact_v0", "reserved_slots_v1"],
                        help="Explicit override for note-identity version")
    
    args = parser.parse_args()
    
    dataset_path = Path(args.dataset)
    preextracted_root = Path(args.preextracted_dir)
    output_path = Path(args.output)
    
    if args.output == "src/evaluations/results/offline_eval.csv":
        model_name = preextracted_root.name
        if model_name:
            output_path = output_path.parent / f"offline_eval_{args.method}_{model_name}.csv"

    from src.evaluations.cli_contracts import CaseSelection, EvaluationOptions
    from src.evaluations.evaluate_benchmark import main as unified_main

    # Build argument list to pass directly to evaluate_benchmark's main
    args_list = [
        "--benchmark", args.benchmark,
        "--dataset", str(dataset_path),
        "--preextracted-dir", str(preextracted_root),
        "--output", str(output_path),
        "--method", args.method,
        "--llm", args.llm,
        "--k", str(args.k),
    ]
    if args.limit is not None:
        args_list.extend(["--limit", str(args.limit)])
    if args.split:
        args_list.extend(["--split", args.split])
    if args.model:
        args_list.extend(["--model", args.model])
    if args.api_key:
        args_list.extend(["--api-key", args.api_key])
    if args.url:
        args_list.extend(["--url", args.url])
    if args.note_identity_version:
        args_list.extend(["--note-identity-version", args.note_identity_version])

    # Run the unified main
    unified_main(args_list)


if __name__ == "__main__":
    main()
