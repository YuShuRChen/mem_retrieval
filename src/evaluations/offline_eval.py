"""Deprecated compatibility CLI for evaluate_benchmark."""

import argparse
import sys
import warnings
from pathlib import Path
from typing import Optional, Sequence

from src.evaluations.evaluate_benchmark import main as evaluate_main


def translate_offline_eval_args(args_list: Optional[Sequence[str]] = None) -> list[str]:
    """Translates legacy offline_eval CLI flags into evaluate_benchmark CLI flags."""
    parser = argparse.ArgumentParser(description="Offline evaluation compatibility CLI.", add_help=False)
    parser.add_argument("--benchmark", default="longmemeval")
    parser.add_argument("--dataset", default="benchmark/longmemeval/longmemeval_s_cleaned.json")
    parser.add_argument(
        "--preextracted-dir",
        default="data/longmemeval/longmemeval_s_cleaned/tag_graph/gemini/gemini-3.5-flash",
    )
    parser.add_argument("--output", default="src/evaluations/results/offline_eval.csv")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--llm", default="dummy")
    parser.add_argument("--model", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--url", default=None)
    parser.add_argument("--method", default="tag_graph_tfidf")
    parser.add_argument("--note-identity-version", default=None)

    parsed, unknown = parser.parse_known_args(args_list)

    dataset_path = Path(parsed.dataset)
    preextracted_root = Path(parsed.preextracted_dir)
    output_path = Path(parsed.output)

    if parsed.output == "src/evaluations/results/offline_eval.csv":
        model_name = preextracted_root.name
        if model_name:
            output_path = output_path.parent / f"offline_eval_{parsed.method}_{model_name}.csv"

    translated = [
        "--benchmark", parsed.benchmark,
        "--dataset", str(dataset_path),
        "--preextracted-dir", str(preextracted_root),
        "--output", str(output_path),
        "--method", parsed.method,
        "--llm", parsed.llm,
        "--k", str(parsed.k),
    ]

    if parsed.limit is not None:
        translated.extend(["--limit", str(parsed.limit)])
    if parsed.split:
        translated.extend(["--split", parsed.split])
    if parsed.model:
        translated.extend(["--model", parsed.model])
    if parsed.api_key:
        translated.extend(["--api-key", parsed.api_key])
    if parsed.url:
        translated.extend(["--url", parsed.url])
    if parsed.note_identity_version:
        translated.extend(["--note-identity-version", parsed.note_identity_version])

    translated.extend(unknown)
    return translated


def main(args_list: Optional[Sequence[str]] = None) -> None:
    print(
        "Warning: offline_eval.py is deprecated; use evaluate_benchmark.py.",
        file=sys.stderr,
    )
    warnings.warn(
        "offline_eval.py is deprecated; use evaluate_benchmark.py.",
        DeprecationWarning,
        stacklevel=2,
    )
    raw_args = list(args_list if args_list is not None else sys.argv[1:])
    if "-h" in raw_args or "--help" in raw_args:
        evaluate_main(["--help"])
        return

    translated = translate_offline_eval_args(raw_args)
    evaluate_main(translated)


if __name__ == "__main__":
    main()
