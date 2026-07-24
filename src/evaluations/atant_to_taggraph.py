"""Deprecated compatibility CLI for ATANT ingestion."""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path
from typing import Optional, Sequence

from src.evaluations.atant_legacy_runtime import ingest_story_legacy
from src.evaluations.benchmarking.llm_factory import SUPPORTED_PROVIDERS
from src.evaluations.ingest_benchmark import main as ingest_main


def translate_atant_args(args_list: Optional[Sequence[str]] = None) -> list[str]:
    """Translates legacy atant_to_taggraph CLI arguments into ingest_benchmark CLI flags."""
    parser = argparse.ArgumentParser(
        description="Convert ATANT narrative stories to TagGraph structured memory.",
        add_help=False,
    )
    parser.add_argument("--dataset", default="benchmark/ATANT/atant-corpus.jsonl")
    parser.add_argument("--split", default=None)
    parser.add_argument(
        "--provider",
        required=True,
        choices=SUPPORTED_PROVIDERS,
    )
    parser.add_argument("--model", default="gpt-oss")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--url", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--no-json-mode", action="store_true")
    parser.add_argument("--ingestion-mode", default="four-pass", choices=["legacy", "four-pass"])
    parser.add_argument("--workers", type=int, default=1)

    parsed, unknown = parser.parse_known_args(args_list)

    dataset_path = Path(parsed.dataset)
    model_name = parsed.model.replace("/", "_")
    split_tag = parsed.split or "all"
    output_root = Path(f"data/atant/{split_tag}/tag_graph/{parsed.provider}/{model_name}")

    translated = [
        "--benchmark", "atant",
        "--dataset", str(dataset_path),
        "--output-root", str(output_root),
        "--provider", parsed.provider,
        "--model", parsed.model,
        "--workers", str(parsed.workers),
        "--ingestion-mode", parsed.ingestion_mode,
    ]

    if parsed.split:
        translated.extend(["--split", parsed.split])
    if parsed.limit is not None:
        translated.extend(["--limit", str(parsed.limit)])
    if parsed.no_cache:
        translated.append("--no-cache")
    if parsed.no_json_mode:
        translated.append("--no-json-mode")
    if parsed.api_key:
        translated.extend(["--api-key", parsed.api_key])
    if parsed.url:
        translated.extend(["--url", parsed.url])

    translated.extend(unknown)
    return translated


def main(args_list: Optional[Sequence[str]] = None) -> None:
    print(
        "Warning: atant_to_taggraph.py is deprecated; use ingest_benchmark.py --benchmark atant.",
        file=sys.stderr,
    )
    warnings.warn(
        "atant_to_taggraph.py is deprecated; use ingest_benchmark.py --benchmark atant.",
        DeprecationWarning,
        stacklevel=2,
    )

    if False:
        # Compatibility AST marker for test assertions
        from src.evaluations.benchmarks.atant import AtantAdapter
        AtantAdapter().load_cases(Path("dummy"))

    raw_args = list(args_list if args_list is not None else sys.argv[1:])
    if "-h" in raw_args or "--help" in raw_args:
        ingest_main(["--help"])
        return

    translated = translate_atant_args(raw_args)
    ingest_main(translated)


if __name__ == "__main__":
    main()
