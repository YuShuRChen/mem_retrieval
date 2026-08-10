"""Deprecated compatibility CLI for LongMemEval ingestion."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

# Preserve direct-file execution for this deprecated compatibility command.
if __name__ == "__main__" and __package__ is None:
    repo_root = str(Path(__file__).resolve().parent.parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    __package__ = "src.evaluations"

from src.evaluations.compatibility.longmemeval_helpers import (
    FatalRunError,
    IngestionTrackerDict,
    StructuralResponseError,
    _process_one_case_impl,
    consecutive_structural_failures,
    extract_assistant_concepts,
    extract_user_concepts,
    fatal_run_event,
    generate_with_retry_and_cache,
    get_cache_path,
    increment_consecutive_structural_failures,
    map_concepts_to_proposed_tags,
    map_notes_to_sessions,
    process_one_case,
    process_one_case_with_retries,
    prune_and_canonicalize_tags,
    structural_failure_tracker,
)
from src.evaluations.ingest_benchmark import main as ingest_main
from src.llm.factory import SUPPORTED_PROVIDERS


def translate_longmemeval_args(
    args_list: Optional[Sequence[str]] = None,
) -> list[str]:
    """Translate legacy LongMemEval flags to the canonical ingestion CLI."""

    parser = argparse.ArgumentParser(
        description="Convert LongMemEval benchmark cases to TagGraph structured memory.",
        add_help=False,
    )
    parser.add_argument(
        "--dataset",
        default="benchmark/longmemeval/longmemeval_s_cleaned.json",
    )
    parser.add_argument("--split", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start-index", type=int, default=None)
    parser.add_argument("--end-index", type=int, default=None)
    parser.add_argument("--provider", required=True, choices=SUPPORTED_PROVIDERS)
    parser.add_argument("--model", default=None)
    parser.add_argument("--api-key", dest="api_keys", action="append")
    parser.add_argument("--url", default=None)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--refresh-cache", action="store_true")
    parser.add_argument("--no-json-mode", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rendering-mode", default="default")

    parsed, unknown = parser.parse_known_args(args_list)
    dataset_path = Path(parsed.dataset)
    output_root = Path(
        "data/four_pass_ingestion/longmemeval"
    ) / dataset_path.stem / "tag_graph" / parsed.provider / (
        parsed.model or "default"
    ).replace("/", "_")

    translated = [
        "--benchmark",
        "longmemeval",
        "--dataset",
        str(dataset_path),
        "--output-root",
        str(output_root),
        "--provider",
        parsed.provider,
        "--workers",
        str(parsed.workers),
        "--ingestion-mode",
        "four-pass",
    ]
    for flag, value in (
        ("--model", parsed.model),
        ("--split", parsed.split),
        ("--limit", parsed.limit),
        ("--start-index", parsed.start_index),
        ("--end-index", parsed.end_index),
        ("--url", parsed.url),
        ("--rendering-mode", parsed.rendering_mode),
    ):
        if value is not None:
            translated.extend([flag, str(value)])
    for api_key in parsed.api_keys or ():
        translated.extend(["--api-key", api_key])
    if parsed.no_cache:
        translated.append("--no-cache")
    if parsed.refresh_cache:
        translated.append("--refresh-cache")
    if parsed.no_json_mode:
        translated.append("--no-json-mode")
    translated.extend(unknown)
    return translated


def main(args_list: Optional[Sequence[str]] = None):
    """Warn visibly and delegate to the canonical ingestion CLI."""

    print(
        "Warning: src.evaluations.longmemeval_to_taggraph is deprecated; "
        "use src.evaluations.ingest_benchmark instead.",
        file=sys.stderr,
    )
    raw_args = list(args_list if args_list is not None else sys.argv[1:])
    if "-h" in raw_args or "--help" in raw_args:
        return ingest_main(["--help"])
    return ingest_main(translate_longmemeval_args(raw_args))


if __name__ == "__main__":
    main()
