"""Download and verify the frozen data used by the TagGraph retrieval study."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import sys
import urllib.request
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPEC = ROOT / "reproducibility/taggraph_retrieval_v1.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def corpus_content_digest(root: Path) -> tuple[str, int, int]:
    """Hash paths and bytes for published notes and ingestion manifests."""
    files = sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and (path.suffix == ".md" or path.name == "ingestion_manifest.json")
    )
    digest = hashlib.sha256()
    total_bytes = 0
    for path in files:
        relative = path.relative_to(root).as_posix().encode()
        data = path.read_bytes()
        digest.update(struct.pack(">I", len(relative)))
        digest.update(relative)
        digest.update(struct.pack(">Q", len(data)))
        digest.update(data)
        total_bytes += len(data)
    return digest.hexdigest(), len(files), total_bytes


def load_spec(path: Path = DEFAULT_SPEC) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _download_hf_file(
    *, repo_id: str, revision: str, filename: str, repo_type: str = "dataset"
) -> Path:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is unavailable; run `uv sync --extra semantic-ranking`"
        ) from exc
    return Path(
        hf_hub_download(
            repo_id=repo_id,
            repo_type=repo_type,
            revision=revision,
            filename=filename,
        )
    )


def download_benchmarks(spec: dict[str, Any]) -> None:
    benchmarks = spec["benchmarks"]

    atant = benchmarks["atant"]
    atant_root = ROOT / "benchmark/ATANT"
    atant_data = atant_root / "data"
    atant_data.mkdir(parents=True, exist_ok=True)
    parts: list[bytes] = []
    for filename in atant["source_files"]:
        cached = _download_hf_file(
            repo_id=atant["repo_id"],
            revision=atant["revision"],
            filename=filename,
        )
        destination = atant_root / filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cached, destination)
        parts.append(destination.read_bytes())
    (ROOT / atant["path"]).write_bytes(b"".join(parts))

    locomo = benchmarks["locomo"]
    destination = ROOT / locomo["path"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    url = (
        f"https://raw.githubusercontent.com/snap-research/locomo/"
        f"{locomo['revision']}/{locomo['source_file']}"
    )
    with urllib.request.urlopen(url) as response, destination.open("wb") as handle:
        shutil.copyfileobj(response, handle)

    longmemeval = benchmarks["longmemeval"]
    for item in (longmemeval["oracle"], longmemeval["s_cleaned"]):
        cached = _download_hf_file(
            repo_id=longmemeval["repo_id"],
            revision=longmemeval["revision"],
            filename=item["source_file"],
        )
        destination = ROOT / item["path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cached, destination)


def download_corpus(spec: dict[str, Any]) -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is unavailable; run `uv sync --extra semantic-ranking`"
        ) from exc
    corpus = spec["corpus"]
    patterns: list[str] = []
    for item in corpus["conditions"].values():
        root = item["path"]
        patterns.extend((f"{root}/**/*.md", f"{root}/**/ingestion_manifest.json"))
    snapshot_download(
        repo_id=corpus["repo_id"],
        repo_type="dataset",
        revision=corpus["revision"],
        local_dir=ROOT / "data/four_pass_ingestion",
        allow_patterns=patterns,
    )


def download_model(spec: dict[str, Any]) -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is unavailable; run `uv sync --extra semantic-ranking`"
        ) from exc
    model = spec["model"]
    snapshot_download(
        repo_id=model["repo_id"],
        repo_type="model",
        revision=model["revision"],
        cache_dir=ROOT / model["cache_dir"],
    )
    # The experiment opens the model by repository name in offline mode, which
    # resolves through refs/main. Pin that ref to the downloaded paper commit.
    reference = (
        ROOT
        / model["cache_dir"]
        / f"models--{model['repo_id'].replace('/', '--')}"
        / "refs/main"
    )
    reference.parent.mkdir(parents=True, exist_ok=True)
    reference.write_text(model["revision"] + "\n", encoding="utf-8")


def _note_count(case_dir: Path) -> int:
    return sum(
        1
        for path in case_dir.glob("*.md")
        if path.name != "ontology.md"
        and not path.name.lower().startswith("readme")
    )


def s_cleaned_completion(
    dataset_path: Path, corpus_root: Path
) -> tuple[list[str], list[dict[str, int | str]]]:
    from src.benchmarks.bootstrap import get_builtin_adapter, register_builtin_adapters
    from src.evaluations.evaluation.runtime import resolve_case_directory

    register_builtin_adapters()
    adapter = get_builtin_adapter("longmemeval")
    complete: list[str] = []
    incomplete: list[dict[str, int | str]] = []
    for case in adapter.load_cases(dataset_path):
        case_dir = resolve_case_directory(corpus_root, case, adapter)
        found = _note_count(case_dir) if case_dir.is_dir() else 0
        expected = len(case.interactions)
        if found == expected:
            complete.append(case.case_id)
        else:
            incomplete.append(
                {"case_id": case.case_id, "notes": found, "interactions": expected}
            )
    return sorted(complete), sorted(incomplete, key=lambda row: str(row["case_id"]))


def verify(spec: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    benchmark_files: list[dict[str, Any]] = [
        spec["benchmarks"]["atant"],
        spec["benchmarks"]["locomo"],
        spec["benchmarks"]["longmemeval"]["oracle"],
        spec["benchmarks"]["longmemeval"]["s_cleaned"],
    ]
    for item in benchmark_files:
        path = ROOT / item["path"]
        if not path.is_file():
            errors.append(f"missing benchmark file: {path}")
        elif sha256_file(path) != item["sha256"]:
            errors.append(f"benchmark hash mismatch: {path}")

    for name, item in spec["corpus"]["conditions"].items():
        root = ROOT / "data/four_pass_ingestion" / item["path"]
        if not root.is_dir():
            errors.append(f"missing {name} corpus: {root}")
            continue
        digest, count, size = corpus_content_digest(root)
        if digest != item["content_sha256"]:
            errors.append(f"{name} corpus content hash mismatch: {digest}")
        if count != item["file_count"]:
            errors.append(f"{name} corpus file count is {count}, expected {item['file_count']}")
        if size != item["content_bytes"]:
            errors.append(f"{name} corpus byte count is {size}, expected {item['content_bytes']}")

    model = spec["model"]
    model_root = (
        ROOT
        / model["cache_dir"]
        / f"models--{model['repo_id'].replace('/', '--')}"
        / "snapshots"
        / model["revision"]
    )
    if not model_root.is_dir():
        errors.append(f"missing embedding model snapshot: {model_root}")
    model_ref = model_root.parents[1] / "refs/main"
    if not model_ref.is_file() or model_ref.read_text(encoding="utf-8").strip() != model["revision"]:
        errors.append(f"embedding model refs/main is not pinned to {model['revision']}")

    cleaned = spec["benchmarks"]["longmemeval"]["s_cleaned"]
    dataset_path = ROOT / cleaned["path"]
    for ingestion_model, expected in spec["completion"]["longmemeval_s_cleaned"].items():
        cleaned_corpus = next(
            item
            for item in spec["corpus"]["conditions"].values()
            if item["benchmark"] == "longmemeval_s_cleaned"
            and item["ingestion_model"] == ingestion_model
        )
        corpus_root = ROOT / "data/four_pass_ingestion" / cleaned_corpus["path"]
        if dataset_path.is_file() and corpus_root.is_dir():
            complete, incomplete = s_cleaned_completion(dataset_path, corpus_root)
            if complete != expected["complete_case_ids"]:
                errors.append(
                    f"{ingestion_model} S-cleaned complete case set differs: "
                    f"{len(complete)} found, "
                    f"{len(expected['complete_case_ids'])} expected"
                )
            if incomplete != expected["incomplete_cases"]:
                errors.append(
                    f"{ingestion_model} S-cleaned incomplete case accounting differs"
                )
    return errors


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    parser.add_argument("--download-benchmarks", action="store_true")
    parser.add_argument("--download-corpus", action="store_true")
    parser.add_argument("--download-model", action="store_true")
    parser.add_argument("--download-all", action="store_true")
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    spec = load_spec(args.spec)
    try:
        if args.download_all or args.download_benchmarks:
            download_benchmarks(spec)
        if args.download_all or args.download_corpus:
            download_corpus(spec)
        if args.download_all or args.download_model:
            download_model(spec)
        errors = verify(spec)
    except (OSError, RuntimeError) as exc:
        print(f"data preparation failed: {exc}", file=sys.stderr)
        return 2
    if errors:
        print("retrieval paper data verification failed:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        print("Run again with --download-all to fetch the pinned inputs.", file=sys.stderr)
        return 1
    print(
        "Verified benchmark files, eight model-specific corpora, both "
        "S-cleaned completion sets, and the embedding model."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
