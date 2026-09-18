#!/usr/bin/env python3
"""Prepare selected Git benchmark checkouts from the Nautilus run catalog."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path
from typing import Sequence

try:
    from .run_matrix import MatrixConfig, RunConfigError, load_run_config
except ImportError:  # Direct script execution.
    from run_matrix import MatrixConfig, RunConfigError, load_run_config


HERE = Path(__file__).resolve().parent
REPOSITORY_ROOT = HERE.parents[2]
COMMIT_RE = re.compile(r"^[0-9a-fA-F]{40}$")


class BenchmarkPreparationError(RuntimeError):
    """Raised when a selected benchmark cannot be prepared exactly."""


def _run_git(*arguments: str, cwd: Path | None = None) -> str:
    try:
        result = subprocess.run(
            ["git", *arguments],
            cwd=cwd,
            check=True,
            text=True,
            capture_output=True,
        )
    except subprocess.CalledProcessError as error:
        detail = (error.stderr or error.stdout or str(error)).strip()
        raise BenchmarkPreparationError(f"Git command failed: {detail}") from error
    except OSError as error:
        raise BenchmarkPreparationError(f"Could not execute Git: {error}") from error
    return result.stdout.strip()


def _download_huggingface_dataset(
    *,
    repository: str,
    revision: str,
    filename: str,
    checkout: Path,
) -> Path:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as error:
        raise BenchmarkPreparationError(
            "huggingface_hub is required for Hugging Face benchmark sources"
        ) from error

    try:
        downloaded = Path(
            hf_hub_download(
                repo_id=repository,
                repo_type="dataset",
                revision=revision,
                filename=filename,
                local_dir=checkout,
            )
        )
    except Exception as error:
        raise BenchmarkPreparationError(
            f"Hugging Face dataset download failed: {error}"
        ) from error
    if not downloaded.resolve().is_relative_to(checkout.resolve()):
        raise BenchmarkPreparationError(
            f"Downloaded dataset escapes its checkout: {downloaded}"
        )
    return downloaded


def prepare_selected_benchmarks(
    config: MatrixConfig,
    *,
    repository_root: Path = REPOSITORY_ROOT,
) -> None:
    """Fetch selected benchmark datasets at their exact pinned revisions."""

    if not isinstance(repository_root, Path):
        raise TypeError("repository_root must be a pathlib.Path")
    repository_root = repository_root.resolve()
    repository_root.mkdir(parents=True, exist_ok=True)
    for benchmark in config.selected_benchmarks:
        source = benchmark.source
        if not COMMIT_RE.fullmatch(source.revision):
            raise BenchmarkPreparationError(
                f"Selected benchmark {benchmark.name} must use a full 40-character "
                "source commit revision"
            )

        checkout = repository_root / source.checkout_path
        resolved_checkout = checkout.resolve()
        if not resolved_checkout.is_relative_to(repository_root):
            raise BenchmarkPreparationError(
                f"Benchmark checkout escapes the repository root: {checkout}"
            )
        if checkout.is_symlink():
            raise BenchmarkPreparationError(
                f"Benchmark checkout must not be a symbolic link: {checkout}"
            )
        if checkout.exists() and not checkout.is_dir():
            raise BenchmarkPreparationError(
                f"Benchmark checkout is not a directory: {checkout}"
            )
        if source.type == "huggingface":
            checkout.mkdir(parents=True, exist_ok=True)
            _download_huggingface_dataset(
                repository=source.repository,
                revision=source.revision,
                filename=benchmark.dataset_relative_path,
                checkout=checkout,
            )
            resolved_revision = source.revision
        else:
            if not (checkout / ".git").is_dir():
                if checkout.exists() and any(checkout.iterdir()):
                    raise BenchmarkPreparationError(
                        "Refusing to initialize non-empty benchmark directory: "
                        f"{checkout}"
                    )
                checkout.mkdir(parents=True, exist_ok=True)
                _run_git("init", cwd=checkout)
                _run_git("remote", "add", "origin", source.repository, cwd=checkout)

            try:
                origin = _run_git("remote", "get-url", "origin", cwd=checkout)
            except BenchmarkPreparationError as error:
                raise BenchmarkPreparationError(
                    f"Benchmark {benchmark.name} checkout has no origin remote"
                ) from error
            if origin.rstrip("/") != source.repository.rstrip("/"):
                raise BenchmarkPreparationError(
                    f"Benchmark {benchmark.name} has unexpected origin: {origin}"
                )

            _run_git(
                "fetch",
                "--depth",
                "1",
                "origin",
                source.revision,
                cwd=checkout,
            )
            _run_git("checkout", "--detach", "FETCH_HEAD", cwd=checkout)
            resolved_revision = _run_git("rev-parse", "HEAD", cwd=checkout)
            if resolved_revision.lower() != source.revision.lower():
                raise BenchmarkPreparationError(
                    f"Benchmark {benchmark.name} resolved to {resolved_revision}, "
                    f"not {source.revision}"
                )

        dataset = repository_root / benchmark.dataset
        if not dataset.resolve().is_relative_to(checkout.resolve()):
            raise BenchmarkPreparationError(
                f"Benchmark dataset escapes its checkout: {dataset}"
            )
        if not dataset.is_file():
            raise BenchmarkPreparationError(
                f"Selected benchmark dataset does not exist: {dataset}"
            )
        print(
            f"Prepared {benchmark.name} at {resolved_revision}: {dataset}",
            flush=True,
        )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = load_run_config(args.config)
        prepare_selected_benchmarks(config)
        return 0
    except (OSError, RunConfigError, BenchmarkPreparationError) as error:
        print(f"[BENCHMARK ERROR] {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
