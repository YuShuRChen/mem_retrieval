#!/usr/bin/env python3
"""Publish completed evaluation runs to a dedicated Hugging Face branch.

The publisher uses Git plumbing and never checks out or changes the dataset
repository's working branch.  Each published run is immutable by default and
records the exact corpus and source-code revisions used to produce it.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import tempfile
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_REPO = ROOT / "data/four_pass_ingestion"
DEFAULT_BRANCH = "evaluation-results"
SCHEMA_VERSION = "taggraph_evaluation_publication_v1"
MAX_FILE_BYTES = 50 * 1024 * 1024

BRANCH_README = """---
pretty_name: TagGraph evaluation results
---

# TagGraph evaluation results

This branch stores retrieval and downstream question-answering results derived
from the four-pass corpora published on the repository's `main` branch.

The ingestion-only `artifacts` branch is separate. Every published evaluation
directory contains a `publication.json` manifest with the exact `main` corpus
revision, source-code revision, content digest, and file inventory.

Published runs are immutable by default. The root `evaluation-index.json`
lists the available runs. API credentials and request headers are never
published.
"""

_BRANCH_RE = re.compile(r"^[A-Za-z0-9._/-]+$")
_SECRET_TEXT_PATTERNS = (
    # Require a token boundary so ordinary benchmark slugs such as
    # ``desk-accessories-...`` do not look like keys merely because they
    # contain the substring ``sk-``.
    re.compile(rb"(?<![A-Za-z0-9_])sk-proj-[A-Za-z0-9_-]{20,}"),
    re.compile(rb"(?<![A-Za-z0-9_])sk-[A-Za-z0-9_-]{32,}"),
    re.compile(rb"(?:OPENAI_API_KEY|HF_TOKEN|HUGGING_FACE_HUB_TOKEN)\s*="),
)
_TEXT_SUFFIXES = {
    ".csv",
    ".json",
    ".jsonl",
    ".md",
    ".txt",
    ".yaml",
    ".yml",
    ".svg",
}
_BLOCKED_NAMES = {".env", ".env.local", ".env.production", ".env.development"}
_BLOCKED_SUFFIXES = {".key", ".pem", ".p12", ".pfx"}


def _run(
    command: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    data: bytes | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        command,
        cwd=cwd,
        env=env,
        input=data,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=check,
    )


def _git(repo: Path, *args: str, **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
    return _run(["git", "-C", str(repo), *args], **kwargs)


def _git_text(repo: Path, *args: str, **kwargs: Any) -> str:
    return _git(repo, *args, **kwargs).stdout.decode("utf-8").strip()


def safe_destination(value: str) -> str:
    raw = value.strip()
    path = PurePosixPath(raw)
    if (
        not raw
        or raw.endswith("/")
        or path.is_absolute()
        or any(part in {"", ".", "..", ".git"} for part in path.parts)
    ):
        raise ValueError(f"Unsafe publication destination: {value!r}")
    return path.as_posix()


def validate_branch(value: str) -> str:
    if (
        not value
        or not _BRANCH_RE.fullmatch(value)
        or value.startswith("-")
        or value.endswith("/")
        or ".." in value
        or "//" in value
    ):
        raise ValueError(f"Unsafe branch name: {value!r}")
    return value


def _is_publishable(path: Path) -> bool:
    return not any(
        part in {"__pycache__", ".pytest_cache", ".cache"}
        for part in path.parts
    ) and path.name not in {".DS_Store"} and not path.name.endswith(".tmp")


def collect_bundle_files(source: Path) -> list[Path]:
    if not source.is_dir():
        raise ValueError(f"Evaluation result directory does not exist: {source}")
    run_manifest = source / "run.json"
    if not run_manifest.is_file():
        raise ValueError(
            f"Completed evaluation directory must contain run.json: {source}"
        )

    files: list[Path] = []
    for path in sorted(source.rglob("*")):
        if not path.is_file() or not _is_publishable(path.relative_to(source)):
            continue
        if path.is_symlink():
            raise ValueError(f"Refusing to publish symlink: {path}")
        if path.name in _BLOCKED_NAMES or path.suffix.lower() in _BLOCKED_SUFFIXES:
            raise ValueError(f"Refusing to publish credential-like file: {path}")
        size = path.stat().st_size
        if size > MAX_FILE_BYTES:
            raise ValueError(
                f"File exceeds {MAX_FILE_BYTES} byte publication limit: {path}"
            )
        if path.suffix.lower() in _TEXT_SUFFIXES:
            data = path.read_bytes()
            if any(pattern.search(data) for pattern in _SECRET_TEXT_PATTERNS):
                raise ValueError(f"Possible plaintext credential found in {path}")
        files.append(path)
    if not files:
        raise ValueError(f"No publishable files found in {source}")
    return files


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bundle_inventory(source: Path, files: Iterable[Path]) -> tuple[list[dict[str, Any]], str, int]:
    records: list[dict[str, Any]] = []
    combined = hashlib.sha256()
    total_bytes = 0
    for path in files:
        relative = path.relative_to(source).as_posix()
        digest = sha256_file(path)
        size = path.stat().st_size
        records.append({"path": relative, "sha256": digest, "bytes": size})
        encoded = relative.encode("utf-8")
        combined.update(len(encoded).to_bytes(4, "big"))
        combined.update(encoded)
        combined.update(bytes.fromhex(digest))
        combined.update(size.to_bytes(8, "big"))
        total_bytes += size
    return records, combined.hexdigest(), total_bytes


def _remote_tip(repo: Path, branch: str) -> str | None:
    output = _git_text(repo, "ls-remote", "--heads", "origin", f"refs/heads/{branch}")
    return output.split()[0] if output else None


def _ensure_commit(repo: Path, branch: str, commit: str) -> None:
    exists = _git(repo, "cat-file", "-e", f"{commit}^{{commit}}", check=False)
    if exists.returncode == 0:
        return
    _git(
        repo,
        "fetch",
        "--depth=1",
        "--no-tags",
        "--filter=blob:none",
        "origin",
        f"+refs/heads/{branch}:refs/remotes/origin/{branch}",
    )


def _blob(repo: Path, data: bytes) -> str:
    return _git_text(repo, "hash-object", "-w", "--stdin", data=data)


def _index_add(repo: Path, index_env: dict[str, str], path: str, data: bytes) -> None:
    oid = _blob(repo, data)
    _git(
        repo,
        "update-index",
        "--add",
        "--cacheinfo",
        "100644",
        oid,
        path,
        env=index_env,
    )


def _read_json_at(repo: Path, commit: str | None, path: str, default: Any) -> Any:
    if commit is None:
        return default
    result = _git(repo, "show", f"{commit}:{path}", check=False)
    if result.returncode != 0:
        return default
    return json.loads(result.stdout.decode("utf-8"))


def _branch_tree(
    repo: Path,
    *,
    parent: str | None,
    additions: dict[str, bytes],
    removals: Iterable[str] = (),
) -> str:
    with tempfile.TemporaryDirectory(prefix="evaluation-publication-index-") as temp:
        index_env = dict(os.environ, GIT_INDEX_FILE=str(Path(temp) / "index"))
        if parent:
            _git(repo, "read-tree", parent, env=index_env)
        else:
            _git(repo, "read-tree", "--empty", env=index_env)
        for path in removals:
            _git(
                repo,
                "update-index",
                "--force-remove",
                "--",
                path,
                env=index_env,
                check=False,
            )
        for path, data in additions.items():
            _index_add(repo, index_env, path, data)
        return _git_text(repo, "write-tree", env=index_env)


def _commit_and_push(
    repo: Path,
    *,
    branch: str,
    tree: str,
    parent: str | None,
    message: str,
    dry_run: bool,
) -> str:
    arguments = ["commit-tree", tree]
    if parent:
        arguments.extend(["-p", parent])
    commit = _git_text(repo, *arguments, data=(message.rstrip() + "\n").encode())
    _git(repo, "update-ref", f"refs/evaluation-publication/{branch}", commit)
    if dry_run:
        return commit
    _git(repo, "push", "origin", f"{commit}:refs/heads/{branch}")
    if _remote_tip(repo, branch) != commit:
        raise RuntimeError(f"Remote verification failed for {branch}")
    return commit


def initialize_branch(repo: Path, branch: str, *, dry_run: bool = False) -> str:
    branch = validate_branch(branch)
    parent = _remote_tip(repo, branch)
    if parent:
        return parent
    additions = {
        "README.md": BRANCH_README.encode("utf-8"),
        "evaluation-index.json": (
            json.dumps(
                {"schema_version": SCHEMA_VERSION, "runs": []},
                indent=2,
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8"),
    }
    tree = _branch_tree(repo, parent=None, additions=additions)
    return _commit_and_push(
        repo,
        branch=branch,
        tree=tree,
        parent=None,
        message="Initialize evaluation results publication",
        dry_run=dry_run,
    )


def _code_identity(code_repo: Path, *, allow_dirty: bool) -> dict[str, Any]:
    revision = _git_text(code_repo, "rev-parse", "HEAD")
    dirty = bool(_git_text(code_repo, "status", "--porcelain"))
    if dirty and not allow_dirty:
        raise ValueError(
            "Source repository has uncommitted changes; commit the evaluated code "
            "or pass --allow-dirty-code for a non-final publication."
        )
    remote = _git(code_repo, "remote", "get-url", "origin", check=False)
    return {
        "revision": revision,
        "dirty": dirty,
        "repository": remote.stdout.decode("utf-8").strip() or None,
    }


def _corpus_identity(repo: Path, *, branch: str) -> dict[str, Any]:
    revision = _git_text(repo, "rev-parse", "HEAD")
    tracked_dirty = bool(
        _git_text(repo, "status", "--porcelain", "--untracked-files=no")
    )
    if tracked_dirty:
        raise ValueError(
            "Dataset checkout has tracked changes, so its commit does not exactly "
            "identify the evaluated corpus."
        )
    remote_revision = _remote_tip(repo, branch)
    if not remote_revision:
        raise ValueError(f"Corpus branch does not exist: {branch}")
    return {
        "repository": _git_text(repo, "remote", "get-url", "origin"),
        "branch": branch,
        "revision": revision,
        "branch_tip_at_publication": remote_revision,
    }


def publish_run(
    *,
    repo: Path,
    branch: str,
    source: Path,
    destination: str,
    code_repo: Path = ROOT,
    corpus_branch: str = "main",
    replace: bool = False,
    allow_dirty_code: bool = False,
    dry_run: bool = False,
) -> tuple[str, dict[str, Any]]:
    branch = validate_branch(branch)
    destination = safe_destination(destination)
    files = collect_bundle_files(source)
    inventory, content_sha256, total_bytes = bundle_inventory(source, files)
    corpus = _corpus_identity(repo, branch=corpus_branch)
    corpus_revision = corpus["revision"]
    code = _code_identity(code_repo, allow_dirty=allow_dirty_code)
    created_at = datetime.now(timezone.utc).isoformat()

    parent = _remote_tip(repo, branch)
    if parent is None:
        parent = initialize_branch(repo, branch, dry_run=dry_run)
        if dry_run:
            raise ValueError(
                "Dry-run initialized only a local commit; initialize the remote "
                "branch before dry-running a publication."
            )
    _ensure_commit(repo, branch, parent)
    existing = _git_text(repo, "ls-tree", "-r", "--name-only", parent, "--", destination)
    existing_paths = [line for line in existing.splitlines() if line]
    if existing_paths and not replace:
        raise ValueError(
            f"Destination already exists on {branch}; published runs are immutable: "
            f"{destination}"
        )

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_at": created_at,
        "destination": destination,
        "corpus": corpus,
        "code": code,
        "bundle": {
            "content_sha256": content_sha256,
            "file_count": len(inventory),
            "bytes": total_bytes,
            "files": inventory,
        },
    }

    additions: dict[str, bytes] = {
        f"{destination}/{path.relative_to(source).as_posix()}": path.read_bytes()
        for path in files
    }
    additions[f"{destination}/publication.json"] = (
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")

    index = _read_json_at(
        repo,
        parent,
        "evaluation-index.json",
        {"schema_version": SCHEMA_VERSION, "runs": []},
    )
    runs = [row for row in index.get("runs", []) if row.get("destination") != destination]
    runs.append(
        {
            "destination": destination,
            "created_at": created_at,
            "corpus_revision": corpus_revision,
            "code_revision": code["revision"],
            "content_sha256": content_sha256,
            "file_count": len(inventory),
            "bytes": total_bytes,
        }
    )
    runs.sort(key=lambda row: str(row["destination"]))
    index = {"schema_version": SCHEMA_VERSION, "runs": runs}
    additions["evaluation-index.json"] = (
        json.dumps(index, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")

    tree = _branch_tree(
        repo,
        parent=parent,
        additions=additions,
        removals=existing_paths,
    )
    commit = _commit_and_push(
        repo,
        branch=branch,
        tree=tree,
        parent=parent,
        message=f"Publish evaluation run {destination}",
        dry_run=dry_run,
    )
    return commit, manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-repo", type=Path, default=DEFAULT_DATASET_REPO)
    parser.add_argument("--branch", default=DEFAULT_BRANCH)
    parser.add_argument("--init-only", action="store_true")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--destination")
    parser.add_argument("--corpus-branch", default="main")
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--allow-dirty-code", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    repo = args.dataset_repo.resolve()
    if not (repo / ".git").exists():
        raise SystemExit(f"Not a dataset Git checkout: {repo}")
    if args.init_only:
        commit = initialize_branch(repo, args.branch, dry_run=args.dry_run)
        print(f"{args.branch}: {commit}")
        return 0
    if args.source is None or args.destination is None:
        raise SystemExit("--source and --destination are required unless --init-only is used")
    commit, manifest = publish_run(
        repo=repo,
        branch=args.branch,
        source=args.source.resolve(),
        destination=args.destination,
        corpus_branch=args.corpus_branch,
        replace=args.replace,
        allow_dirty_code=args.allow_dirty_code,
        dry_run=args.dry_run,
    )
    print(
        json.dumps(
            {
                "branch": args.branch,
                "commit": commit,
                "destination": manifest["destination"],
                "content_sha256": manifest["bundle"]["content_sha256"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
