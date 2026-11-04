"""Compact TagGraph ingestion state into publishable resume and cold bundles."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tarfile
import tempfile
from typing import Iterable, Mapping


RETENTION_POLICY_VERSION = "tiered_ingestion_artifacts_v1"
RESUME_DIRECTORY = ".resume"
RESUME_ARCHIVE = "state.tar.gz"
COLD_DIRECTORY = ".archive"
COLD_ARCHIVE = "completed-cache-and-log.tar.gz"
COMPLETION_MARKER = ".ingestion_complete.json"

_CACHE_NAME = re.compile(r"^[0-9a-f]{40}\.json$")
_MANAGED_IGNORE_BEGIN = "# BEGIN managed ingestion artifact retention"
_MANAGED_IGNORE_END = "# END managed ingestion artifact retention"
_MANAGED_IGNORE = "\n".join(
    (
        _MANAGED_IGNORE_BEGIN,
        "**/.ingestion_audit/",
        "**/_diagnostics/",
        "**/ingestion.log",
        "**/*.failed-*.txt",
        "**/????????????????????????????????????????.json",
        _MANAGED_IGNORE_END,
    )
)


def _safe_relative_path(path: str) -> str:
    normalized = PurePosixPath(path)
    if (
        not path
        or normalized.is_absolute()
        or any(part in {"", ".", "..", ".git"} for part in normalized.parts)
    ):
        raise ValueError(f"Unsafe ingestion archive member: {path!r}")
    return normalized.as_posix()


def _cache_files(case_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in case_dir.iterdir()
        if path.is_file() and _CACHE_NAME.fullmatch(path.name)
    )


def _audit_files(case_dir: Path) -> list[Path]:
    root = case_dir / ".ingestion_audit"
    if not root.is_dir():
        return []
    return sorted(path for path in root.rglob("*") if path.is_file())


def _case_directories(root: Path) -> Iterable[Path]:
    """Find case roots without descending into their large artifact subtrees."""

    root = Path(root)
    for current, directories, files in os.walk(root):
        directories[:] = [
            name
            for name in directories
            if name not in {".git", "_diagnostics", ".ingestion_audit"}
        ]
        if "ingestion_manifest.json" not in files:
            continue
        yield Path(current)
        directories.clear()


def _tar_bytes(case_dir: Path, files: Iterable[Path]) -> bytes:
    output = io.BytesIO()
    with gzip.GzipFile(fileobj=output, mode="wb", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w") as archive:
            for path in sorted(set(files)):
                relative = _safe_relative_path(path.relative_to(case_dir).as_posix())
                stat = path.stat()
                info = tarfile.TarInfo(relative)
                info.size = stat.st_size
                info.mode = stat.st_mode & 0o777
                info.mtime = 0
                info.uid = 0
                info.gid = 0
                info.uname = ""
                info.gname = ""
                with path.open("rb") as stream:
                    archive.addfile(info, stream)
    return output.getvalue()


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _write_json_atomic(path: Path, payload: Mapping[str, object]) -> None:
    _write_atomic(
        path,
        (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )


def bundle_resume_state(case_dir: Path, *, completed: bool | None = None) -> Path:
    """Write one deterministic bundle containing only state needed to resume."""

    case_dir = Path(case_dir)
    marker = case_dir / COMPLETION_MARKER
    if completed is None:
        completed = marker.is_file()
    files = _audit_files(case_dir)
    if not completed:
        files.extend(_cache_files(case_dir))
    if marker.is_file():
        files.append(marker)
    destination = case_dir / RESUME_DIRECTORY / RESUME_ARCHIVE
    _write_atomic(destination, _tar_bytes(case_dir, files))
    return destination


def compact_completed_case(
    case_dir: Path,
    *,
    case_id: str,
    summary: Mapping[str, object] | None = None,
) -> Mapping[str, object]:
    """Cold-pack successful caches/logs and remove superseded retry debris."""

    case_dir = Path(case_dir)
    marker = case_dir / COMPLETION_MARKER
    cold_path = case_dir / COLD_DIRECTORY / COLD_ARCHIVE
    caches = _cache_files(case_dir)
    log_path = case_dir / "ingestion.log"
    if marker.is_file() and cold_path.is_file():
        # A resumed completed case creates a short "all skipped" log. Preserve
        # the original cold archive and remove only this redundant replay data.
        for path in caches:
            path.unlink(missing_ok=True)
        log_path.unlink(missing_ok=True)
        shutil.rmtree(case_dir / "_diagnostics", ignore_errors=True)
        for failed in case_dir.glob("*.failed-*.txt"):
            failed.unlink(missing_ok=True)
        bundle_resume_state(case_dir, completed=True)
        return json.loads(marker.read_text(encoding="utf-8"))

    cold_files = list(caches)
    if log_path.is_file():
        cold_files.append(log_path)

    if cold_files:
        _write_atomic(cold_path, _tar_bytes(case_dir, cold_files))
    elif not cold_path.is_file():
        _write_atomic(cold_path, _tar_bytes(case_dir, ()))

    payload: dict[str, object] = {
        "schema_version": 1,
        "retention_policy_version": RETENTION_POLICY_VERSION,
        "status": "completed",
        "case_id": case_id,
        "cold_archive": str(cold_path.relative_to(case_dir)),
        "cold_archive_sha256": hashlib.sha256(cold_path.read_bytes()).hexdigest(),
        "prompt_cache_files": len(caches),
        "final_log_included": log_path in cold_files,
    }
    if summary:
        payload["summary"] = dict(summary)
    _write_json_atomic(marker, payload)
    bundle_resume_state(case_dir, completed=True)

    for path in caches:
        path.unlink(missing_ok=True)
    log_path.unlink(missing_ok=True)
    shutil.rmtree(case_dir / "_diagnostics", ignore_errors=True)
    for failed in case_dir.glob("*.failed-*.txt"):
        failed.unlink(missing_ok=True)
    return payload


def hydrate_resume_bundles(root: Path) -> int:
    """Restore functional resume files, never cold archives, into a checkout."""

    restored = 0
    for case_dir in _case_directories(root):
        bundle = case_dir / RESUME_DIRECTORY / RESUME_ARCHIVE
        if not bundle.is_file():
            continue
        with tarfile.open(bundle, mode="r:gz") as archive:
            for member in archive.getmembers():
                name = _safe_relative_path(member.name)
                if not member.isfile():
                    raise ValueError(f"Unsupported resume archive member: {member.name!r}")
                target = case_dir / name
                resolved = target.resolve()
                if case_dir.resolve() not in resolved.parents:
                    raise ValueError(f"Resume archive escapes case directory: {member.name!r}")
                source = archive.extractfile(member)
                if source is None:
                    raise ValueError(f"Unreadable resume archive member: {member.name!r}")
                data = source.read()
                if target.exists() and target.read_bytes() != data:
                    raise ValueError(f"Refusing to overwrite changed resume file: {target}")
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    _write_atomic(target, data)
                restored += 1
    return restored


def install_managed_gitignore(repo: Path) -> Path:
    target = Path(repo) / ".gitignore"
    existing = target.read_text(encoding="utf-8") if target.exists() else ""
    if _MANAGED_IGNORE_BEGIN in existing:
        before, remainder = existing.split(_MANAGED_IGNORE_BEGIN, 1)
        if _MANAGED_IGNORE_END not in remainder:
            raise ValueError("Malformed managed ingestion artifact ignore block")
        _old, after = remainder.split(_MANAGED_IGNORE_END, 1)
        existing = before.rstrip("\n") + after
    content = existing.rstrip("\n")
    if content:
        content += "\n\n"
    content += _MANAGED_IGNORE + "\n"
    target.write_text(content, encoding="utf-8")
    return target


def bundle_existing_state(repo: Path) -> int:
    """Bundle existing cases conservatively without assuming old runs are complete."""

    repo = Path(repo)
    install_managed_gitignore(repo)
    count = 0
    for case_dir in _case_directories(repo):
        if (
            (case_dir / COMPLETION_MARKER).is_file()
            and (case_dir / RESUME_DIRECTORY / RESUME_ARCHIVE).is_file()
        ):
            count += 1
            continue
        bundle_resume_state(case_dir, completed=(case_dir / COMPLETION_MARKER).is_file())
        count += 1
        if count % 100 == 0:
            print(f"Bundled resume state for {count} cases", file=sys.stderr, flush=True)
    return count


def bundle_dirty_state(repo: Path, snapshot: Path) -> int:
    payload = json.loads(Path(snapshot).read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or not isinstance(payload.get("entries"), list):
        raise ValueError("Invalid dirty-path snapshot")
    count = 0
    for entry in payload["entries"]:
        relative = _safe_relative_path(str(entry.get("path", "")))
        case_dir = Path(repo) / relative
        if case_dir.is_dir():
            if not (
                (case_dir / COMPLETION_MARKER).is_file()
                and (case_dir / RESUME_DIRECTORY / RESUME_ARCHIVE).is_file()
            ):
                bundle_resume_state(case_dir)
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    all_parser = subparsers.add_parser("bundle-all")
    all_parser.add_argument("--repo", type=Path, required=True)
    dirty_parser = subparsers.add_parser("bundle-dirty")
    dirty_parser.add_argument("--repo", type=Path, required=True)
    dirty_parser.add_argument("--snapshot", type=Path, required=True)
    hydrate_parser = subparsers.add_parser("hydrate")
    hydrate_parser.add_argument("--repo", type=Path, required=True)
    ignore_parser = subparsers.add_parser("install-ignore")
    ignore_parser.add_argument("--repo", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "bundle-all":
        print(bundle_existing_state(args.repo))
    elif args.command == "bundle-dirty":
        print(bundle_dirty_state(args.repo, args.snapshot))
    elif args.command == "install-ignore":
        print(install_managed_gitignore(args.repo))
    else:
        print(hydrate_resume_bundles(args.repo))


if __name__ == "__main__":
    main()
