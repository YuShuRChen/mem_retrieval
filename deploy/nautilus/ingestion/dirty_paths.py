#!/usr/bin/env python3
"""Crash-safe dirty-path journal for incremental ingestion checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
import uuid


SCHEMA_VERSION = 1
INITIALIZED_MARKER = ".incremental-checkpoints-v1"


def normalize_relative_path(value: str) -> str:
    path = PurePosixPath(value)
    if (
        not value
        or path.is_absolute()
        or any(part in {"", ".", "..", ".git"} for part in path.parts)
        or "\n" in value
        or "\r" in value
    ):
        raise ValueError(f"Unsafe dirty checkpoint path: {value!r}")
    return path.as_posix()


class DirtyPathJournal:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def mark(self, relative_path: str, *, active: bool) -> None:
        normalized = normalize_relative_path(relative_path)
        payload = {
            "schema_version": SCHEMA_VERSION,
            "path": normalized,
            "generation": uuid.uuid4().hex,
            "active": bool(active),
        }
        self.root.mkdir(parents=True, exist_ok=True)
        name = hashlib.sha256(normalized.encode()).hexdigest() + ".json"
        target = self.root / name
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{name}.", suffix=".tmp", dir=self.root
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                json.dump(payload, stream, sort_keys=True)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_name, target)
        finally:
            Path(temporary_name).unlink(missing_ok=True)

    def is_initialized(self) -> bool:
        marker = self.root / INITIALIZED_MARKER
        if not marker.exists():
            return False
        payload = json.loads(marker.read_text(encoding="utf-8"))
        if payload != {"schema_version": SCHEMA_VERSION}:
            raise ValueError(f"Invalid incremental-checkpoint marker: {marker}")
        return True

    def initialize(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        marker = self.root / INITIALIZED_MARKER
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{INITIALIZED_MARKER}.", suffix=".tmp", dir=self.root
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                json.dump({"schema_version": SCHEMA_VERSION}, stream)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_name, marker)
        finally:
            Path(temporary_name).unlink(missing_ok=True)

    def snapshot(self) -> list[dict[str, object]]:
        if not self.root.is_dir():
            return []
        entries: list[dict[str, object]] = []
        for marker in sorted(self.root.glob("*.json")):
            payload = json.loads(marker.read_text(encoding="utf-8"))
            if payload.get("schema_version") != SCHEMA_VERSION:
                raise ValueError(f"Unsupported dirty-path marker: {marker}")
            normalized = normalize_relative_path(str(payload.get("path", "")))
            generation = payload.get("generation")
            active = payload.get("active")
            if not isinstance(generation, str) or not generation:
                raise ValueError(f"Invalid dirty-path generation: {marker}")
            if not isinstance(active, bool):
                raise ValueError(f"Invalid dirty-path activity state: {marker}")
            expected_name = hashlib.sha256(normalized.encode()).hexdigest() + ".json"
            if marker.name != expected_name:
                raise ValueError(f"Dirty-path marker name mismatch: {marker}")
            entries.append(
                {
                    "marker": marker.name,
                    "path": normalized,
                    "generation": generation,
                    "active": active,
                }
            )
        return entries

    def clear_published(self, entries: list[dict[str, object]]) -> int:
        removed = 0
        for entry in entries:
            if entry.get("active") is not False:
                continue
            marker = self.root / str(entry["marker"])
            try:
                current = json.loads(marker.read_text(encoding="utf-8"))
            except FileNotFoundError:
                continue
            if (
                current.get("generation") == entry.get("generation")
                and current.get("path") == entry.get("path")
                and current.get("active") is False
            ):
                marker.unlink()
                removed += 1
        return removed


def write_snapshot(journal: DirtyPathJournal, output: Path) -> None:
    entries = journal.snapshot()
    output.write_text(
        json.dumps({"schema_version": SCHEMA_VERSION, "entries": entries}, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )


def read_snapshot(path: Path) -> list[dict[str, object]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported dirty-path snapshot")
    entries = payload.get("entries")
    if not isinstance(entries, list):
        raise ValueError("Dirty-path snapshot entries must be a list")
    return entries


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("snapshot", "paths", "clear", "state", "initialize")
    )
    parser.add_argument("--root", type=Path)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "snapshot":
        if args.root is None or args.output is None:
            parser.error("snapshot requires --root and --output")
        write_snapshot(DirtyPathJournal(args.root), args.output)
    elif args.command == "paths":
        if args.snapshot is None:
            parser.error("paths requires --snapshot")
        for entry in read_snapshot(args.snapshot):
            print(normalize_relative_path(str(entry["path"])))
    elif args.command == "clear":
        if args.root is None or args.snapshot is None:
            parser.error("clear requires --root and --snapshot")
        removed = DirtyPathJournal(args.root).clear_published(
            read_snapshot(args.snapshot)
        )
        print(removed)
    elif args.command == "state":
        if args.root is None:
            parser.error("state requires --root")
        print(
            "initialized"
            if DirtyPathJournal(args.root).is_initialized()
            else "uninitialized"
        )
    else:
        if args.root is None:
            parser.error("initialize requires --root")
        DirtyPathJournal(args.root).initialize()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
