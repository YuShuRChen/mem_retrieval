#!/usr/bin/env python3
"""Start, inspect, or stop a detached local ingestion launcher."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from typing import Any, Sequence


HERE = Path(__file__).resolve().parent
REPOSITORY_ROOT = HERE.parents[1]
DEFAULT_STATE_ROOT = REPOSITORY_ROOT / "data" / "ingestion-state"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _process_birth(pid: int) -> str | None:
    try:
        result = subprocess.run(
            ["ps", "-p", str(pid), "-o", "lstart="],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return None
    birth = result.stdout.strip()
    return birth or None


def _is_current_process(metadata: dict[str, Any]) -> bool:
    pid = metadata.get("pid")
    birth = metadata.get("process_birth")
    return isinstance(pid, int) and bool(birth) and _process_birth(pid) == birth


def _metadata_path(state_root: Path) -> Path:
    return state_root / "local-runner.json"


def _read_metadata(state_root: Path) -> dict[str, Any] | None:
    path = _metadata_path(state_root)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _write_metadata(state_root: Path, metadata: dict[str, Any]) -> None:
    path = _metadata_path(state_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _build_launch_command(args: argparse.Namespace) -> list[str]:
    command = [
        "bash",
        str(HERE / "launch.sh"),
        "--config",
        str(args.config.resolve()),
        "--env-file",
        str(args.env_file.resolve()),
    ]
    if args.skip_install:
        command.append("--skip-install")
    if args.skip_benchmark_prepare:
        command.append("--skip-benchmark-prepare")
    if args.skip_repository_sync:
        command.append("--skip-repository-sync")
    if shutil.which("caffeinate"):
        command = ["caffeinate", "-dimsu", *command]
    return command


def _start(args: argparse.Namespace) -> int:
    state_root = args.state_root.resolve()
    prior = _read_metadata(state_root)
    if prior and _is_current_process(prior):
        raise RuntimeError(
            f"A detached local launcher is already running as PID {prior['pid']}"
        )
    if not args.config.is_file():
        raise RuntimeError(f"Configuration does not exist: {args.config}")
    if not args.env_file.is_file():
        raise RuntimeError(f"Environment file does not exist: {args.env_file}")

    log_root = state_root / "local-launches"
    log_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = log_root / f"{stamp}.log"
    command = _build_launch_command(args)
    with log_path.open("ab", buffering=0) as log_handle:
        process = subprocess.Popen(
            command,
            cwd=REPOSITORY_ROOT,
            stdin=subprocess.DEVNULL,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
    birth = _process_birth(process.pid)
    if not birth:
        raise RuntimeError("Detached launcher exited before its identity was recorded")
    metadata = {
        "schema_version": 1,
        "status": "running",
        "pid": process.pid,
        "process_group": process.pid,
        "process_birth": birth,
        "started_at": _utc_now(),
        "config": str(args.config.resolve()),
        "log": str(log_path),
        "command": command,
    }
    _write_metadata(state_root, metadata)
    print(f"Started detached local ingestion as PID {process.pid}")
    print(f"Log: {log_path}")
    return 0


def _status(args: argparse.Namespace) -> int:
    state_root = args.state_root.resolve()
    metadata = _read_metadata(state_root)
    if not metadata:
        print("No detached local ingestion metadata found")
        return 1
    running = _is_current_process(metadata)
    recorded_status = str(metadata.get("status", "unknown"))
    displayed_status = "running" if running else "stopped"
    print(f"Status: {displayed_status}")
    if not running and recorded_status == "running":
        print("Recorded status: stale running metadata")
    print(f"PID: {metadata.get('pid')}")
    print(f"Started: {metadata.get('started_at')}")
    print(f"Log: {metadata.get('log')}")
    return 0 if running else 1


def _stop(args: argparse.Namespace) -> int:
    state_root = args.state_root.resolve()
    metadata = _read_metadata(state_root)
    if not metadata or not _is_current_process(metadata):
        print("No detached local ingestion process is running")
        return 0
    process_group = int(metadata["process_group"])
    os.killpg(process_group, signal.SIGTERM)
    deadline = time.monotonic() + args.timeout
    while _is_current_process(metadata) and time.monotonic() < deadline:
        time.sleep(0.25)
    if _is_current_process(metadata):
        os.killpg(process_group, signal.SIGKILL)
    metadata.update(status="stopped", stopped_at=_utc_now())
    _write_metadata(state_root, metadata)
    print(f"Stopped detached local ingestion process group {process_group}")
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--state-root",
        type=Path,
        default=Path(os.environ.get("INGESTION_STATE_ROOT", DEFAULT_STATE_ROOT)),
    )
    subparsers = parser.add_subparsers(dest="command_name", required=True)

    start = subparsers.add_parser("start")
    start.add_argument("--config", type=Path, required=True)
    start.add_argument("--env-file", type=Path, default=REPOSITORY_ROOT / ".env")
    start.add_argument("--skip-install", action="store_true")
    start.add_argument("--skip-benchmark-prepare", action="store_true")
    start.add_argument("--skip-repository-sync", action="store_true")
    start.set_defaults(handler=_start)

    status = subparsers.add_parser("status")
    status.set_defaults(handler=_status)

    stop = subparsers.add_parser("stop")
    stop.add_argument("--timeout", type=float, default=30.0)
    stop.set_defaults(handler=_stop)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return args.handler(args)
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as error:
        print(f"[LOCAL RUNNER ERROR] {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
