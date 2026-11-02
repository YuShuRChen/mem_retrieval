#!/usr/bin/env python3
"""Temporary checkpoint worker for a live supervisor with an old timeout.

Uses the same repository lock as the supervisor. Never launches or stops
ingestion workers; exits when the exact observed supervisor process exits.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
from datetime import datetime, timezone


def process_birth(pid: int) -> str | None:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        fields = stat[stat.rindex(")") + 2:].split()
        return None if fields[0] == "Z" else fields[19]
    except (OSError, ValueError, IndexError):
        return None


def stop_checkpoint(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    for signum in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, signum)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=10)
            return
        except subprocess.TimeoutExpired:
            continue


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supervisor-pid", type=int, required=True)
    parser.add_argument("--status-path", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=900)
    parser.add_argument("--timeout", type=float, default=3600)
    args = parser.parse_args()
    if args.supervisor_pid <= 0 or any(not math.isfinite(value) or value <= 0 for value in (args.interval, args.timeout)):
        parser.error("PID, interval, and timeout must be positive")
    birth = process_birth(args.supervisor_pid)
    if birth is None:
        parser.error("supervisor process is not alive")
    stopped = False

    def request_stop(_signum, _frame):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    state = {"worker_pid": os.getpid(), "supervisor_pid": args.supervisor_pid,
             "last_success_at": None, "failures": 0}

    def publish(status, **extra):
        state.update(status=status, updated_at=utc_now(), **extra)
        temporary = args.status_path.with_name(f"{args.status_path.name}.{os.getpid()}.tmp")
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(args.status_path)
        print(f"{state['updated_at']} [CHECKPOINT WORKER] {status}", flush=True)

    def alive():
        return not stopped and process_birth(args.supervisor_pid) == birth

    sync = Path(__file__).resolve().parents[2] / "ingestion" / "repository-sync.sh"
    while alive():
        publish("running", checkpoint_pid=None)
        try:
            process = subprocess.Popen(
                ["bash", str(sync), "checkpoint", "periodic", "live checkpoint recovery"],
                start_new_session=True,
            )
        except OSError as error:
            state["failures"] += 1
            publish("failed", error=str(error))
        else:
            publish("running", checkpoint_pid=process.pid)
            deadline = time.monotonic() + args.timeout
            try:
                while process.poll() is None and alive() and time.monotonic() < deadline:
                    time.sleep(1)
                if process.poll() is None:
                    stop_checkpoint(process)
                    state["failures"] += 1
                    publish("timed_out" if alive() else "stopped", checkpoint_pid=None)
                elif process.returncode == 0:
                    state["last_success_at"] = utc_now()
                    publish("succeeded", checkpoint_pid=None, exit_code=0)
                else:
                    state["failures"] += 1
                    publish("failed", checkpoint_pid=None, exit_code=process.returncode)
            finally:
                stop_checkpoint(process)
        next_checkpoint = time.monotonic() + args.interval
        while alive() and time.monotonic() < next_checkpoint:
            time.sleep(1)
    publish("stopped", checkpoint_pid=None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
