#!/usr/bin/env python3
"""Hold a POSIX advisory file lock until this process is terminated."""

from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import signal
import time


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--parent-pid", type=int, required=True)
    args = parser.parse_args()

    args.path.parent.mkdir(parents=True, exist_ok=True)
    stopping = False

    def stop(_signum: int, _frame: object) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with args.path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        args.ready.touch()
        while not stopping and os.getppid() == args.parent_pid:
            time.sleep(0.25)
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
