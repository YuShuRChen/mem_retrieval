#!/usr/bin/env python3
"""Recoverably archive selected case directories before a clean replay."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re


_CASE_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _next_destination(base_dir: Path, case_id: str) -> Path:
    root = base_dir / "_diagnostics" / "full_case_resets" / case_id
    for sequence in range(1, 10000):
        candidate = root / f"reset-{sequence:04d}"
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Too many reset archives under {root}")


def archive_selected_cases(
    *,
    base_dir: Path,
    case_ids: tuple[str, ...],
    marker: Path,
    reason: str,
) -> dict[str, object]:
    """Move complete case state aside once, preserving a durable audit."""

    base_dir = base_dir.resolve()
    marker = marker.resolve()
    if marker.exists():
        return {
            "status": "already_complete",
            "marker": str(marker),
            "base_dir": str(base_dir),
        }
    if not base_dir.is_dir():
        raise FileNotFoundError(f"Case base directory does not exist: {base_dir}")
    if not case_ids:
        raise ValueError("At least one case ID is required")
    invalid = [case_id for case_id in case_ids if not _CASE_ID_RE.fullmatch(case_id)]
    if invalid:
        raise ValueError(f"Unsafe case IDs: {invalid}")

    records: list[dict[str, object]] = []
    for case_id in case_ids:
        source = base_dir / case_id
        if not source.exists():
            records.append({"case_id": case_id, "status": "not_present"})
            continue
        if not source.is_dir():
            raise ValueError(f"Case path is not a directory: {source}")
        destination = _next_destination(base_dir, case_id)
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.replace(source, destination)
        record = {
            "case_id": case_id,
            "status": "archived",
            "source": str(source),
            "destination": str(destination),
            "reason": reason,
        }
        (destination / "full_case_reset.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        records.append(record)

    result: dict[str, object] = {
        "status": "complete",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "base_dir": str(base_dir),
        "reason": reason,
        "cases": records,
    }
    marker.parent.mkdir(parents=True, exist_ok=True)
    temporary_marker = marker.with_name(f".{marker.name}.tmp-{os.getpid()}")
    temporary_marker.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_marker, marker)
    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", required=True, type=Path)
    parser.add_argument("--marker", required=True, type=Path)
    parser.add_argument("--reason", required=True)
    parser.add_argument("--case-id", action="append", dest="case_ids", required=True)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    result = archive_selected_cases(
        base_dir=args.base_dir,
        case_ids=tuple(args.case_ids),
        marker=args.marker,
        reason=args.reason,
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
