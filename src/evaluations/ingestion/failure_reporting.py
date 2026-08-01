"""Record final case-attempt dispositions without cluttering the dashboard."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from src.evaluations.ingestion.failure_policy import FailureDisposition


def append_case_failure_disposition(
    case_dir: Path,
    *,
    disposition: FailureDisposition,
    error: BaseException,
) -> None:
    """Append one durable case-level failure record to ``ingestion.log``."""

    case_dir.mkdir(parents=True, exist_ok=True)
    error_text = str(error).replace("\r", "\\r").replace("\n", "\\n")
    label = {
        FailureDisposition.DEFER_CASE: "CASE DEFERRED",
        FailureDisposition.TERMINAL_CASE: "CASE TERMINAL",
        FailureDisposition.FATAL_RUN: "RUN FATAL",
    }[disposition]
    with (case_dir / "ingestion.log").open(
        "a",
        encoding="utf-8",
    ) as log_file:
        log_file.write(
            f"[{datetime.now().isoformat()}] "
            f"[{label}] "
            f"error_type={type(error).__name__} "
            f"error={error_text}\n"
        )
