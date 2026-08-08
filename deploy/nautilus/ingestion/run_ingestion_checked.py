#!/usr/bin/env python3
"""Run ingestion and make terminal case failures visible to Kubernetes."""

from __future__ import annotations

import sys
from typing import Any

from src.evaluations import ingest_benchmark as ingestion_cli
from src.evaluations.benchmarking.runtime_contracts import CaseRunSummary


def main() -> None:
    captured_summary: CaseRunSummary | None = None
    original_run_ingestion = ingestion_cli.run_ingestion

    def capture_summary(*args: Any, **kwargs: Any) -> CaseRunSummary:
        nonlocal captured_summary
        captured_summary = original_run_ingestion(*args, **kwargs)
        return captured_summary

    ingestion_cli.run_ingestion = capture_summary
    ingestion_cli.main()

    if captured_summary is not None and captured_summary.failed_cases:
        failed_ids = ", ".join(captured_summary.failed_case_ids)
        print(
            "[RUN ERROR] Ingestion settled with "
            f"{captured_summary.failed_cases} terminal failed case(s): "
            f"{failed_ids}",
            file=sys.stderr,
        )
        raise SystemExit(2)


if __name__ == "__main__":
    main()
