"""Persist four-pass extraction diagnostics."""

import time
import json
import re
from pathlib import Path
from typing import Callable

class IngestionArtifactWriter:
    def __init__(
        self,
        case_dir: Path,
        *,
        time_ns_fn: Callable[[], int] = time.time_ns,
    ):
        self.case_dir = case_dir
        self.time_ns_fn = time_ns_fn

    def save_failed_response(
        self,
        *,
        cache_path: Path,
        attempt: int,
        text: str,
    ) -> Path:
        filename = f"{cache_path.name}.failed-{attempt}-{self.time_ns_fn()}.txt"
        failed_path = cache_path.with_name(filename)
        # Ensure parent directory exists
        failed_path.parent.mkdir(parents=True, exist_ok=True)
        failed_path.write_text(text, encoding="utf-8")
        return failed_path

    def save_extraction_diagnostic(
        self,
        *,
        pass_identity: str,
        attempt: int,
        kind: str,
        payload: dict,
    ) -> Path:
        """Persist Pass 1/2 recovery details outside the canonical cache."""

        safe_pass = re.sub(r"[^a-zA-Z0-9_.-]+", "_", pass_identity)
        safe_kind = re.sub(r"[^a-zA-Z0-9_.-]+", "_", kind)
        filename = (
            f"extraction-{safe_pass}-{safe_kind}-{attempt}-"
            f"{self.time_ns_fn()}.json"
        )
        path = self.case_dir / "_diagnostics" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return path
