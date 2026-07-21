import time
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
