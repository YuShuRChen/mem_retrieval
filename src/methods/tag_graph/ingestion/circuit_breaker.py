import threading
from typing import Union, List, Tuple


class FatalRunError(RuntimeError):
    """Raised when repeated structural failures require aborting the run."""


def resolve_ingestion_stage(expected_key) -> str:
    if expected_key == "concepts":
        return "concepts"
    if expected_key == "mappings":
        return "mappings"
    if expected_key == "pruning":
        return "pruning"
    if isinstance(expected_key, (list, tuple)):
        return "pruning"
    raise ValueError(f"Invalid stage or expected key: {expected_key}")


class StructuralFailureTracker:
    STAGES = ("concepts", "mappings", "pruning")

    def __init__(self, failure_limit: int = 8):
        if failure_limit <= 0:
            raise ValueError("failure_limit must be positive")

        self.failure_limit = failure_limit
        self._counts = {
            stage: 0
            for stage in self.STAGES
        }
        self._lock = threading.Lock()
        self._fatal_event = threading.Event()

    @property
    def fatal_event(self) -> threading.Event:
        return self._fatal_event

    @property
    def is_fatal(self) -> bool:
        return self._fatal_event.is_set()

    def count(self, stage: str) -> int:
        with self._lock:
            if stage not in self.STAGES:
                raise ValueError(f"Invalid stage: {stage}")
            return self._counts[stage]

    def reset(self, stage: str) -> None:
        with self._lock:
            if stage not in self.STAGES:
                raise ValueError(f"Invalid stage: {stage}")
            self._counts[stage] = 0

    def record_structural_failure(self, stage: str) -> int:
        with self._lock:
            if stage not in self.STAGES:
                raise ValueError(f"Invalid stage: {stage}")
            self._counts[stage] += 1
            current = self._counts[stage]
            if current >= self.failure_limit:
                self._fatal_event.set()
                raise FatalRunError(
                    f"FATAL: Circuit breaker triggered for stage {stage!r}! "
                    f"{current} consecutive structural failures. "
                    f"Aborting run to prevent empty-memory cascade."
                )
            return current
