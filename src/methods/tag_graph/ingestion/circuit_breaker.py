import threading
from typing import Union, List, Tuple


class FatalRunError(RuntimeError):
    """Raised when repeated structural failures require aborting the run."""


class CooperativeCancellationError(FatalRunError):
    """Raised by work that stops in response to another worker's fatal error."""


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

    def __init__(
        self,
        failure_limit: int = 8,
        *,
        abort_on_threshold: bool = True,
    ):
        if failure_limit <= 0:
            raise ValueError("failure_limit must be positive")
        if not isinstance(abort_on_threshold, bool):
            raise TypeError("abort_on_threshold must be a boolean")

        self.failure_limit = failure_limit
        self.abort_on_threshold = abort_on_threshold
        self._counts = {
            stage: 0
            for stage in self.STAGES
        }
        self._total_failures = 0
        self._first_fatal_failure: tuple[str, int] | None = None
        self._root_fatal_error: BaseException | None = None
        self._lock = threading.Lock()
        self._fatal_event = threading.Event()

    @property
    def fatal_event(self) -> threading.Event:
        return self._fatal_event

    @property
    def is_fatal(self) -> bool:
        return self._fatal_event.is_set()

    @property
    def root_fatal_error(self) -> BaseException | None:
        with self._lock:
            return self._root_fatal_error

    def set_fatal(self, error: BaseException) -> BaseException:
        """Record the first fatal cause and request cooperative cancellation."""

        with self._lock:
            if self._root_fatal_error is None:
                self._root_fatal_error = error
            root_error = self._root_fatal_error
            self._fatal_event.set()
            return root_error

    def raise_if_fatal(self) -> None:
        if not self._fatal_event.is_set():
            return
        root_error = self.root_fatal_error
        error = CooperativeCancellationError(
            "Ingestion run cancellation was requested."
        )
        if root_error is not None:
            raise error from root_error
        raise error

    def count(self, stage: str) -> int:
        with self._lock:
            if stage not in self.STAGES:
                raise ValueError(f"Invalid stage: {stage}")
            return self._counts[stage]

    @property
    def total_failures(self) -> int:
        with self._lock:
            return self._total_failures

    @property
    def failures_by_stage(self) -> dict[str, int]:
        with self._lock:
            return dict(self._counts)

    @property
    def first_fatal_failure(self) -> tuple[str, int] | None:
        with self._lock:
            return self._first_fatal_failure

    def reset(self, stage: str) -> None:
        """Validate a stage without erasing run-scoped failure history."""

        with self._lock:
            if stage not in self.STAGES:
                raise ValueError(f"Invalid stage: {stage}")

    def record_structural_failure(self, stage: str) -> int:
        cancellation_root: BaseException | None = None
        with self._lock:
            if stage not in self.STAGES:
                raise ValueError(f"Invalid stage: {stage}")
            if self._fatal_event.is_set():
                cancellation_root = self._root_fatal_error
            else:
                self._counts[stage] += 1
                self._total_failures += 1
                current = self._total_failures
                if (
                    self.abort_on_threshold
                    and current >= self.failure_limit
                ):
                    self._first_fatal_failure = (stage, current)
                    error = FatalRunError(
                        "FATAL: Run structural failure threshold reached: "
                        f"{current}/{self.failure_limit}; latest stage "
                        f"{stage!r}."
                    )
                    self._root_fatal_error = error
                    self._fatal_event.set()
                    raise error
                return current

        error = CooperativeCancellationError(
            "Ingestion run cancellation was requested."
        )
        if cancellation_root is not None:
            raise error from cancellation_root
        raise error
