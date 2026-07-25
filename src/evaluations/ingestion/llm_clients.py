"""Worker-scoped LLM client construction for benchmark ingestion."""

from __future__ import annotations

import threading
from collections.abc import Callable


class WorkerLLMClients:
    """Lazily create and reuse one LLM client per ingestion worker."""

    def __init__(
        self,
        *,
        api_keys: tuple[str, ...],
        workers_per_key: int,
        create_client: Callable[[str | None], object],
    ) -> None:
        if workers_per_key < 1:
            raise ValueError("workers_per_key must be at least 1.")
        if isinstance(api_keys, str):
            raise TypeError(
                "api_keys must be a sequence of complete key strings."
            )
        if any(
            not isinstance(key, str) or not key.strip()
            for key in api_keys
        ):
            raise ValueError("API keys must be non-empty strings.")
        if not callable(create_client):
            raise TypeError("create_client must be callable.")

        self._api_keys = tuple(key.strip() for key in api_keys)
        self._workers_per_key = workers_per_key
        self._create_client = create_client
        self._clients: dict[int, object] = {}
        self._lock = threading.Lock()

    @property
    def authentication_slot_count(self) -> int:
        return len(self._api_keys) if self._api_keys else 1

    @property
    def total_workers(self) -> int:
        return self._workers_per_key * self.authentication_slot_count

    def authentication_slot_for_worker(self, worker_id: int) -> int:
        self._validate_worker_id(worker_id)
        return worker_id // self._workers_per_key

    def get(self, worker_id: int) -> object:
        self._validate_worker_id(worker_id)
        with self._lock:
            if worker_id not in self._clients:
                slot = worker_id // self._workers_per_key
                api_key = self._api_keys[slot] if self._api_keys else None
                self._clients[worker_id] = self._create_client(api_key)
            return self._clients[worker_id]

    def _validate_worker_id(self, worker_id: int) -> None:
        if type(worker_id) is not int:
            raise TypeError("Worker ID must be an integer.")
        if worker_id < 0 or worker_id >= self.total_workers:
            raise ValueError(
                f"Worker ID {worker_id} is outside the configured range "
                f"[0, {self.total_workers})."
            )

    def __repr__(self) -> str:
        return (
            "WorkerLLMClients("
            f"authentication_slots={self.authentication_slot_count}, "
            f"workers_per_key={self._workers_per_key}, "
            f"total_workers={self.total_workers}"
            ")"
        )
