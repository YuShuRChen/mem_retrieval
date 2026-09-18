"""Explicit, instance-scoped registry for ingestion methods."""

from __future__ import annotations

from src.ingestion.contracts import IngestionMethod


def normalize_method_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Ingestion method name must be a non-empty string.")
    return name.strip().lower()


class IngestionMethodRegistry:
    def __init__(self) -> None:
        self._methods: dict[str, IngestionMethod] = {}

    def register(
        self,
        method: IngestionMethod,
        *,
        replace: bool = False,
    ) -> None:
        name = normalize_method_name(method.name)
        if name in self._methods and not replace:
            raise ValueError(f"Ingestion method {name!r} is already registered.")
        self._methods[name] = method

    def get(self, name: str) -> IngestionMethod:
        normalized = normalize_method_name(name)
        try:
            return self._methods[normalized]
        except KeyError as exc:
            raise KeyError(
                f"Unknown ingestion method {name!r}. Available methods: "
                f"{self.available()}"
            ) from exc

    def has(self, name: str) -> bool:
        return normalize_method_name(name) in self._methods

    def available(self) -> tuple[str, ...]:
        return tuple(sorted(self._methods))
