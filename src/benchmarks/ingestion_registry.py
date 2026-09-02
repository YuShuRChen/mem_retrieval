"""Instance-scoped registry for benchmark ingestion profiles."""

from src.benchmarks.ingestion_profiles import BenchmarkIngestionProfile


class BenchmarkIngestionProfileRegistry:
    def __init__(self) -> None:
        self._profiles: dict[str, BenchmarkIngestionProfile] = {}

    def register(
        self,
        profile: BenchmarkIngestionProfile,
        *,
        replace: bool = False,
    ) -> None:
        name = profile.benchmark.strip().lower()
        if not name:
            raise ValueError("Benchmark profile name cannot be empty")
        if name in self._profiles and not replace:
            raise ValueError(f"Ingestion profile already registered: {name}")
        self._profiles[name] = profile

    def get(self, benchmark: str) -> BenchmarkIngestionProfile:
        name = benchmark.strip().lower()
        try:
            return self._profiles[name]
        except KeyError as exc:
            raise KeyError(
                f"Unknown benchmark ingestion profile {benchmark!r}. "
                f"Available: {self.available()}"
            ) from exc

    def available(self) -> tuple[str, ...]:
        return tuple(sorted(self._profiles))
