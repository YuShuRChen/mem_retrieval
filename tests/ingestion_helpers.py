"""Test-side conversion at the benchmark/ingestion composition boundary."""

from src.benchmarks.ingestion_builtins import (
    build_builtin_ingestion_profile_registry,
)
from src.benchmarks.ingestion_profiles import BenchmarkIngestionProfile
from src.benchmarks.ingestion_rendering import DefaultInteractionRenderer
from src.ingestion.contracts import IngestionCaseInput


def normalize_benchmark_case(
    case,
    *,
    renderer=None,
    rendering_mode: str | None = None,
    artifact_name: str | None = None,
) -> IngestionCaseInput:
    if isinstance(case, IngestionCaseInput):
        return case

    if renderer is None:
        registry = build_builtin_ingestion_profile_registry()
        try:
            builtin_profile = registry.get(case.benchmark)
            source_normalization_version = builtin_profile.source_normalization_version
        except KeyError:
            source_normalization_version = "compact_v0"
        profile = BenchmarkIngestionProfile(
            benchmark=case.benchmark,
            renderer_factory=lambda _mode: DefaultInteractionRenderer(),
            input_modality_resolver=lambda _mode: "text",
            source_normalization_version=source_normalization_version,
        )
    else:
        profile = BenchmarkIngestionProfile(
            benchmark=case.benchmark,
            renderer_factory=lambda _mode: renderer,
            input_modality_resolver=lambda _mode: "text",
            source_normalization_version="compact_v0",
        )

    return profile.to_ingestion_inputs(
        (case,),
        rendering_mode=rendering_mode,
        artifact_name_for=lambda _case: artifact_name or str(case.case_id),
    )[0]
