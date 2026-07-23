import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence


@dataclass(frozen=True)
class CorpusCompatibilityPolicy:
    require_same_benchmark: bool = True
    require_same_ingestion_mode: bool = True
    require_same_rendering_mode: bool = True
    require_same_pipeline_version: bool = False
    require_same_model: bool = False


@dataclass(frozen=True)
class CorpusProvenance:
    benchmark: str
    ingestion_mode: str
    pipeline_version: Optional[str]
    prompt_hashes: Mapping[str, str] = field(default_factory=dict)
    model: Optional[str] = None
    provider: Optional[str] = None
    source: str = "unknown"
    rendering_mode: Optional[str] = None
    input_modality: Optional[str] = None


def resolve_corpus_provenance(
    *,
    case_dirs: Sequence[Path],
    benchmark: str,
    explicit_ingestion_mode: Optional[str] = None,
    explicit_rendering_mode: Optional[str] = None,
    policy: CorpusCompatibilityPolicy = CorpusCompatibilityPolicy(),
) -> CorpusProvenance:
    """Validates and extracts CorpusProvenance from case directories manifests."""
    manifests = []
    for d in case_dirs:
        manifest_path = d / "ingestion_manifest.json"
        if manifest_path.exists():
            from src.evaluations.benchmarking.manifest import read_ingestion_manifest
            manifests.append(read_ingestion_manifest(manifest_path))

    # Reject partial manifest coverage: either all directories have a manifest, or none do
    if 0 < len(manifests) < len(case_dirs):
        raise ValueError(
            f"Partial manifest coverage detected: only {len(manifests)} out of {len(case_dirs)} "
            f"case directories contain an ingestion_manifest.json."
        )

    # Check for manifest-to-selected benchmark mismatch
    for m in manifests:
        if m.benchmark != benchmark:
            raise ValueError(f"Manifest benchmark '{m.benchmark}' does not match selected benchmark '{benchmark}'")

    # Validate prompt hashes consistency across manifests
    first_hashes = None
    for m in manifests:
        if m.prompt_hashes:
            if first_hashes is None:
                first_hashes = m.prompt_hashes
            else:
                if m.prompt_hashes != first_hashes:
                    raise ValueError(f"Mixed prompt hashes detected in case directories: {m.prompt_hashes} vs {first_hashes}")

    # Validate configuration fingerprint consistency across manifests
    first_fingerprint = None
    for m in manifests:
        if m.config_fingerprint:
            if first_fingerprint is None:
                first_fingerprint = m.config_fingerprint
            else:
                if m.config_fingerprint != first_fingerprint:
                    raise ValueError(f"Mixed configuration fingerprints detected in case directories: {m.config_fingerprint} vs {first_fingerprint}")

    benchmarks = {m.benchmark for m in manifests}
    modes = {m.ingestion_mode for m in manifests}
    rendering_modes = {m.rendering_mode for m in manifests}
    pipeline_versions = {m.pipeline_version for m in manifests}
    models = {m.model for m in manifests}
    providers = {m.provider for m in manifests}
    input_modalities = {m.input_modality for m in manifests}

    # Apply policy validations
    if policy.require_same_benchmark and len(benchmarks) > 1:
        raise ValueError(f"Mixed benchmarks detected in case directories: {benchmarks}")
    if policy.require_same_ingestion_mode and len(modes) > 1:
        raise ValueError(f"Mixed ingestion modes detected in case directories: {modes}")
    if policy.require_same_rendering_mode and len(rendering_modes) > 1:
        raise ValueError(f"Mixed rendering modes detected in case directories: {rendering_modes}")
    if policy.require_same_pipeline_version and len(pipeline_versions) > 1:
        raise ValueError(f"Mixed pipeline versions detected in case directories: {pipeline_versions}")
    if policy.require_same_model and len(models) > 1:
        raise ValueError(f"Mixed models detected in case directories: {models}")

    # Safely sort and resolve values, filtering out None first
    non_none_modes = {m for m in modes if m is not None}
    resolved_mode = sorted(list(non_none_modes))[0] if non_none_modes else None
    if len(non_none_modes) > 1:
        resolved_mode = "mixed"

    non_none_rendering = {r for r in rendering_modes if r is not None}
    resolved_rendering_mode = sorted(list(non_none_rendering))[0] if non_none_rendering else None
    if len(non_none_rendering) > 1:
        resolved_rendering_mode = "mixed"

    non_none_modalities = {m for m in input_modalities if m is not None}
    resolved_modality = sorted(list(non_none_modalities))[0] if non_none_modalities else None
    if len(non_none_modalities) > 1:
        resolved_modality = "mixed"

    non_none_pipelines = {p for p in pipeline_versions if p is not None}
    resolved_pipeline = sorted(list(non_none_pipelines))[0] if non_none_pipelines else None
    if len(non_none_pipelines) > 1:
        resolved_pipeline = "mixed"

    non_none_models = {m for m in models if m is not None}
    resolved_model = sorted(list(non_none_models))[0] if non_none_models else None
    if len(non_none_models) > 1:
        resolved_model = "mixed"

    non_none_providers = {p for p in providers if p is not None}
    resolved_provider = sorted(list(non_none_providers))[0] if non_none_providers else None
    if len(non_none_providers) > 1:
        resolved_provider = "mixed"

    if explicit_ingestion_mode is not None:
        if resolved_mode is not None and resolved_mode != "mixed" and resolved_mode != explicit_ingestion_mode:
            raise ValueError(
                f"Explicit ingestion mode '{explicit_ingestion_mode}' conflicts with manifest mode '{resolved_mode}'"
            )
        resolved_mode = explicit_ingestion_mode

    if explicit_rendering_mode is not None:
        if resolved_rendering_mode is not None and resolved_rendering_mode != "mixed" and resolved_rendering_mode != explicit_rendering_mode:
            raise ValueError(
                f"Explicit rendering mode '{explicit_rendering_mode}' conflicts with manifest mode '{resolved_rendering_mode}'"
            )
        resolved_rendering_mode = explicit_rendering_mode

    source = "unknown"
    if resolved_mode is None:
        if benchmark == "atant":
            resolved_mode = "legacy"
            source = "legacy_fallback"
        else:
            resolved_mode = "unknown"
            source = "unknown"
    else:
        source = "manifest" if manifests else "CLI"

    if resolved_rendering_mode is None or resolved_rendering_mode == "mixed":
        resolved_rendering_mode = "default" if benchmark != "locomo" else "speaker_caption"

    if resolved_modality is None or resolved_modality == "mixed":
        resolved_modality = "text" if resolved_rendering_mode != "speaker_caption" else "caption-augmented-text"

    prompt_hashes = {}
    if manifests:
        prompt_hashes = manifests[0].prompt_hashes

    return CorpusProvenance(
        benchmark=benchmark,
        ingestion_mode=resolved_mode,
        pipeline_version=resolved_pipeline,
        prompt_hashes=prompt_hashes,
        model=resolved_model,
        provider=resolved_provider,
        source=source,
        rendering_mode=resolved_rendering_mode,
        input_modality=resolved_modality
    )
