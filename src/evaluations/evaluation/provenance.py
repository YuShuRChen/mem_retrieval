"""Resolve and validate provenance for artifacts consumed by evaluation.

Evaluation compares ``source_identity``/``method_identity`` as opaque
mappings and preserves them wholesale: it never decodes a method-specific key
inside ``method_identity`` (prompt hashes, pipeline version, config
fingerprint are a TagGraph/four-pass concept -- TagGraph-specific tooling
that needs those lives with TagGraph). The one exception is ``rendering_mode``
/``input_modality`` inside ``source_identity``: those describe how the
*source* was normalized, independent of ingestion method, so evaluation is
entitled to fall back to a benchmark-specific default for them when the
corpus provides no single answer.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence


@dataclass(frozen=True)
class CorpusCompatibilityPolicy:
    require_same_source: bool = True
    require_same_method: bool = True
    require_same_source_identity: bool = True
    require_same_method_identity: bool = True
    require_same_model: bool = False


@dataclass(frozen=True)
class CorpusProvenance:
    source: str
    method: str
    provider: Optional[str] = None
    model: Optional[str] = None
    source_identity: Mapping[str, object] = field(default_factory=dict)
    method_identity: Mapping[str, object] = field(default_factory=dict)
    provenance_source: str = "unknown"
    continuation_history: Mapping[str, tuple[Mapping[str, object], ...]] = field(
        default_factory=dict
    )


def _reconcile_identity(
    identities: Sequence[Mapping[str, object]],
    *,
    require_same: bool,
    label: str,
) -> Optional[dict]:
    """Compare identity mappings as opaque wholes -- no key is ever decoded.

    Returns a copy of the shared identity when every manifest agrees, raises
    when they disagree and ``require_same`` demands agreement, and otherwise
    returns ``None``: a genuinely mixed corpus is distinct from "no manifests
    to compare at all" (which returns ``{}``), so callers can avoid
    synthesizing a confident-looking default for a corpus that is actually
    mixed.
    """
    if not identities:
        return {}
    first = identities[0]
    for other in identities[1:]:
        if other != first:
            if require_same:
                raise ValueError(
                    f"Mixed {label} detected in case directories: {other} vs {first}"
                )
            return None
    return dict(first)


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
            from src.ingestion.manifest import read_ingestion_manifest
            manifests.append(read_ingestion_manifest(manifest_path))

    # Reject partial manifest coverage: either all directories have a manifest, or none do
    if 0 < len(manifests) < len(case_dirs):
        raise ValueError(
            f"Partial manifest coverage detected: only {len(manifests)} out of {len(case_dirs)} "
            f"case directories contain an ingestion_manifest.json."
        )

    # Check for manifest-to-selected benchmark mismatch
    for m in manifests:
        if m.source != benchmark:
            raise ValueError(f"Manifest benchmark '{m.source}' does not match selected benchmark '{benchmark}'")

    resolved_source_identity = _reconcile_identity(
        [m.source_identity for m in manifests],
        require_same=policy.require_same_source_identity,
        label="source identities",
    )
    source_identity_is_mixed = resolved_source_identity is None
    if source_identity_is_mixed:
        resolved_source_identity = {}

    resolved_method_identity = _reconcile_identity(
        [m.method_identity for m in manifests],
        require_same=policy.require_same_method_identity,
        label="ingestion method identities",
    )
    if resolved_method_identity is None:
        resolved_method_identity = {}

    continuation_history = {
        m.case_id: m.continuation_history
        for m in manifests
        if m.continuation_history
    }

    sources = {m.source for m in manifests}
    methods = {m.method for m in manifests}
    models = {m.model for m in manifests}
    providers = {m.provider for m in manifests}

    # Apply policy validations
    if policy.require_same_source and len(sources) > 1:
        raise ValueError(f"Mixed benchmarks detected in case directories: {sources}")
    if policy.require_same_method and len(methods) > 1:
        raise ValueError(f"Mixed ingestion modes detected in case directories: {methods}")
    if policy.require_same_model and len(models) > 1:
        raise ValueError(f"Mixed models detected in case directories: {models}")

    def resolve_field(vals: set[Any]) -> Optional[Any]:
        if not vals:
            return None
        if len(vals) == 1:
            return list(vals)[0]
        return "mixed"

    resolved_mode = resolve_field(methods)
    resolved_model = resolve_field(models)
    resolved_provider = resolve_field(providers)

    if explicit_ingestion_mode is not None:
        if resolved_mode is not None and resolved_mode != "mixed" and resolved_mode != explicit_ingestion_mode:
            raise ValueError(
                f"Explicit ingestion mode '{explicit_ingestion_mode}' conflicts with manifest mode '{resolved_mode}'"
            )
        resolved_mode = explicit_ingestion_mode

    rendering_mode = resolved_source_identity.get("rendering_mode")
    if explicit_rendering_mode is not None:
        if rendering_mode is not None and rendering_mode != explicit_rendering_mode:
            raise ValueError(
                f"Explicit rendering mode '{explicit_rendering_mode}' conflicts with manifest mode '{rendering_mode}'"
            )
        rendering_mode = explicit_rendering_mode

    provenance_source = "unknown"
    if resolved_mode is None:
        if benchmark == "atant":
            resolved_mode = "legacy"
            provenance_source = "legacy_fallback"
        else:
            resolved_mode = "unknown"
            provenance_source = "unknown"
    else:
        provenance_source = "manifest" if manifests else "CLI"

    if rendering_mode is None:
        if source_identity_is_mixed:
            rendering_mode = "mixed"
        else:
            rendering_mode = "default" if benchmark != "locomo" else "speaker_caption"

    input_modality = resolved_source_identity.get("input_modality")
    if input_modality is None:
        if source_identity_is_mixed:
            input_modality = "mixed"
        else:
            input_modality = "text" if rendering_mode != "speaker_caption" else "caption-augmented-text"

    source_identity = {
        **resolved_source_identity,
        "rendering_mode": rendering_mode,
        "input_modality": input_modality,
    }

    return CorpusProvenance(
        source=benchmark,
        method=resolved_mode,
        provider=resolved_provider,
        model=resolved_model,
        source_identity=source_identity,
        method_identity=resolved_method_identity,
        continuation_history=continuation_history,
        provenance_source=provenance_source,
    )
