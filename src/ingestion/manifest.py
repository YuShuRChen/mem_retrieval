"""Read the method-independent envelope of persisted ingestion identity.

The on-disk manifest format is owned by each ingestion method (for TagGraph,
see ``src.methods.tag_graph.ingestion.manifest``, which still writes the
historical flat v1/v2 schema). This module knows how to parse manifest JSON
into an opaque neutral envelope: identifying fields (``source``, ``case_id``,
``method``, ``provider``, ``model``), two untyped identity mappings, and
optional per-case continuation history. Identity mappings determine corpus
compatibility; continuation history is report-only provenance.

Two on-disk shapes are supported:

- versions 1-2: the historical flat TagGraph schema (``benchmark``,
  ``ingestion_mode``, ``pipeline_version``, ``prompt_hashes``, ...), which is
  translated into the envelope below.
- version 3: the neutral envelope written directly on disk, for a method
  that has no reason to keep the legacy flat fields.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

MAX_SUPPORTED_MANIFEST_VERSION = 3
MIN_NEUTRAL_ENVELOPE_VERSION = 3


@dataclass(frozen=True)
class IngestionManifest:
    manifest_version: int
    source: str
    case_id: str
    method: str
    provider: str | None
    model: str | None
    source_identity: Mapping[str, object] = field(default_factory=dict)
    method_identity: Mapping[str, object] = field(default_factory=dict)
    continuation_history: tuple[Mapping[str, object], ...] = ()


def _parse_neutral_envelope(raw: Mapping[str, Any], version: int) -> IngestionManifest:
    for required_field in ("source", "case_id", "method"):
        if not raw.get(required_field):
            raise ValueError(f"Manifest missing required field: {required_field}")

    source_identity = raw.get("source_identity", {})
    if not isinstance(source_identity, dict):
        raise ValueError("Manifest source_identity must be an object")
    method_identity = raw.get("method_identity", {})
    if not isinstance(method_identity, dict):
        raise ValueError("Manifest method_identity must be an object")
    continuation_history = raw.get("continuation_history", [])
    if not isinstance(continuation_history, list):
        continuation_history = []

    return IngestionManifest(
        manifest_version=version,
        source=str(raw["source"]),
        case_id=str(raw["case_id"]),
        method=str(raw["method"]),
        provider=raw.get("provider"),
        model=raw.get("model"),
        source_identity=source_identity,
        method_identity=method_identity,
        continuation_history=tuple(
            item for item in continuation_history if isinstance(item, dict)
        ),
    )


def _parse_legacy_flat_manifest(raw: Mapping[str, Any], version: int) -> IngestionManifest:
    for required_field in ("benchmark", "case_id", "ingestion_mode"):
        if not raw.get(required_field):
            raise ValueError(f"Manifest missing required field: {required_field}")

    hashes = raw.get("prompt_hashes", {})
    if not isinstance(hashes, dict):
        hashes = {}

    source_identity = {
        "rendering_mode": raw.get("rendering_mode"),
        "input_modality": raw.get("input_modality", "text"),
        "note_identity_version": raw.get("note_identity_version"),
    }
    method_identity = {
        "pipeline_version": raw.get("pipeline_version", "unknown"),
        "prompt_hashes": hashes,
        "config_fingerprint": raw.get("config_fingerprint"),
    }
    continuation_history = raw.get("continuation_history", [])
    if not isinstance(continuation_history, list):
        continuation_history = []

    return IngestionManifest(
        manifest_version=version,
        source=str(raw["benchmark"]),
        case_id=str(raw["case_id"]),
        method=str(raw["ingestion_mode"]),
        provider=raw.get("provider"),
        model=raw.get("model"),
        source_identity=source_identity,
        method_identity=method_identity,
        continuation_history=tuple(
            item for item in continuation_history if isinstance(item, dict)
        ),
    )


def upgrade_legacy_manifest(raw: Mapping[str, Any]) -> IngestionManifest:
    """Parse manifest JSON into the neutral envelope, translating legacy shapes."""
    if not raw:
        raise ValueError("Empty or missing manifest data")

    version = raw.get("manifest_version", 1)
    if not isinstance(version, int) or isinstance(version, bool):
        raise ValueError("manifest_version must be an integer")
    if version > MAX_SUPPORTED_MANIFEST_VERSION:
        raise ValueError(
            f"Unsupported manifest version: {version}. Maximum supported "
            f"version is {MAX_SUPPORTED_MANIFEST_VERSION}."
        )

    if version >= MIN_NEUTRAL_ENVELOPE_VERSION:
        return _parse_neutral_envelope(raw, version)
    return _parse_legacy_flat_manifest(raw, version)


def read_ingestion_manifest(path: Path) -> IngestionManifest:
    if not path.exists():
        raise FileNotFoundError(f"Manifest file not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception as error:
        raise ValueError(f"Failed to parse manifest JSON at {path}: {error}") from error
    if not isinstance(raw, Mapping):
        raise ValueError(f"Manifest JSON at {path} must be an object")
    return upgrade_legacy_manifest(raw)
