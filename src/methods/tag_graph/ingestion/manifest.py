"""TagGraph manifest validation, resume compatibility, and persistence."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional



@dataclass(frozen=True)
class IngestionManifest:
    manifest_version: int
    benchmark: str
    case_id: str
    ingestion_mode: str
    rendering_mode: Optional[str]
    input_modality: str
    pipeline_version: str
    prompt_hashes: Mapping[str, str]
    provider: Optional[str]
    model: Optional[str]
    config_fingerprint: Optional[str] = None
    note_identity_version: Optional[str] = None
    policy_versions: Optional[Mapping[str, str]] = None
    continuation_history: tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True)
class EmptyManifestRecovery:
    path: Path
    manifest: IngestionManifest


def upgrade_legacy_manifest(
    raw: Mapping[str, Any],
) -> IngestionManifest:
    """Upgrade legacy unversioned manifests dynamically to the latest versioned contract."""
    if not raw:
        raise ValueError("Empty or missing manifest data")

    # Core fields validation
    for field in ["benchmark", "case_id", "ingestion_mode"]:
        if not raw.get(field):
            raise ValueError(f"Manifest missing required field: {field}")

    manifest_version = raw.get("manifest_version", 1)
    if manifest_version > 2:
        raise ValueError(f"Unsupported manifest version: {manifest_version}. Maximum supported version is 2.")
    
    # Prompt hashes alignment
    hashes = raw.get("prompt_hashes", {})
    if not isinstance(hashes, dict):
        hashes = {}
        
    return IngestionManifest(
        manifest_version=manifest_version,
        benchmark=raw.get("benchmark", ""),
        case_id=raw.get("case_id", ""),
        ingestion_mode=raw.get("ingestion_mode", ""),
        rendering_mode=raw.get("rendering_mode"),
        input_modality=raw.get("input_modality", "text"),
        pipeline_version=raw.get("pipeline_version", "unknown"),
        prompt_hashes=hashes,
        provider=raw.get("provider"),
        model=raw.get("model"),
        config_fingerprint=raw.get("config_fingerprint"),
        note_identity_version=raw.get("note_identity_version"),
        policy_versions=(
            dict(raw["policy_versions"])
            if isinstance(raw.get("policy_versions"), dict)
            else None
        ),
        continuation_history=tuple(
            dict(item) for item in raw.get("continuation_history", [])
            if isinstance(item, dict)
        ),
    )


def read_ingestion_manifest(path: Path) -> IngestionManifest:
    """Load and upgrade an ingestion manifest file."""
    if not path.exists():
        raise FileNotFoundError(f"Manifest file not found: {path}")
    try:
        content = path.read_text(encoding="utf-8")
        raw = json.loads(content)
    except Exception as e:
        raise ValueError(f"Failed to parse manifest JSON at {path}: {e}") from e
    return upgrade_legacy_manifest(raw)


def write_ingestion_manifest(
    manifest: IngestionManifest,
    path: Path,
) -> None:
    """Serialize and write an IngestionManifest to disk atomically in deterministic JSON order."""
    data = {
        "manifest_version": manifest.manifest_version,
        "benchmark": manifest.benchmark,
        "case_id": manifest.case_id,
        "ingestion_mode": manifest.ingestion_mode,
        "rendering_mode": manifest.rendering_mode,
        "input_modality": manifest.input_modality,
        "pipeline_version": manifest.pipeline_version,
        "prompt_hashes": manifest.prompt_hashes,
        "provider": manifest.provider,
        "model": manifest.model,
        "config_fingerprint": manifest.config_fingerprint,
        "note_identity_version": manifest.note_identity_version,
    }
    if manifest.policy_versions is not None:
        data["policy_versions"] = dict(manifest.policy_versions)
    if manifest.continuation_history:
        data["continuation_history"] = list(manifest.continuation_history)
    content = json.dumps(data, indent=2) + "\n"
    # Atomic write using temporary file replacement
    temp_path = path.with_suffix(".tmp")
    temp_path.write_text(content, encoding="utf-8")
    temp_path.replace(path)


def compute_config_fingerprint(config: Any) -> str:
    """Computes a deterministic hash fingerprint using recursive canonical JSON, excluding secrets."""
    import hashlib

    non_semantic_runtime_fields = {
        "api_key_count",
        "api_keys",
        "authentication_slot",
        "authentication_slot_count",
        "client_identity",
        "total_workers",
        "worker_id",
        "workers_per_key",
    }

    def canonicalize(val: Any) -> Any:
        if hasattr(val, "__dict__"):
            val = val.__dict__
        if isinstance(val, dict):
            cleaned = {}
            for k, v in val.items():
                k_lower = str(k).lower()
                if (
                    not k.startswith("_")
                    and k_lower not in non_semantic_runtime_fields
                    and not any(
                        secret_name in k_lower
                        for secret_name in ("key", "token", "secret", "url", "api")
                    )
                ):
                    cleaned[str(k)] = canonicalize(v)
            return cleaned
        elif isinstance(val, set):
            items = [canonicalize(item) for item in val]
            return sorted(
                items,
                key=lambda item: json.dumps(
                    item,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                ),
            )
        elif isinstance(val, (list, tuple)):
            return [canonicalize(item) for item in val]
        elif isinstance(val, (int, float, bool)) or val is None:
            return val
        else:
            return str(val)

    canonical_structure = canonicalize(config)
    serialized = json.dumps(canonical_structure, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]


def validate_manifest_for_resume(
    existing: IngestionManifest,
    *,
    expected_benchmark: str,
    expected_mode: str,
    expected_case_id: Optional[str] = None,
    expected_provider: Optional[str] = None,
    expected_model: Optional[str] = None,
    expected_pipeline_version: str,
    expected_hashes: Optional[Mapping[str, str]] = None,
    expected_config_fingerprint: Optional[str] = None,
    expected_note_identity_version: Optional[str] = None,
    expected_rendering_mode: Optional[str] = None,
    expected_input_modality: Optional[str] = None,
    expected_manifest_version: Optional[int] = None,
    compatible_prompt_hashes: Optional[
        Iterable[Mapping[str, str]]
    ] = None,
) -> None:
    """Validate that the existing manifest matches the expected ingestion configuration."""
    if expected_manifest_version is not None and existing.manifest_version != expected_manifest_version:
        raise ValueError(
            f"Resume rejected: mismatching manifest version (existing: {existing.manifest_version}, expected: {expected_manifest_version})"
        )
    if existing.benchmark != expected_benchmark:
        raise ValueError(
            f"Resume rejected: mismatching benchmark (existing: {existing.benchmark}, expected: {expected_benchmark})"
        )
    if existing.ingestion_mode != expected_mode:
        raise ValueError(
            f"Resume rejected: mismatching ingestion mode (existing: {existing.ingestion_mode}, expected: {expected_mode})"
        )
    if expected_case_id is not None and existing.case_id != expected_case_id:
        raise ValueError(
            f"Resume rejected: mismatching case ID (existing: {existing.case_id}, expected: {expected_case_id})"
        )
    if expected_provider is not None and existing.provider != expected_provider:
        raise ValueError(
            f"Resume rejected: mismatching provider (existing: {existing.provider}, expected: {expected_provider})"
        )
    if expected_model is not None and existing.model != expected_model:
        raise ValueError(
            f"Resume rejected: mismatching model (existing: {existing.model}, expected: {expected_model})"
        )
    if existing.pipeline_version != expected_pipeline_version:
        raise ValueError(
            f"Resume rejected: mismatching pipeline version (existing: {existing.pipeline_version}, expected: {expected_pipeline_version})"
        )
    uses_compatible_prompt_contract = any(
        existing.prompt_hashes == compatible_hashes
        for compatible_hashes in (compatible_prompt_hashes or ())
    )
    if (
        expected_hashes is not None
        and existing.prompt_hashes != expected_hashes
        and not uses_compatible_prompt_contract
    ):
        raise ValueError(
            f"Resume rejected: mismatching prompt hashes (existing: {existing.prompt_hashes}, expected: {expected_hashes})"
        )
    if (
        expected_config_fingerprint is not None
        and existing.config_fingerprint != expected_config_fingerprint
        and not uses_compatible_prompt_contract
    ):
        raise ValueError(
            f"Resume rejected: mismatching configuration fingerprint (existing: {existing.config_fingerprint}, expected: {expected_config_fingerprint})"
        )
    if expected_note_identity_version is not None and existing.note_identity_version != expected_note_identity_version:
        raise ValueError(
            f"Resume rejected: mismatching note-identity version (existing: {existing.note_identity_version}, expected: {expected_note_identity_version})"
        )
    if expected_rendering_mode is not None and existing.rendering_mode != expected_rendering_mode:
        raise ValueError(
            f"Resume rejected: mismatching rendering mode (existing: {existing.rendering_mode}, expected: {expected_rendering_mode})"
        )
    if expected_input_modality is not None and existing.input_modality != expected_input_modality:
        raise ValueError(
            f"Resume rejected: mismatching input modality (existing: {existing.input_modality}, expected: {expected_input_modality})"
        )


def preflight_all_cases_for_resume(
    cases: Iterable[Any],
    base_out_dir: Path,
    *,
    provider: str,
    model: str,
    rendering_mode: Optional[str],
    input_modality: str,
    note_identity_version: str,
    model_context_limit: int,
    model_output_limit: int,
    expected_pipeline_version: str,
    expected_mode: str,
    prompt_hashes: Mapping[str, str],
    compatible_prompt_hashes: Optional[
        Iterable[Mapping[str, str]]
    ] = None,
    expected_policy_versions: Optional[Mapping[str, str]] = None,
) -> tuple[EmptyManifestRecovery, ...]:
    """Synchronously validate manifest identity for all selected cases before worker/output start."""
    empty_manifest_recoveries: list[EmptyManifestRecovery] = []
    for case in cases:
        if not hasattr(case, "case_id"):
            continue
        case_dir = base_out_dir / case.artifact_name
        if not case_dir.exists():
            continue

        manifest_path = case_dir / "ingestion_manifest.json"

        if manifest_path.exists():
            expected_hashes = dict(prompt_hashes)

            config_data = {
                "provider": provider,
                "model": model,
                "rendering_mode": rendering_mode,
                "prompt_hashes": expected_hashes,
                "note_identity_version": note_identity_version,
                "model_context_limit": model_context_limit,
                "model_output_limit": model_output_limit,
            }
            expected_fingerprint = compute_config_fingerprint(config_data)

            if manifest_path.stat().st_size == 0:
                note_files = [
                    path
                    for path in case_dir.glob("*.md")
                    if path.is_file() and path.name != "ontology.md"
                ]
                has_resume_evidence = (
                    any((case_dir / ".ingestion_audit").rglob("*.json"))
                    or (case_dir / ".resume" / "state.tar.gz").is_file()
                )
                if note_files and not has_resume_evidence:
                    raise ValueError(
                        "Resume rejected: case "
                        f"{case.case_id} has notes and an empty manifest, but no "
                        "durable audit or resume state from which to validate them."
                    )
                manifest = IngestionManifest(
                    manifest_version=2,
                    benchmark=case.source,
                    case_id=case.case_id,
                    ingestion_mode=expected_mode,
                    rendering_mode=rendering_mode,
                    input_modality=input_modality,
                    pipeline_version=expected_pipeline_version,
                    prompt_hashes=expected_hashes,
                    provider=provider,
                    model=model,
                    config_fingerprint=expected_fingerprint,
                    note_identity_version=note_identity_version,
                    policy_versions=(
                        dict(expected_policy_versions)
                        if expected_policy_versions is not None
                        else None
                    ),
                    continuation_history=(
                        {
                            "recovery": {
                                "type": "empty_manifest_reconstructed",
                                "basis": "selected_case_and_current_run_identity",
                                "retained_existing_notes": bool(note_files),
                            }
                        },
                    ),
                )
                empty_manifest_recoveries.append(
                    EmptyManifestRecovery(path=manifest_path, manifest=manifest)
                )
            else:
                manifest = read_ingestion_manifest(manifest_path)

            validate_manifest_for_resume(
                manifest,
                expected_benchmark=case.source,
                expected_mode=expected_mode,
                expected_case_id=case.case_id,
                expected_provider=provider,
                expected_model=model,
                expected_pipeline_version=expected_pipeline_version,
                expected_hashes=expected_hashes,
                expected_config_fingerprint=expected_fingerprint,
                expected_note_identity_version=note_identity_version,
                expected_rendering_mode=rendering_mode,
                expected_input_modality=input_modality,
                expected_manifest_version=2,
                compatible_prompt_hashes=compatible_prompt_hashes,
            )
        else:
            note_files = [
                path
                for path in case_dir.glob("*.md")
                if path.is_file() and path.name != "ontology.md"
            ]
            if len(note_files) > 0:
                raise ValueError(
                    f"Resume rejected: case {case.case_id} directory has existing notes but lacks a manifest."
                )
    return tuple(empty_manifest_recoveries)


def apply_empty_manifest_recoveries(
    recoveries: Iterable[EmptyManifestRecovery],
) -> int:
    """Persist previously validated empty-manifest recovery plans atomically."""

    count = 0
    for recovery in recoveries:
        write_ingestion_manifest(recovery.manifest, recovery.path)
        count += 1
    return count


def validate_and_write_ingestion_manifest(
    *,
    case_dir: Path,
    case_id: str,
    benchmark: str,
    ingestion_mode: str,
    pipeline_version: str,
    prompt_hashes: Mapping[str, str],
    rendering_mode: str,
    input_modality: str,
    note_identity_version: str,
    provider: str,
    model: str,
    resume: bool = True,
    model_context_limit: int,
    model_output_limit: int,
    compatible_prompt_hashes: Optional[
        Iterable[Mapping[str, str]]
    ] = None,
    policy_versions: Optional[Mapping[str, str]] = None,
) -> None:
    """Validate manifest on disk for resume safety and write/overwrite ingestion manifest."""
    for field_name, value in [
        ("model_context_limit", model_context_limit),
        ("model_output_limit", model_output_limit),
    ]:
        if type(value) is not int:
            raise TypeError(
                f"validate_and_write_ingestion_manifest requires int for {field_name}, got {type(value).__name__}"
            )
        if value <= 0:
            raise ValueError(
                f"validate_and_write_ingestion_manifest requires positive integer for {field_name}, got {value}"
            )

    manifest_path = case_dir / "ingestion_manifest.json"
    has_notes = (
        len([p for p in case_dir.glob("*.md") if p.is_file() and p.name != "ontology.md"])
        > 0
    )

    config_data = {
        "provider": provider,
        "model": model,
        "rendering_mode": rendering_mode,
        "prompt_hashes": dict(prompt_hashes),
        "note_identity_version": note_identity_version,
        "model_context_limit": model_context_limit,
        "model_output_limit": model_output_limit,
    }
    expected_fingerprint = compute_config_fingerprint(config_data)

    existing_manifest: IngestionManifest | None = None
    if manifest_path.exists() and not has_notes:
        try:
            manifest = read_ingestion_manifest(manifest_path)
            existing_manifest = manifest
            if resume:
                validate_manifest_for_resume(
                    manifest,
                    expected_benchmark=benchmark,
                    expected_mode=ingestion_mode,
                    expected_case_id=case_id,
                    expected_provider=provider,
                    expected_model=model,
                    expected_pipeline_version=pipeline_version,
                    expected_hashes=prompt_hashes,
                    expected_config_fingerprint=expected_fingerprint,
                    expected_note_identity_version=note_identity_version,
                    compatible_prompt_hashes=compatible_prompt_hashes,
                )
                if manifest.rendering_mode != rendering_mode:
                    raise ValueError(
                        f"Resume rejected: case {case_id} has mismatching rendering mode "
                        f"(existing: {manifest.rendering_mode}, expected: {rendering_mode})"
                    )
                if manifest.input_modality != input_modality:
                    raise ValueError(
                        f"Resume rejected: case {case_id} has mismatching input modality "
                        f"(existing: {manifest.input_modality}, expected: {input_modality})"
                    )
        except Exception as error:
            if resume:
                raise ValueError(f"Resume rejected: {error}") from error
    if has_notes:
        if not manifest_path.exists():
            if resume:
                raise ValueError(
                    f"Resume rejected: case {case_id} has notes but lacks a manifest."
                )
            existing_mode = "incompatible"
        else:
            try:
                manifest = read_ingestion_manifest(manifest_path)
                existing_manifest = manifest
                if resume:
                    validate_manifest_for_resume(
                        manifest,
                        expected_benchmark=benchmark,
                        expected_mode=ingestion_mode,
                        expected_case_id=case_id,
                        expected_provider=provider,
                        expected_model=model,
                        expected_pipeline_version=pipeline_version,
                        expected_hashes=prompt_hashes,
                        expected_config_fingerprint=expected_fingerprint,
                        expected_note_identity_version=note_identity_version,
                        compatible_prompt_hashes=compatible_prompt_hashes,
                    )
                    if manifest.rendering_mode != rendering_mode:
                        raise ValueError(
                            f"Resume rejected: case {case_id} has mismatching rendering mode "
                            f"(existing: {manifest.rendering_mode}, expected: {rendering_mode})"
                        )
                    if manifest.input_modality != input_modality:
                        raise ValueError(
                            f"Resume rejected: case {case_id} has mismatching input modality "
                            f"(existing: {manifest.input_modality}, expected: {input_modality})"
                        )
                existing_mode = manifest.ingestion_mode
            except Exception as e:
                if resume:
                    raise ValueError(f"Resume rejected: {e}") from e
                existing_mode = "incompatible"

        if existing_mode != ingestion_mode or existing_mode == "incompatible":
            if not resume:
                for p in case_dir.glob("*.md"):
                    if p.is_file() and p.name != "ontology.md":
                        p.unlink(missing_ok=True)
                manifest_path.unlink(missing_ok=True)

    current_policy_versions = (
        dict(policy_versions) if policy_versions is not None else None
    )
    continuation_history: tuple[Mapping[str, Any], ...] = ()
    if existing_manifest is not None:
        continuation_history = existing_manifest.continuation_history
        previous_policy_versions = existing_manifest.policy_versions
        if previous_policy_versions != current_policy_versions:
            previous_entry: Mapping[str, Any] = {
                "policy_versions": (
                    dict(previous_policy_versions)
                    if previous_policy_versions is not None
                    else {"legacy_policy": "unknown"}
                )
            }
            if not continuation_history or continuation_history[-1] != previous_entry:
                continuation_history = (*continuation_history, previous_entry)

    manifest = IngestionManifest(
        manifest_version=2,
        benchmark=benchmark,
        case_id=case_id,
        ingestion_mode=ingestion_mode,
        rendering_mode=rendering_mode,
        input_modality=input_modality,
        pipeline_version=pipeline_version,
        prompt_hashes=dict(prompt_hashes),
        provider=provider,
        model=model,
        config_fingerprint=expected_fingerprint,
        note_identity_version=note_identity_version,
        policy_versions=current_policy_versions,
        continuation_history=continuation_history,
    )
    case_dir.mkdir(parents=True, exist_ok=True)
    write_ingestion_manifest(manifest, manifest_path)
