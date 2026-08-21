import json
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from src.methods.tag_graph.ingestion.contracts import FOUR_PASS_PIPELINE_VERSION


FOUR_PASS_PROMPT_HASHES_BEFORE_RETAINED_IDS = {
    "user": "5d65f9fe02bf689b",
    "assistant": "3cebe4c8d89215a9",
    "mapping": "9629d96f9b266e70",
    "pruning": "d73e20ddb49f2868",
}

FOUR_PASS_PROMPT_HASHES_BEFORE_PREFERENCE_GUIDANCE = {
    "user": "5d65f9fe02bf689b",
    "assistant": "3cebe4c8d89215a9",
    "mapping": "134514732a70fd17",
    "pruning": "347df0766bbb0d7b",
}

FOUR_PASS_PROMPT_HASHES_BEFORE_SHORT_MAPPING_PROMPT = {
    "user": "fba846fbd33064cf",
    "assistant": "3cebe4c8d89215a9",
    "mapping": "134514732a70fd17",
    "pruning": "347df0766bbb0d7b",
}

FOUR_PASS_PROMPT_HASHES_BEFORE_FILTERED_PRUNING = {
    "user": "fba846fbd33064cf",
    "assistant": "3cebe4c8d89215a9",
    "mapping": "d3ed340ab26a5708",
    "pruning": "347df0766bbb0d7b",
}
FOUR_PASS_PROMPT_HASHES_BEFORE_COMPACT_ASSISTANT_PROMPT = {
    "user": "fba846fbd33064cf",
    "assistant": "3cebe4c8d89215a9",
    "mapping": "d3ed340ab26a5708",
    "pruning": "92af45cb6e09d863",
}

FOUR_PASS_PROMPT_HASHES_BEFORE_AMBIGUITY_GUIDANCE = {
    "user": "0df07eb6d380473f",
    "assistant": "66ce8553a2684e77",
    "mapping": "031e2ae8cf101eb9",
    "pruning": "6d5c647c141d6ad6",
}

FOUR_PASS_PROMPT_HASHES_BEFORE_LIST_PRUNING = {
    "user": "e311ddd3b0e4d5d4",
    "assistant": "0189254646369552",
    "mapping": "1389ffc75a7b7ba0",
    "pruning": "4bff13a60ea6858a",
}


def _prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]


def extraction_prompt_hashes() -> dict[str, str]:
    """Return fingerprints for every prompt in the four-pass pipeline."""

    from src.methods.tag_graph.ingestion import prompts

    return {
        "user": _prompt_hash(prompts.USER_CONCEPT_PROMPT),
        "assistant": _prompt_hash(prompts.ASSISTANT_CONCEPT_PROMPT),
        "mapping": _prompt_hash(prompts.CONCEPT_MAPPING_PROMPT),
        "pruning": _prompt_hash(prompts.GROUP_RESOLUTION_PROMPT),
    }


def compatible_extraction_prompt_hashes() -> tuple[dict[str, str], ...]:
    """Known prompt contracts that can safely resume into the current one."""

    return (
        dict(FOUR_PASS_PROMPT_HASHES_BEFORE_RETAINED_IDS),
        dict(FOUR_PASS_PROMPT_HASHES_BEFORE_PREFERENCE_GUIDANCE),
        dict(FOUR_PASS_PROMPT_HASHES_BEFORE_SHORT_MAPPING_PROMPT),
        dict(FOUR_PASS_PROMPT_HASHES_BEFORE_FILTERED_PRUNING),
        dict(FOUR_PASS_PROMPT_HASHES_BEFORE_LIST_PRUNING),
    )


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
    expected_pipeline_version: str = FOUR_PASS_PIPELINE_VERSION,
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
    adapter: Any,
    *,
    provider: str,
    model: str,
    rendering_mode: Optional[str],
    input_modality: str,
    note_identity_version: str,
    model_context_limit: int,
    model_output_limit: int,
    expected_pipeline_version: str = FOUR_PASS_PIPELINE_VERSION,
) -> None:
    """Synchronously validate manifest identity for all selected cases before worker/output start."""
    for case in cases:
        if not hasattr(case, "case_id"):
            continue
        case_dir = base_out_dir / adapter.output_case_name(case)
        if not case_dir.exists():
            continue

        note_files = [p for p in case_dir.glob("*.md") if p.is_file() and p.name != "ontology.md"]
        manifest_path = case_dir / "ingestion_manifest.json"

        if manifest_path.exists():
            manifest = read_ingestion_manifest(manifest_path)
            expected_hashes = extraction_prompt_hashes()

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

            validate_manifest_for_resume(
                manifest,
                expected_benchmark=case.benchmark,
                expected_mode="four-pass",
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
                compatible_prompt_hashes=None,
            )
        else:
            if len(note_files) > 0:
                raise ValueError(
                    f"Resume rejected: case {case.case_id} directory has existing notes but lacks a manifest."
                )
