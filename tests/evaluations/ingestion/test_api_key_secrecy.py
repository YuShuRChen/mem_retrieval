import json
from dataclasses import asdict

from src.evaluations.benchmarking.runtime_contracts import CaseRunSummary
from src.evaluations.ingestion.artifacts import IngestionArtifactWriter
from src.evaluations.ingestion.cache import CasePromptCache
from src.evaluations.ingestion.manifest import (
    IngestionManifest,
    compute_config_fingerprint,
    write_ingestion_manifest,
)


def test_explicit_api_key_is_absent_from_ingestion_outputs(tmp_path):
    api_key = "SECRET_STAGE0_API_KEY"
    logs = ["Starting case c1", "Ingestion completed"]
    configuration = {
        "provider": "openai",
        "model": "test-model",
        "api_key": api_key,
    }
    manifest = IngestionManifest(
        manifest_version=2,
        benchmark="longmemeval",
        case_id="c1",
        ingestion_mode="four-pass",
        rendering_mode="default",
        input_modality="text",
        pipeline_version="test-v1",
        prompt_hashes={"user": "hash"},
        provider="openai",
        model="test-model",
        config_fingerprint=compute_config_fingerprint(configuration),
    )
    manifest_path = tmp_path / "ingestion_manifest.json"
    write_ingestion_manifest(manifest, manifest_path)

    cache = CasePromptCache(
        tmp_path,
        provider="openai",
        model="test-model",
        pipeline_version="test-v1",
        rendering_mode="default",
    )
    cache_path = cache.put(
        "safe prompt",
        text='{"concepts": []}',
        date="2026-07-24",
        prompt_tokens=2,
        completion_tokens=3,
        stage="concepts",
    )
    artifact_path = IngestionArtifactWriter(
        tmp_path,
        time_ns_fn=lambda: 1,
    ).save_failed_response(
        cache_path=cache_path,
        attempt=1,
        text='{"malformed": true}',
    )
    summary = CaseRunSummary(
        total_cases=1,
        succeeded_cases=1,
        failed_cases=0,
        skipped_interactions=0,
        processed_interactions=1,
        metrics={"structural_failures_total": 0},
    )
    error = ValueError("provider configuration failed")

    serialized_surfaces = [
        *logs,
        json.dumps(asdict(summary), default=str),
        str(error),
    ]
    for path in (manifest_path, cache_path, artifact_path):
        serialized_surfaces.extend((str(path), path.read_text(encoding="utf-8")))

    assert all(api_key not in surface for surface in serialized_surfaces)
