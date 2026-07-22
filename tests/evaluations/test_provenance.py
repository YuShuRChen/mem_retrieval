import json
import pytest
from pathlib import Path

from src.evaluations.benchmarking.provenance import (
    resolve_corpus_provenance,
    CorpusProvenance,
)


def test_provenance_resolution(tmp_path):
    case1 = tmp_path / "case1"
    case2 = tmp_path / "case2"
    case1.mkdir()
    case2.mkdir()

    # 1. No manifests, default fallback
    prov = resolve_corpus_provenance(case_dirs=[case1, case2], benchmark="longmemeval")
    assert prov.benchmark == "longmemeval"
    assert prov.ingestion_mode == "unknown"
    assert prov.source == "unknown"

    prov_atant = resolve_corpus_provenance(case_dirs=[case1, case2], benchmark="atant")
    assert prov_atant.ingestion_mode == "legacy"
    assert prov_atant.source == "legacy_fallback"

    # 2. Manifest exists
    manifest1 = {
        "benchmark": "longmemeval",
        "case_id": "case1",
        "ingestion_mode": "four-pass",
        "provider": "gemini",
        "model": "gemini-flash",
        "pipeline_version": "v1",
        "prompt_hashes": {"user": "123"},
    }
    manifest2 = dict(manifest1, case_id="case2")
    (case1 / "ingestion_manifest.json").write_text(json.dumps(manifest1))
    (case2 / "ingestion_manifest.json").write_text(json.dumps(manifest2))

    prov = resolve_corpus_provenance(case_dirs=[case1, case2], benchmark="longmemeval")
    assert prov.ingestion_mode == "four-pass"
    assert prov.provider == "gemini"
    assert prov.model == "gemini-flash"
    assert prov.pipeline_version == "v1"
    assert prov.prompt_hashes == {"user": "123"}
    assert prov.source == "manifest"

    # 3. Explicit override matches manifest
    prov = resolve_corpus_provenance(
        case_dirs=[case1, case2],
        benchmark="longmemeval",
        explicit_ingestion_mode="four-pass"
    )
    assert prov.ingestion_mode == "four-pass"

    # 4. Explicit override conflicts with manifest
    with pytest.raises(ValueError, match="conflicts with manifest mode"):
        resolve_corpus_provenance(
            case_dirs=[case1, case2],
            benchmark="longmemeval",
            explicit_ingestion_mode="legacy"
        )

    # 5. Mixed benchmarks in manifests
    manifest_mixed = {
        "benchmark": "atant",
        "case_id": "case2",
        "ingestion_mode": "four-pass",
    }
    (case2 / "ingestion_manifest.json").write_text(json.dumps(manifest_mixed))
    with pytest.raises(ValueError, match="does not match selected benchmark"):
        resolve_corpus_provenance(case_dirs=[case1, case2], benchmark="longmemeval")
