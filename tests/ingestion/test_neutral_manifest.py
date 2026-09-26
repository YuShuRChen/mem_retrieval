"""The neutral manifest reader must stay opaque to method-specific identity."""

import json
from pathlib import Path

import pytest

from src.ingestion.manifest import (
    IngestionManifest,
    read_ingestion_manifest,
    upgrade_legacy_manifest,
)


def test_envelope_exposes_only_neutral_fields():
    fields = set(IngestionManifest.__dataclass_fields__)
    assert fields == {
        "manifest_version",
        "source",
        "case_id",
        "method",
        "provider",
        "model",
        "source_identity",
        "method_identity",
        "continuation_history",
    }


def test_v1_manifest_translates_into_opaque_mappings():
    manifest = upgrade_legacy_manifest(
        {
            "benchmark": "longmemeval",
            "case_id": "case-1",
            "ingestion_mode": "four-pass",
            "provider": "openai",
            "model": "gpt-4o",
        }
    )
    assert manifest.manifest_version == 1
    assert manifest.source == "longmemeval"
    assert manifest.method == "four-pass"
    assert manifest.source_identity == {
        "rendering_mode": None,
        "input_modality": "text",
        "note_identity_version": None,
    }
    assert manifest.method_identity == {
        "pipeline_version": "unknown",
        "prompt_hashes": {},
        "config_fingerprint": None,
    }


def test_v2_manifest_translates_pipeline_and_prompt_identity(tmp_path: Path):
    raw = {
        "manifest_version": 2,
        "benchmark": "locomo",
        "case_id": "conv-30",
        "ingestion_mode": "four-pass",
        "rendering_mode": "speaker_caption",
        "input_modality": "caption-augmented-text",
        "pipeline_version": "four_pass_hierarchical_v2",
        "prompt_hashes": {"user": "h1", "mapping": "h2"},
        "provider": "openai",
        "model": "qwen3-small",
        "config_fingerprint": "abc123",
        "note_identity_version": "compact_v0",
    }
    path = tmp_path / "ingestion_manifest.json"
    path.write_text(json.dumps(raw), encoding="utf-8")

    manifest = read_ingestion_manifest(path)

    assert manifest.manifest_version == 2
    assert manifest.source == "locomo"
    assert manifest.case_id == "conv-30"
    assert manifest.method == "four-pass"
    assert manifest.provider == "openai"
    assert manifest.model == "qwen3-small"
    assert manifest.source_identity == {
        "rendering_mode": "speaker_caption",
        "input_modality": "caption-augmented-text",
        "note_identity_version": "compact_v0",
    }
    assert manifest.method_identity == {
        "pipeline_version": "four_pass_hierarchical_v2",
        "prompt_hashes": {"user": "h1", "mapping": "h2"},
        "config_fingerprint": "abc123",
    }


def test_v2_manifest_keeps_policy_versions_out_of_strict_evaluation_identity(tmp_path: Path):
    path = tmp_path / "ingestion_manifest.json"
    path.write_text(json.dumps({
        "manifest_version": 2,
        "benchmark": "locomo",
        "case_id": "conv-30",
        "ingestion_mode": "four-pass",
        "policy_versions": {"evidence_matcher": "v4"},
        "continuation_history": [
            {"policy_versions": {"evidence_matcher": "v3"}},
        ],
    }), encoding="utf-8")

    manifest = read_ingestion_manifest(path)

    assert "policy_versions" not in manifest.method_identity
    assert manifest.continuation_history == (
        {"policy_versions": {"evidence_matcher": "v3"}},
    )


def test_no_top_level_method_specific_attributes_leak_through():
    manifest = upgrade_legacy_manifest(
        {
            "benchmark": "atant",
            "case_id": "case-1",
            "ingestion_mode": "four-pass",
            "pipeline_version": "four_pass_hierarchical_v2",
            "prompt_hashes": {"user": "h1"},
        }
    )
    for leaked in ("pipeline_version", "prompt_hashes", "config_fingerprint", "note_identity_version", "rendering_mode", "input_modality"):
        assert not hasattr(manifest, leaked)


def test_v3_native_envelope_is_read_directly():
    manifest = upgrade_legacy_manifest(
        {
            "manifest_version": 3,
            "source": "locomo",
            "case_id": "conv-30",
            "method": "some-future-method",
            "provider": "openai",
            "model": "some-model",
            "source_identity": {"rendering_mode": "speaker_caption"},
            "method_identity": {"config_version": "v1"},
        }
    )
    assert manifest.manifest_version == 3
    assert manifest.source == "locomo"
    assert manifest.case_id == "conv-30"
    assert manifest.method == "some-future-method"
    assert manifest.provider == "openai"
    assert manifest.model == "some-model"
    assert manifest.source_identity == {"rendering_mode": "speaker_caption"}
    assert manifest.method_identity == {"config_version": "v1"}


def test_v3_native_envelope_requires_neutral_fields():
    with pytest.raises(ValueError, match="Manifest missing required field: method"):
        upgrade_legacy_manifest(
            {
                "manifest_version": 3,
                "source": "locomo",
                "case_id": "conv-30",
            }
        )


def test_v3_native_envelope_never_falls_back_to_legacy_field_names():
    """A native v3 manifest must not be silently reinterpreted as legacy."""
    with pytest.raises(ValueError, match="Manifest missing required field: source"):
        upgrade_legacy_manifest(
            {
                "manifest_version": 3,
                "benchmark": "atant",
                "case_id": "case-1",
                "ingestion_mode": "four-pass",
            }
        )


def test_rejects_manifest_version_above_three():
    with pytest.raises(ValueError, match="Unsupported manifest version"):
        upgrade_legacy_manifest(
            {
                "manifest_version": 4,
                "source": "atant",
                "case_id": "case-1",
                "method": "four-pass",
            }
        )
