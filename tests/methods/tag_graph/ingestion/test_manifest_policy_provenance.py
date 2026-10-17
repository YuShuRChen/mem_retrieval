from src.methods.tag_graph.ingestion.manifest import (
    read_ingestion_manifest,
    validate_and_write_ingestion_manifest,
)
from src.methods.tag_graph.ingestion.identity import (
    MAPPING_ONTOLOGY_SELECTION_VERSION,
    MAPPING_RECOVERY_POLICY_VERSION,
    extraction_policy_versions,
)
from src.methods.tag_graph.ingestion.structured_extraction import (
    STRUCTURED_EXTRACTION_POLICY_VERSION,
)


def _write_manifest(case_dir, policy_versions):
    validate_and_write_ingestion_manifest(
        case_dir=case_dir,
        case_id="case-1",
        benchmark="locomo",
        ingestion_mode="four-pass",
        pipeline_version="four_pass_hierarchical_v2",
        prompt_hashes={"user": "prompt-hash"},
        rendering_mode="default",
        input_modality="text",
        note_identity_version="note-v1",
        provider="provider",
        model="model",
        model_context_limit=4096,
        model_output_limit=4096,
        policy_versions=policy_versions,
    )


def test_policy_change_records_continuation_provenance(tmp_path):
    case_dir = tmp_path / "case-1"
    _write_manifest(case_dir, {"evidence_matcher": "v3"})
    (case_dir / "note.md").write_text("note", encoding="utf-8")

    _write_manifest(case_dir, {"evidence_matcher": "v4"})

    manifest = read_ingestion_manifest(case_dir / "ingestion_manifest.json")
    assert manifest.policy_versions == {"evidence_matcher": "v4"}
    assert manifest.continuation_history == (
        {"policy_versions": {"evidence_matcher": "v3"}},
    )


def test_policy_history_survives_before_the_first_note(tmp_path):
    case_dir = tmp_path / "case-1"
    _write_manifest(case_dir, {"evidence_matcher": "v3"})

    _write_manifest(case_dir, {"evidence_matcher": "v4"})

    manifest = read_ingestion_manifest(case_dir / "ingestion_manifest.json")
    assert manifest.continuation_history == (
        {"policy_versions": {"evidence_matcher": "v3"}},
    )


def test_mapping_recovery_policy_has_separate_manifest_identity():
    assert extraction_policy_versions()["mapping_recovery"] == (
        MAPPING_RECOVERY_POLICY_VERSION
    )


def test_mapping_ontology_selection_has_separate_manifest_identity():
    assert extraction_policy_versions()["mapping_ontology_selection"] == (
        MAPPING_ONTOLOGY_SELECTION_VERSION
    )


def test_structured_extraction_has_separate_manifest_identity():
    assert extraction_policy_versions()["structured_extraction"] == (
        STRUCTURED_EXTRACTION_POLICY_VERSION
    )
