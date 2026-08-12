import pytest

from src.evaluations.atant_runtime import get_four_pass_hashes
from src.evaluations.ingestion.manifest import (
    FOUR_PASS_PROMPT_HASHES_BEFORE_AMBIGUITY_GUIDANCE,
    FOUR_PASS_PROMPT_HASHES_BEFORE_LIST_PRUNING,
    IngestionManifest,
    compatible_extraction_prompt_hashes,
    validate_manifest_for_resume,
)
from src.methods.tag_graph.ingestion import prompts


def _manifest(prompt_hashes):
    return IngestionManifest(
        manifest_version=1,
        benchmark="atant",
        case_id="case-1",
        ingestion_mode="four-pass",
        rendering_mode="default",
        input_modality="text",
        pipeline_version="four_pass_hierarchical_v1",
        prompt_hashes=prompt_hashes,
        provider="dummy",
        model="dummy",
        config_fingerprint="fingerprint",
        note_identity_version="compact_v0",
    )


def test_four_pass_prompt_fingerprint_has_all_four_prompts():
    assert set(get_four_pass_hashes()) == {
        "user",
        "assistant",
        "mapping",
        "pruning",
    }


def test_assistant_prompt_change_invalidates_resume(monkeypatch):
    original_hashes = get_four_pass_hashes()
    existing = _manifest(original_hashes)
    monkeypatch.setattr(
        prompts,
        "ASSISTANT_CONCEPT_PROMPT",
        prompts.ASSISTANT_CONCEPT_PROMPT + "\nchanged",
    )
    changed_hashes = get_four_pass_hashes()

    assert changed_hashes["assistant"] != original_hashes["assistant"]
    with pytest.raises(ValueError, match="mismatching prompt hashes"):
        validate_manifest_for_resume(
            existing,
            expected_benchmark="atant",
            expected_mode="four-pass",
            expected_hashes=changed_hashes,
        )


def test_known_prompt_contract_migration_can_resume():
    legacy_hashes = {
        "user": "legacy-user",
        "assistant": "legacy-assistant",
        "mapping": "legacy-mapping",
        "pruning": "legacy-pruning",
    }
    current_hashes = {
        **legacy_hashes,
        "mapping": "current-mapping",
        "pruning": "current-pruning",
    }
    existing = _manifest(legacy_hashes)

    validate_manifest_for_resume(
        existing,
        expected_benchmark="atant",
        expected_mode="four-pass",
        expected_hashes=current_hashes,
        expected_config_fingerprint="new-fingerprint",
        compatible_prompt_hashes=(legacy_hashes,),
    )


def test_pre_ambiguity_guidance_run_can_resume_current_pipeline():
    existing = _manifest(
        FOUR_PASS_PROMPT_HASHES_BEFORE_AMBIGUITY_GUIDANCE
    )


def test_pre_list_pruning_run_can_resume_current_pipeline():
    existing = _manifest(FOUR_PASS_PROMPT_HASHES_BEFORE_LIST_PRUNING)

    validate_manifest_for_resume(
        existing,
        expected_benchmark="atant",
        expected_mode="four-pass",
        expected_hashes=get_four_pass_hashes(),
        expected_config_fingerprint="new-fingerprint",
        compatible_prompt_hashes=compatible_extraction_prompt_hashes(),
    )

    validate_manifest_for_resume(
        existing,
        expected_benchmark="atant",
        expected_mode="four-pass",
        expected_hashes=get_four_pass_hashes(),
        expected_config_fingerprint="new-fingerprint",
        compatible_prompt_hashes=compatible_extraction_prompt_hashes(),
    )


def test_unknown_prompt_contract_still_rejects_migration():
    known_legacy_hashes = {
        "user": "known-user",
        "assistant": "known-assistant",
        "mapping": "known-mapping",
        "pruning": "known-pruning",
    }
    existing = _manifest(
        {
            **known_legacy_hashes,
            "mapping": "unknown-mapping",
        }
    )

    with pytest.raises(ValueError, match="mismatching prompt hashes"):
        validate_manifest_for_resume(
            existing,
            expected_benchmark="atant",
            expected_mode="four-pass",
            expected_hashes={
                **known_legacy_hashes,
                "mapping": "current-mapping",
            },
            compatible_prompt_hashes=(known_legacy_hashes,),
        )
