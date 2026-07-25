import pytest

from src.evaluations.atant_runtime import get_four_pass_hashes
from src.evaluations.ingestion.manifest import (
    IngestionManifest,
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
