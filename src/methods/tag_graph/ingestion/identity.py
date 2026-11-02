"""Manifest identities owned by the TagGraph four-pass method."""

import hashlib


GROUP_RESOLUTION_RECOVERY_POLICY_VERSION = "pass4_recovery_v2"
MAPPING_RECOVERY_POLICY_VERSION = "pass3_mapping_recovery_v1"
MAPPING_ONTOLOGY_SELECTION_VERSION = "mapping_ontology_selection_v2"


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
        name: _prompt_hash(prompt)
        for name, prompt in prompts.selected_prompt_bundle().items()
    }


def extraction_policy_versions() -> dict[str, str]:
    """Versions that govern deterministic validation of four-pass outputs."""

    from src.methods.tag_graph.ingestion.extraction_contracts import (
        EVIDENCE_MATCHER_VERSION,
        EXTRACTION_POLICY_VERSION,
        EXTRACTION_SCHEMA_VERSION,
        REPAIR_POLICY_VERSION,
        FAILURE_RECOVERY_POLICY_VERSION,
    )
    from src.methods.tag_graph.ingestion.structured_extraction import (
        STRUCTURED_EXTRACTION_POLICY_VERSION,
    )

    return {
        "extraction_policy": EXTRACTION_POLICY_VERSION,
        "extraction_schema": EXTRACTION_SCHEMA_VERSION,
        "evidence_matcher": EVIDENCE_MATCHER_VERSION,
        "repair_policy": REPAIR_POLICY_VERSION,
        "extraction_failure_recovery": FAILURE_RECOVERY_POLICY_VERSION,
        "structured_extraction": STRUCTURED_EXTRACTION_POLICY_VERSION,
        "mapping_recovery": MAPPING_RECOVERY_POLICY_VERSION,
        "mapping_ontology_selection": MAPPING_ONTOLOGY_SELECTION_VERSION,
        "group_resolution_recovery": GROUP_RESOLUTION_RECOVERY_POLICY_VERSION,
    }


def compatible_extraction_prompt_hashes() -> tuple[dict[str, str], ...]:
    """Known four-pass prompt contracts that can safely resume."""

    from src.methods.tag_graph.ingestion import prompts

    # Experimental prompt policies must never resume from a production prompt
    # allowlist merely because they share the same pipeline implementation.
    if prompts.selected_prompt_policy() != prompts.DEFAULT_PROMPT_POLICY:
        return ()

    return (
        dict(FOUR_PASS_PROMPT_HASHES_BEFORE_RETAINED_IDS),
        dict(FOUR_PASS_PROMPT_HASHES_BEFORE_PREFERENCE_GUIDANCE),
        dict(FOUR_PASS_PROMPT_HASHES_BEFORE_SHORT_MAPPING_PROMPT),
        dict(FOUR_PASS_PROMPT_HASHES_BEFORE_FILTERED_PRUNING),
        dict(FOUR_PASS_PROMPT_HASHES_BEFORE_LIST_PRUNING),
    )
