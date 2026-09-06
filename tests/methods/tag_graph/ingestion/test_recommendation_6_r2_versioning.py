"""Gate 3 / R2 versioning contract (recommendation-6), per methodology
Part VIII Section 38-40.

These tests were originally written BEFORE the R2 Normalization prompt
change (Gate 4) landed, to pin down the exact contract Gate 4 had to
satisfy. Three of the four were genuinely red at that time and only turned
green once Gate 4 bumped FOUR_PASS_PIPELINE_VERSION from v2 to v3 (the
constant has since moved again, to v4, as the prompt-finalization round
built on top of R2 -- see test_pipeline_version_matches_live_constant):

* test_pipeline_version_matches_live_constant -- failed at the time
  (constant was still v2).
* test_v2_manifest_cannot_resume_under_bumped_pipeline_version -- failed
  at the time: with the constant still at v2, the "existing" v2 manifest
  matched "expected", so no ValueError was raised, so assertRaises failed.
* test_historical_evaluator_can_explicitly_accept_v2_pipeline_version --
  failed at the time with a TypeError: load_decision_audit() and
  _validate_audit_dict() had no expected_pipeline_version parameter at
  all yet; both hard-coded the check against the imported
  FOUR_PASS_PIPELINE_VERSION constant with no override. This was a missing
  capability, not just a stale constant -- Section 39/40 requires
  production creation/resume to validate against ONLY the current version,
  while historical evaluation must be able to accept an explicit
  supported-version set. That required a real signature change in Gate 4,
  not just a bumped constant.

The fourth (test_r2_prompt_change_alters_mapping_stage_cache_identity) was
NOT red at that time by design: it proves a property of the EXISTING,
already-correct cache-identity mechanism (identity is a pure function of
prompt text) using the actual drafted Normalization section content,
without touching prompts.py. It is a regression lock so nobody accidentally
lands a prompt change against a cache path that doesn't actually change.
Framed here explicitly as a lock-in test, not an intended-red one, rather
than force a dishonest failure to fit a uniform pattern.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

import src.methods.tag_graph.ingestion.contracts as ingestion_contracts
from src.methods.tag_graph.ingestion.cache import CasePromptCache
from src.methods.tag_graph.ingestion.decision_audit import (
    AUDIT_SCHEMA_VERSION,
    _validate_audit_dict,
    load_decision_audit,
)
from src.methods.tag_graph.ingestion.manifest import (
    IngestionManifest,
    validate_manifest_for_resume,
)
from src.methods.tag_graph.ingestion.prompts import (
    CONCEPT_MAPPING_PROMPT,
    format_concept_mapping_prompt,
)
from src.methods.tag_graph.ingestion.mapping import select_mapping_ontology

# The target identity for the live pipeline version. Matches the existing
# "four_pass_hierarchical_vN" naming convention. Originally introduced to
# verify R2's bump to v3 (Gate 4); it now tracks whatever the live constant
# currently is, since later remediations (e.g. this prompt-finalization
# round's bump to v4) build on top of R2 rather than replacing it.
EXPECTED_R2_PIPELINE_VERSION = "four_pass_hierarchical_v6"

# The frozen historical value every already-committed v2 case actually has
# on disk. Hard-coded deliberately (not read from the live constant) so this
# test keeps meaning after the constant is bumped.
HISTORICAL_V2_PIPELINE_VERSION = "four_pass_hierarchical_v2"


def test_pipeline_version_matches_live_constant():
    """Section 38: deploying changed pipeline behavior requires bumping the
    complete four-pass pipeline version. Originally written to verify R2's
    own bump to v3; now verifies the live constant matches whatever the most
    recent remediation bumped it to (v6, from the explicit-negative-tag
    policy
    round), since each remediation's version bump must build on the last."""
    assert ingestion_contracts.FOUR_PASS_PIPELINE_VERSION == EXPECTED_R2_PIPELINE_VERSION


def _minimal_manifest(*, pipeline_version: str) -> IngestionManifest:
    return IngestionManifest(
        manifest_version=2,
        benchmark="locomo",
        case_id="case_01",
        ingestion_mode="four_pass",
        rendering_mode="compact",
        input_modality="text",
        pipeline_version=pipeline_version,
        prompt_hashes={"user": "1", "assistant": "2", "mapping": "3", "pruning": "4"},
        provider="openai",
        model="gpt-4o",
        config_fingerprint="cfg123",
        note_identity_version="compact_v0",
    )


def test_v2_manifest_cannot_resume_under_bumped_pipeline_version():
    """Section 39: resume requires the exact current manifest pipeline
    version; a case committed under v2 must not silently resume as if it
    were v3."""
    existing = _minimal_manifest(pipeline_version=HISTORICAL_V2_PIPELINE_VERSION)

    with pytest.raises(ValueError, match=r"(?i)mismatching pipeline version"):
        validate_manifest_for_resume(
            existing,
            expected_benchmark="locomo",
            expected_mode="four_pass",
            expected_pipeline_version=ingestion_contracts.FOUR_PASS_PIPELINE_VERSION,
            expected_hashes={"user": "1", "assistant": "2", "mapping": "3", "pruning": "4"},
        )


def _make_v2_audit_dict() -> dict:
    return {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "pipeline_version": HISTORICAL_V2_PIPELINE_VERSION,
        "benchmark": "locomo",
        "case_id": "case_01",
        "interaction_id": "turn_1",
        "note_prefix": "2026-08-20-001-",
        "memory_worthy": False,
        "stage_status": {
            "user_concepts": "LIVE",
            "assistant_concepts": "LIVE",
            "mapping": "skip",
            "pruning": "skip",
        },
        "metrics": {"mapping": {}, "pruning": {}},
    }


def test_historical_evaluator_can_explicitly_accept_v2_pipeline_version(tmp_path: Path):
    """Section 40: historical evaluation may accept an explicit
    supported-version set, and must pass that SAME expected version to both
    load_decision_audit() AND the analyzer's direct _validate_audit_dict()
    call -- never silently falling back to whatever the current production
    FOUR_PASS_PIPELINE_VERSION happens to be. Neither function accepts an
    override today; both hard-code the check against the live constant."""
    audit = _make_v2_audit_dict()

    # Direct validator: must accept an explicit expected_pipeline_version
    # instead of only ever checking against the live production constant.
    _validate_audit_dict(audit, expected_pipeline_version=HISTORICAL_V2_PIPELINE_VERSION)

    # File-loading path: same explicit-version contract.
    audit_path = tmp_path / "audit.json"
    import json
    audit_path.write_text(json.dumps(audit), encoding="utf-8")
    loaded = load_decision_audit(
        audit_path,
        expected_benchmark="locomo",
        expected_case_id="case_01",
        expected_interaction_id="turn_1",
        expected_note_prefix="2026-08-20-001-",
        expected_pipeline_version=HISTORICAL_V2_PIPELINE_VERSION,
    )
    assert loaded["pipeline_version"] == HISTORICAL_V2_PIPELINE_VERSION


def test_r2_normalization_section_landed_and_changed_mapping_stage_cache_identity():
    """Section 38: confirms the R2 Normalization section actually landed in
    the live Pass 3 prompt, and that a prompt-text change of this kind
    necessarily changes the mapping-stage cache identity -- so historical
    cached responses generated under the pre-R2 prompt are never silently
    replayed under the new guidance. Historical (pre-R2) content is
    reconstructed locally, not re-read from prompts.py, since that file has
    already changed by the time this test runs post-Gate-4."""
    candidates = [
        {"id": "u1", "type": "fact", "category": "what", "content": "morning walk", "evidence": "morning walk"},
    ]
    selection = select_mapping_ontology("morning walk", [])
    current_prompt = format_concept_mapping_prompt(candidates, selection=selection)

    # The R2 change actually landed.
    assert "### Normalization" in current_prompt
    assert "normalized and faithful" in current_prompt.lower()

    # Reconstruct what the pre-R2 prompt looked like (Normalization section
    # removed) to prove its presence is what changes the cache identity.
    start = current_prompt.index("### Normalization")
    end = current_prompt.index("### Retrieval Distinguishability")
    pre_r2_prompt = current_prompt[:start] + current_prompt[end:]
    assert "### Normalization" not in pre_r2_prompt
    assert pre_r2_prompt != current_prompt

    cache = CasePromptCache(
        Path("/unused"),
        provider="openai",
        model="gpt-4o",
        pipeline_version=ingestion_contracts.FOUR_PASS_PIPELINE_VERSION,
        rendering_mode="compact",
    )
    identity_pre_r2 = cache.path_for(pre_r2_prompt, stage="mappings")
    identity_post_r2 = cache.path_for(current_prompt, stage="mappings")
    assert identity_pre_r2 != identity_post_r2
