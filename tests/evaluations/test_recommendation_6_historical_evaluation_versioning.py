"""Gate 3 / Section 40 end-to-end historical-evaluation versioning contract
(recommendation-6), Part VIII of the methodology.

The previous versioning test round (test_recommendation_6_r2_versioning.py)
proved load_decision_audit() and _validate_audit_dict() can each
independently accept an expected_pipeline_version override. That is
necessary but not sufficient: the evaluator calls load_decision_audit()
during filesystem scanning AND calls _validate_audit_dict() again, directly,
inside analyze_canonical_reuse_quality(). Adding a parameter to the two
low-level functions could make that narrower test pass while the real
filesystem evaluation path still never threads the explicit version through
-- silently falling back to current-only behavior at the second call site,
or accepting a sidecar whose OWN pipeline_version doesn't match its case
manifest's merely because both happen to be independently "supported".

These tests exercise the actual filesystem entry points, not the low-level
functions in isolation, per Section 40's five-step policy:

1. Read the case manifest's pipeline_version.
2. Verify it is in the supported set.
3. Load every sidecar in that case using THAT case's exact version.
4. Reject a sidecar whose own pipeline_version differs from its case
   manifest's, even if both versions are independently supported.
5. Pass that same expected version to the later direct audit-dict
   validation too.

None of this exists yet. The three behavior tests below fail today with
ImportError/AttributeError (the historical entry point doesn't exist) or
"did not raise" (default current-only rejection isn't wired to a bumped
constant yet). The fourth test is a design-constraint lock, honestly not
red today: it confirms the existing FROZEN public filesystem signatures
(join_case_records_from_filesystem, analyze_canonical_reuse_quality_from_
filesystem) do not already silently accept a historical-support parameter,
so Gate 4 is steered toward a separate explicit route rather than mutating
a frozen signature.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from datetime import date
from pathlib import Path

import pytest

from src.benchmarks.note_identity import format_note_prefix
from src.methods.tag_graph.ingestion.contracts import FOUR_PASS_PIPELINE_VERSION
from src.methods.tag_graph.ingestion.decision_audit import (
    AUDIT_SCHEMA_VERSION,
    decision_audit_path,
)
from src.methods.tag_graph.ingestion.manifest import IngestionManifest, write_ingestion_manifest
from src.evaluations.ingestion_canonical_reuse_quality import (
    CanonicalReuseQualityError,
    analyze_canonical_reuse_quality,
    analyze_canonical_reuse_quality_from_filesystem,
    join_case_records_from_filesystem,
)

# The frozen historical value every already-committed v2 case actually has
# on disk today. Hard-coded (not read from the live constant) so these
# tests keep meaning after the constant is bumped to v3 in Gate 4.
V2 = "four_pass_hierarchical_v2"
V3 = "four_pass_hierarchical_v3"


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_manifest(case_dir: Path, *, case_id: str, pipeline_version: str) -> None:
    manifest = IngestionManifest(
        manifest_version=2,
        benchmark="locomo",
        case_id=case_id,
        ingestion_mode="four_pass",
        rendering_mode="compact",
        input_modality="text",
        pipeline_version=pipeline_version,
        prompt_hashes={"user": "1", "assistant": "2", "mapping": "3", "pruning": "4"},
        provider="mock",
        model="gpt-4o",
        config_fingerprint="cfg123",
        note_identity_version="compact_v0",
    )
    write_ingestion_manifest(manifest, case_dir / "ingestion_manifest.json")


def _write_note_and_sidecar(
    case_dir: Path,
    *,
    case_id: str,
    sidecar_pipeline_version: str,
) -> None:
    prefix = format_note_prefix(date(2026, 8, 20), 1)
    (case_dir / f"{prefix}pottery.md").write_text(
        "#who:NA #what:activity/pottery_relaxing #when:NA #where:NA #why:NA\n\nContent",
        encoding="utf-8",
    )
    audit = {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "pipeline_version": sidecar_pipeline_version,
        "benchmark": "locomo",
        "case_id": case_id,
        "interaction_id": "turn_1",
        "note_prefix": prefix,
        "memory_worthy": False,
        "stage_status": {
            "user_concepts": "LIVE",
            "assistant_concepts": "LIVE",
            "mapping": "skip",
            "pruning": "skip",
        },
        "metrics": {"mapping": {}, "pruning": {}},
    }
    sidecar_path = decision_audit_path(case_dir, "turn_1")
    sidecar_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar_path.write_text(json.dumps(audit), encoding="utf-8")


def test_historical_filesystem_evaluation_accepts_v2_case_when_explicitly_supported(tmp_path: Path):
    """Section 40 steps 1-3: a case whose manifest AND sidecar both declare
    v2 must succeed through the real filesystem evaluation path when v2 is
    explicitly listed as a supported historical version -- even though
    production's live pipeline version has moved on."""
    from src.evaluations.ingestion_canonical_reuse_quality import (
        analyze_historical_canonical_reuse_quality_from_filesystem,
    )

    case_dir = tmp_path / "data_root" / "locomo" / "gpt-4o" / "case_01"
    case_dir.mkdir(parents=True, exist_ok=True)
    _write_manifest(case_dir, case_id="case_01", pipeline_version=V2)
    _write_note_and_sidecar(case_dir, case_id="case_01", sidecar_pipeline_version=V2)

    result = analyze_historical_canonical_reuse_quality_from_filesystem(
        tmp_path / "data_root",
        supported_pipeline_versions={V2},
        strict=True,
    )
    assert result["schema_version"]


def test_historical_filesystem_evaluation_rejects_manifest_sidecar_version_mismatch(tmp_path: Path):
    """Section 40 step 4: a sidecar declaring v3 inside a case whose
    manifest declares v2 must be rejected even when BOTH v2 and v3 are
    independently listed as supported -- a sidecar must match its own case
    manifest exactly, not merely belong to the supported set. This is the
    methodology's explicit example: never accept a v2 sidecar inside a v3
    case (or vice versa) just because both versions are supported somewhere."""
    from src.evaluations.ingestion_canonical_reuse_quality import (
        analyze_historical_canonical_reuse_quality_from_filesystem,
    )

    case_dir = tmp_path / "data_root" / "locomo" / "gpt-4o" / "case_01"
    case_dir.mkdir(parents=True, exist_ok=True)
    _write_manifest(case_dir, case_id="case_01", pipeline_version=V2)
    _write_note_and_sidecar(case_dir, case_id="case_01", sidecar_pipeline_version=V3)

    with pytest.raises(CanonicalReuseQualityError):
        analyze_historical_canonical_reuse_quality_from_filesystem(
            tmp_path / "data_root",
            supported_pipeline_versions={V2, V3},
            strict=True,
        )


def test_historical_filesystem_evaluation_rejects_manifest_version_not_in_supported_set(tmp_path: Path):
    """Section 40 step 2: a case manifest declaring v2 must be rejected when
    the supported set does not include v2 at all -- distinct from step 4's
    mismatch case (manifest and sidecar disagree). Here manifest and sidecar
    agree with each other; the manifest's own version is simply not
    supported by this evaluation run."""
    from src.evaluations.ingestion_canonical_reuse_quality import (
        analyze_historical_canonical_reuse_quality_from_filesystem,
    )

    case_dir = tmp_path / "data_root" / "locomo" / "gpt-4o" / "case_01"
    case_dir.mkdir(parents=True, exist_ok=True)
    _write_manifest(case_dir, case_id="case_01", pipeline_version=V2)
    _write_note_and_sidecar(case_dir, case_id="case_01", sidecar_pipeline_version=V2)

    with pytest.raises(CanonicalReuseQualityError):
        analyze_historical_canonical_reuse_quality_from_filesystem(
            tmp_path / "data_root",
            supported_pipeline_versions={V3},
            strict=True,
        )


def test_default_filesystem_evaluation_remains_current_only_and_rejects_v2(tmp_path: Path):
    """Section 39: production/default validation accepts only the current
    live pipeline version. A historical v2 case must be rejected by BOTH
    EXISTING, unmodified, frozen filesystem entry points when no explicit
    historical policy is requested -- the default must never silently
    become permissive just because a historical route exists elsewhere."""
    case_dir = tmp_path / "data_root" / "locomo" / "gpt-4o" / "case_01"
    case_dir.mkdir(parents=True, exist_ok=True)
    _write_manifest(case_dir, case_id="case_01", pipeline_version=V2)
    _write_note_and_sidecar(case_dir, case_id="case_01", sidecar_pipeline_version=V2)

    with pytest.raises(CanonicalReuseQualityError):
        join_case_records_from_filesystem(tmp_path / "data_root", strict=True)

    with pytest.raises(CanonicalReuseQualityError):
        analyze_canonical_reuse_quality_from_filesystem(
            tmp_path / "data_root",
            strict=True,
        )


def test_frozen_filesystem_signatures_do_not_accept_historical_support_parameter(tmp_path: Path):
    """Design-constraint lock (not red today by construction): the existing
    FROZEN public filesystem entry points must not themselves grow a
    supported_pipeline_versions parameter -- historical support belongs on
    a separate, explicit route (or an internal policy object), never bolted
    onto the frozen signatures other tests already pin exactly."""
    data_root = tmp_path / "data_root"
    data_root.mkdir(parents=True, exist_ok=True)

    with pytest.raises(TypeError):
        join_case_records_from_filesystem(  # type: ignore[call-arg]
            data_root, strict=True, supported_pipeline_versions={V2},
        )
    with pytest.raises(TypeError):
        analyze_canonical_reuse_quality_from_filesystem(  # type: ignore[call-arg]
            data_root, strict=True, supported_pipeline_versions={V2},
        )


def test_default_filesystem_evaluation_rejects_v2_manifest_paired_with_v3_sidecar(tmp_path: Path):
    """Section 39/40 gap fix: the default (current-only) route must validate
    the case's own MANIFEST pipeline_version, not only its sidecar. Before
    this fix, a v2 manifest paired with a (live, current) v3 sidecar passed
    silently through both frozen entry points -- only the sidecar was ever
    checked against the live constant, so the manifest itself went
    unverified. Both frozen entry points must now reject this combination."""
    case_dir = tmp_path / "data_root" / "locomo" / "gpt-4o" / "case_01"
    case_dir.mkdir(parents=True, exist_ok=True)
    _write_manifest(case_dir, case_id="case_01", pipeline_version=V2)
    _write_note_and_sidecar(case_dir, case_id="case_01", sidecar_pipeline_version=V3)

    with pytest.raises(CanonicalReuseQualityError):
        join_case_records_from_filesystem(tmp_path / "data_root", strict=True)

    with pytest.raises(CanonicalReuseQualityError):
        analyze_canonical_reuse_quality_from_filesystem(
            tmp_path / "data_root",
            strict=True,
        )


def test_analyze_canonical_reuse_quality_retains_frozen_signature_and_rejects_historical_keyword():
    """Methodology Section 9 freezes analyze_canonical_reuse_quality's public
    contract as exactly (case_records, *, sample_limit=20, strict=True).
    Historical version handling must live behind a private core, never as
    an additional keyword bolted onto this frozen public signature."""
    sig = inspect.signature(analyze_canonical_reuse_quality)
    assert list(sig.parameters.keys()) == ["case_records", "sample_limit", "strict"]
    assert sig.parameters["sample_limit"].default == 20
    assert sig.parameters["strict"].default is True

    with pytest.raises(TypeError):
        analyze_canonical_reuse_quality(  # type: ignore[call-arg]
            [], sample_limit=20, strict=True, allow_historical_pipeline_versions=True,
        )
    with pytest.raises(TypeError):
        analyze_canonical_reuse_quality(  # type: ignore[call-arg]
            [], sample_limit=20, strict=True, pipeline_version_by_case={},
        )


def _make_bare_audit_dict(*, pipeline_version: str, case_id: str = "case_01") -> dict:
    return {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "pipeline_version": pipeline_version,
        "benchmark": "locomo",
        "case_id": case_id,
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


def test_historical_direct_revalidation_uses_manifest_derived_version_not_audit_self_declared():
    """Section 40 step 5, the vulnerability this round of review caught: the
    historical route's direct second-pass _validate_audit_dict re-check must
    use the MANIFEST-derived expected version supplied by the filesystem
    scan, never the audit's own self-declared pipeline_version. An audit is
    untrusted in-memory data; it must not be able to authorize its own
    version absent independent manifest evidence. Here the audit
    self-declares v3 while the (trusted) manifest-derived map says v2 --
    if the implementation used audit["pipeline_version"] as the expected
    value, this would incorrectly validate as self-consistent and pass."""
    from src.evaluations.ingestion_canonical_reuse_quality import (
        _analyze_canonical_reuse_quality_impl,
    )

    audit = _make_bare_audit_dict(pipeline_version=V3)
    case_record = {
        "benchmark": "locomo",
        "model": "gpt-4o",
        "case_id": "case_01",
        "assignments": [],
        "audits": [audit],
    }

    with pytest.raises(CanonicalReuseQualityError):
        _analyze_canonical_reuse_quality_impl(
            [case_record],
            strict=True,
            pipeline_version_by_case={("locomo", "gpt-4o", "case_01"): V2},
        )
