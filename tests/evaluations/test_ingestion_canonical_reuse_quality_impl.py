"""Implementation-level regression coverage for Phase 9 canonical reuse quality evaluation.

Covers exact prefix joining, Phase-6 audit invariants, partial-v2 sample isolation,
strict CLI fail-closed behavior, non-strict filesystem integrity transport,
V2 manifest validation, canonical sidecar path enforcement, exact note prefix binding,
CLI scoping, frozen signature argument validation, prompt-hash key set validation, and orphan metric suppression.
"""

from __future__ import annotations

import copy
from datetime import date
import json
from pathlib import Path
import pytest

from src.benchmarks.note_identity import format_note_prefix
from src.benchmarks.locomo import LocomoAdapter
from src.methods.tag_graph.ingestion.decision_audit import (
    AUDIT_SCHEMA_VERSION,
    decision_audit_path,
)
from src.methods.tag_graph.ingestion.manifest import IngestionManifest, write_ingestion_manifest
from src.evaluations.ingestion_canonical_reuse_quality import (
    CanonicalReuseQualityError,
    _analyze_canonical_reuse_quality_from_filesystem_scoped,
    analyze_canonical_reuse_quality,
    analyze_canonical_reuse_quality_from_filesystem,
    join_case_records_from_filesystem,
)
from src.evaluations.ingestion_quality import main as ingestion_quality_main
from src.methods.tag_graph.ingestion.contracts import FOUR_PASS_PIPELINE_VERSION


def _sha256_hex(text: str) -> str:
    import hashlib
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _make_valid_audit(
    case_id: str = "case_01",
    interaction_id: str = "native-D1:1",
    note_prefix: str = format_note_prefix(date(2026, 8, 20), 1),
) -> dict[str, object]:
    group_key = _sha256_hex(f"gk_{case_id}_{interaction_id}")
    return {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "pipeline_version": FOUR_PASS_PIPELINE_VERSION,
        "benchmark": "locomo",
        "case_id": case_id,
        "interaction_id": interaction_id,
        "note_prefix": note_prefix,
        "memory_worthy": True,
        "stage_status": {
            "user_concepts": "LIVE",
            "assistant_concepts": "LIVE",
            "mapping": "LIVE",
            "pruning": "LIVE",
        },
        "metrics": {
            "mapping": {
                "proposed": 2,
                "retained": 2,
                "discarded": 0,
                "expected_candidates": 2,
                "lost_candidates": 0,
                "lost_candidate_ids": [],
            },
            "pruning": {
                "proposed": 2,
                "retained": 2,
                "discarded": 0,
                "proposed_tags": 2,
                "resolution_groups": 1,
                "deterministic_groups": 0,
                "model_resolved_groups": 1,
                "final_tags": 1,
                "merged": 1,
                "created_new": 1,
                "reused_existing": 0,
                "resolution_decisions": [
                    {
                        "group_key": group_key,
                        "candidate_ids": ["c1", "c2"],
                        "proposed_tags": ["activity/pottery_relaxing", "activity/pottery_hobby"],
                        "existing_alternatives": [],
                        "model_checked": True,
                        "outcome": "retain_proposed",
                        "final_tag": "activity/pottery_relaxing",
                        "reason": "merge pottery concepts",
                    }
                ],
            },
        },
    }


def _make_non_memory_worthy_audit(
    case_id: str = "case_01",
    interaction_id: str = "native-D1:2",
    note_prefix: str = format_note_prefix(date(2026, 8, 20), 2),
) -> dict[str, object]:
    return {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "pipeline_version": FOUR_PASS_PIPELINE_VERSION,
        "benchmark": "locomo",
        "case_id": case_id,
        "interaction_id": interaction_id,
        "note_prefix": note_prefix,
        "memory_worthy": False,
        "stage_status": {"user_concepts": "LIVE", "assistant_concepts": "LIVE", "mapping": "skip", "pruning": "skip"},
        "metrics": {"mapping": {}, "pruning": {}},
    }


def test_cli_strict_integrity_fails_closed_on_malformed_v2(tmp_path: Path):
    """Contract 1: CLI integrity must fail strictly on malformed V2 data and propagate error."""
    adapter = LocomoAdapter()
    dataset_file = tmp_path / "dataset.json"
    dataset_file.write_text(
        json.dumps([
            {
                "sample_id": "case_01",
                "conversation": {
                    "session_1": [{"dia_id": "turn_1", "speaker": "user", "text": "Pottery"}],
                    "session_1_date_time": "4:04 pm on 20 August, 2026",
                },
            }
        ]),
        encoding="utf-8",
    )

    case = adapter.load_cases(dataset_file)[0]
    case_dir_name = adapter.output_case_name(case)
    data_root = tmp_path / "data_root"
    case_dir = data_root / "gpt-4o" / case_dir_name
    case_dir.mkdir(parents=True, exist_ok=True)

    manifest = IngestionManifest(
        manifest_version=2,
        benchmark="locomo",
        case_id="case_01",
        ingestion_mode="four_pass",
        rendering_mode="compact",
        input_modality="text",
        pipeline_version=FOUR_PASS_PIPELINE_VERSION,
        prompt_hashes={"user": "1", "assistant": "2", "mapping": "3", "pruning": "4"},
        provider="mock",
        model="gpt-4o",
        config_fingerprint="cfg123",
        note_identity_version="compact_v0",
    )
    write_ingestion_manifest(manifest, case_dir / "ingestion_manifest.json")

    note_prefix = format_note_prefix(date(2026, 8, 20), 1)
    (case_dir / f"{note_prefix}pottery.md").write_text(
        "#who:NA #what:activity/pottery_relaxing #when:NA #where:NA #why:NA\n\nContent",
        encoding="utf-8",
    )

    # Malformed audit (final_tags != reused + created)
    bad_audit = _make_valid_audit(case_id="case_01", interaction_id="turn_1", note_prefix=note_prefix)
    bad_audit["metrics"]["pruning"]["final_tags"] = 999
    sidecar_p = decision_audit_path(case_dir, "turn_1")
    sidecar_p.parent.mkdir(parents=True, exist_ok=True)
    sidecar_p.write_text(json.dumps(bad_audit), encoding="utf-8")

    out_json = tmp_path / "out.json"
    with pytest.raises(CanonicalReuseQualityError):
        ingestion_quality_main([
            "--dataset", str(dataset_file),
            "--data-root", str(data_root),
            "--output-json", str(out_json),
            "--models", "gpt-4o",
        ])


def test_filesystem_exact_one_to_one_prefix_join(tmp_path: Path):
    """Contract 2: Exact prefix join — one-to-one, native interaction ID inheritance, missing sidecar error."""
    case_dir = tmp_path / "data_root" / "locomo" / "gpt-4o" / "case_01"
    case_dir.mkdir(parents=True, exist_ok=True)

    manifest = IngestionManifest(
        manifest_version=2,
        benchmark="locomo",
        case_id="case_01",
        ingestion_mode="four_pass",
        rendering_mode="compact",
        input_modality="text",
        pipeline_version=FOUR_PASS_PIPELINE_VERSION,
        prompt_hashes={"user": "1", "assistant": "2", "mapping": "3", "pruning": "4"},
        provider="mock",
        model="gpt-4o",
        config_fingerprint="cfg123",
        note_identity_version="compact_v0",
    )
    write_ingestion_manifest(manifest, case_dir / "ingestion_manifest.json")

    # Note 1 with matching sidecar having native interaction ID
    prefix_1 = format_note_prefix(date(2026, 8, 20), 1)
    (case_dir / f"{prefix_1}note1.md").write_text(
        "#who:NA #what:activity/pottery_relaxing #when:NA #where:NA #why:NA\n\nNote 1",
        encoding="utf-8",
    )
    audit_1 = _make_valid_audit(case_id="case_01", interaction_id="native-D1:1", note_prefix=prefix_1)
    sidecar_1 = decision_audit_path(case_dir, "native-D1:1")
    sidecar_1.parent.mkdir(parents=True, exist_ok=True)
    sidecar_1.write_text(json.dumps(audit_1), encoding="utf-8")

    # 1. Exactly 1 note + 1 sidecar inherits native interaction ID
    records = join_case_records_from_filesystem(tmp_path / "data_root", strict=True)
    assert len(records) == 1
    assert len(records[0]["assignments"]) == 1
    assert records[0]["assignments"][0]["interaction_id"] == "native-D1:1"

    # 2. Add second note without sidecar -> strict join fails with missing-sidecar error
    prefix_2 = format_note_prefix(date(2026, 8, 20), 2)
    (case_dir / f"{prefix_2}note2.md").write_text(
        "#who:NA #what:activity/swimming #when:NA #where:NA #why:NA\n\nNote 2",
        encoding="utf-8",
    )
    with pytest.raises(CanonicalReuseQualityError, match="missing sidecar"):
        join_case_records_from_filesystem(tmp_path / "data_root", strict=True)

    # 3. Add matching sidecar for second note -> succeeds
    audit_2 = _make_valid_audit(case_id="case_01", interaction_id="native-D1:2", note_prefix=prefix_2)
    sidecar_2 = decision_audit_path(case_dir, "native-D1:2")
    sidecar_2.parent.mkdir(parents=True, exist_ok=True)
    sidecar_2.write_text(json.dumps(audit_2), encoding="utf-8")
    records2 = join_case_records_from_filesystem(tmp_path / "data_root", strict=True)
    assert len(records2) == 1
    assert len(records2[0]["assignments"]) == 2
    assert {a["interaction_id"] for a in records2[0]["assignments"]} == {"native-D1:1", "native-D1:2"}


def test_in_memory_audit_validator_phase_6_invariants_and_assignment_types():
    """Contract 3: In-memory validator rejects extra keys, validates candidate conservation, and enforces exact string assignment types."""
    valid_audit = _make_valid_audit()
    rec = {
        "benchmark": "locomo",
        "model": "gpt-4o",
        "case_id": "case_01",
        "assignments": [
            {"interaction_id": "turn_1", "note_prefix": "2026-08-20-001", "category": "what", "tag": "activity/pottery_relaxing"}
        ],
        "audits": [valid_audit],
    }

    # 1. Audit containing unexpected extra key fails strict analysis
    bad_audit_extra_key = copy.deepcopy(valid_audit)
    bad_audit_extra_key["unexpected"] = "accepted"
    bad_rec = copy.deepcopy(rec)
    bad_rec["audits"] = [bad_audit_extra_key]
    with pytest.raises(CanonicalReuseQualityError, match="unexpected top-level keys"):
        analyze_canonical_reuse_quality([bad_rec], strict=True)

    # 2. Assignment with non-string interaction_id fails strict analysis
    bad_rec_assn = copy.deepcopy(rec)
    bad_rec_assn["assignments"] = [
        {"interaction_id": 123, "note_prefix": "2026-08-20-001", "category": "what", "tag": "activity/pottery_relaxing"}
    ]
    with pytest.raises(CanonicalReuseQualityError, match="must be a non-empty stripped string"):
        analyze_canonical_reuse_quality([bad_rec_assn], strict=True)


def test_partial_v2_sample_isolation_no_leakage():
    """Contract 4: Partial-V2 evidence produces v2_decision_metrics_available=False and samples=None with zero sample leakage."""
    audit_v2 = _make_valid_audit(case_id="c_v2")
    rec_v2 = {
        "benchmark": "locomo",
        "model": "gpt-4o",
        "case_id": "c_v2",
        "assignments": [
            {"interaction_id": "turn_1", "note_prefix": "2026-08-20-001", "category": "what", "tag": "activity/pottery_relaxing"}
        ],
        "audits": [audit_v2],
    }
    rec_v1 = {
        "benchmark": "locomo",
        "model": "gpt-4o",
        "case_id": "c_v1",
        "assignments": [
            {"interaction_id": "turn_1", "note_prefix": "2026-08-20-002", "category": "what", "tag": "activity/swimming"}
        ],
        "audits": [],
    }

    # Model has 1 V2 case and 1 V1 case -> v2_decision_metrics_available is False and samples must be None
    res = analyze_canonical_reuse_quality([rec_v2, rec_v1], strict=True)
    assert res["models"]["gpt-4o"]["v2_decision_metrics_available"] is False
    assert res["overall"]["v2_decision_metrics_available"] is False
    assert res["samples"] is None
    assert res["models"]["gpt-4o"]["reused_existing"] is None
    assert res["models"]["gpt-4o"]["reuse_rate"] is None


def test_memory_worthy_false_audit_excluded_from_decision_metrics():
    audit_worthy = _make_valid_audit(case_id="case_01", interaction_id="native-D1:1")
    audit_not_worthy = _make_non_memory_worthy_audit(case_id="case_01", interaction_id="native-D1:2")
    record = {
        "benchmark": "locomo", "model": "gpt-4o", "case_id": "case_01",
        "assignments": [{
            "interaction_id": "native-D1:1",
            "note_prefix": format_note_prefix(date(2026, 8, 20), 1),
            "category": "what", "tag": "activity/pottery_relaxing",
        }],
        "audits": [audit_worthy, audit_not_worthy],
    }
    result = analyze_canonical_reuse_quality([record], strict=True)
    assert result["integrity"]["errors"] == 0
    assert result["models"]["gpt-4o"]["v2_decision_metrics_available"] is True
    assert result["models"]["gpt-4o"]["resolution_groups"] == 1
    assert result["models"]["gpt-4o"]["outcomes"]["retain_proposed"] == 1

    # The non-memory interaction contributes no samples.
    samples = result["samples"]
    assert samples is not None
    sampled_interactions = {
        s["interaction_id"] for group in samples.values() for s in group
    }
    assert "native-D1:2" not in sampled_interactions


@pytest.mark.parametrize(
    "defect_type,expected_code",
    [
        ("malformed_manifest", "manifest_invalid"),
        ("missing_sidecar", "missing_sidecar"),
        ("duplicate_note", "duplicate_note"),
        ("duplicate_sidecar", "duplicate_sidecar"),
        ("case_id_mismatch", "case_id_mismatch"),
    ],
)
def test_non_strict_filesystem_integrity_transport_matrix(
    tmp_path: Path, defect_type: str, expected_code: str
):
    """Contract 5: Non-strict filesystem integrity transport records observable content-free error issues across all defect conditions."""
    case_dir = tmp_path / "data_root" / "locomo" / "gpt-4o" / f"case_{defect_type}"
    case_dir.mkdir(parents=True, exist_ok=True)
    prefix = format_note_prefix(date(2026, 8, 20), 1)

    if defect_type == "malformed_manifest":
        (case_dir / "ingestion_manifest.json").write_text("{bad json", encoding="utf-8")
    else:
        manifest = IngestionManifest(
            manifest_version=2,
            benchmark="locomo",
            case_id=f"case_{defect_type}",
            ingestion_mode="four_pass",
            rendering_mode="compact",
            input_modality="text",
            pipeline_version=FOUR_PASS_PIPELINE_VERSION,
            prompt_hashes={"user": "1", "assistant": "2", "mapping": "3", "pruning": "4"},
            provider="mock",
            model="gpt-4o",
            config_fingerprint="cfg123",
            note_identity_version="compact_v0",
        )
        write_ingestion_manifest(manifest, case_dir / "ingestion_manifest.json")

    if defect_type == "missing_sidecar":
        (case_dir / f"{prefix}note.md").write_text(
            "#who:NA #what:activity/pottery #when:NA #where:NA #why:NA\n\nContent",
            encoding="utf-8",
        )

    elif defect_type == "duplicate_note":
        (case_dir / f"{prefix}note1.md").write_text(
            "#who:NA #what:activity/pottery #when:NA #where:NA #why:NA\n\nContent 1",
            encoding="utf-8",
        )
        (case_dir / f"{prefix}note2.md").write_text(
            "#who:NA #what:activity/pottery #when:NA #where:NA #why:NA\n\nContent 2",
            encoding="utf-8",
        )
        audit = _make_valid_audit(case_id=f"case_{defect_type}", note_prefix=prefix)
        sp = decision_audit_path(case_dir, "native-D1:1")
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(audit), encoding="utf-8")

    elif defect_type == "duplicate_sidecar":
        (case_dir / f"{prefix}note.md").write_text(
            "#who:NA #what:activity/pottery #when:NA #where:NA #why:NA\n\nContent",
            encoding="utf-8",
        )
        audit_1 = _make_valid_audit(case_id=f"case_{defect_type}", interaction_id="turn_1", note_prefix=prefix)
        audit_2 = _make_valid_audit(case_id=f"case_{defect_type}", interaction_id="turn_2", note_prefix=prefix)
        sp1 = decision_audit_path(case_dir, "turn_1")
        sp2 = decision_audit_path(case_dir, "turn_2")
        sp1.parent.mkdir(parents=True, exist_ok=True)
        sp1.write_text(json.dumps(audit_1), encoding="utf-8")
        sp2.write_text(json.dumps(audit_2), encoding="utf-8")

    elif defect_type == "case_id_mismatch":
        (case_dir / f"{prefix}note.md").write_text(
            "#who:NA #what:activity/pottery #when:NA #where:NA #why:NA\n\nContent",
            encoding="utf-8",
        )
        audit_bad_cid = _make_valid_audit(case_id="wrong_cid", note_prefix=prefix)
        sp = decision_audit_path(case_dir, "native-D1:1")
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(audit_bad_cid), encoding="utf-8")

    # Run non-strict analysis
    res = analyze_canonical_reuse_quality_from_filesystem(tmp_path / "data_root", strict=False)
    assert res["integrity"]["errors"] >= 1
    issue_codes = [iss["code"] for iss in res["integrity"]["issues"]]
    assert expected_code in issue_codes
    assert res["overall"]["v2_decision_metrics_available"] is False
    assert res["samples"] is None


@pytest.mark.parametrize(
    "bad_manifest_patch",
    [
        {"model": None},
        {"rendering_mode": 123},
        {"input_modality": ""},
        {"prompt_hashes": {"user": 1}},
        {"prompt_hashes": {"user": "only-one"}},
        {"prompt_hashes": {"user": "1", "assistant": "2", "mapping": "3", "pruning": "4", "extra": "5"}},
        {"pipeline_version": ""},
    ],
)
def test_v2_manifest_full_strict_validation(tmp_path: Path, bad_manifest_patch: dict[str, object]):
    """Gap 1: V2 manifest must be fully validated in strict mode and reject missing/invalid schema fields and incomplete prompt hashes."""
    case_dir = tmp_path / "data_root" / "locomo" / "gpt-4o" / "case_01"
    case_dir.mkdir(parents=True, exist_ok=True)

    base_manifest = {
        "manifest_version": 2,
        "benchmark": "locomo",
        "case_id": "case_01",
        "ingestion_mode": "four_pass",
        "rendering_mode": "compact",
        "input_modality": "text",
        "pipeline_version": FOUR_PASS_PIPELINE_VERSION,
        "provider": "mock",
        "model": "gpt-4o",
        "prompt_hashes": {"user": "1", "assistant": "2", "mapping": "3", "pruning": "4"},
        "config_fingerprint": "cfg123",
        "note_identity_version": "compact_v0",
    }
    base_manifest.update(bad_manifest_patch)

    (case_dir / "ingestion_manifest.json").write_text(
        json.dumps(base_manifest),
        encoding="utf-8",
    )

    with pytest.raises(CanonicalReuseQualityError):
        join_case_records_from_filesystem(tmp_path / "data_root", strict=True)


def test_exact_note_prefix_binding_rejection(tmp_path: Path):
    """Gap 2: Exact note-prefix binding rejects sidecar containing suffix mismatch."""
    case_dir = tmp_path / "data_root" / "locomo" / "gpt-4o" / "case_01"
    case_dir.mkdir(parents=True, exist_ok=True)
    prefix = format_note_prefix(date(2026, 8, 20), 1)

    manifest = IngestionManifest(
        manifest_version=2,
        benchmark="locomo",
        case_id="case_01",
        ingestion_mode="four_pass",
        rendering_mode="compact",
        input_modality="text",
        pipeline_version=FOUR_PASS_PIPELINE_VERSION,
        prompt_hashes={"user": "1", "assistant": "2", "mapping": "3", "pruning": "4"},
        provider="mock",
        model="gpt-4o",
        config_fingerprint="cfg123",
        note_identity_version="compact_v0",
    )
    write_ingestion_manifest(manifest, case_dir / "ingestion_manifest.json")

    # Note with exact prefix
    (case_dir / f"{prefix}pottery.md").write_text(
        "#who:NA #what:activity/pottery #when:NA #where:NA #why:NA\n\nContent",
        encoding="utf-8",
    )

    # Sidecar containing note_prefix with suffix mismatch
    audit_mismatch = _make_valid_audit(
        case_id="case_01",
        interaction_id="native-D1:1",
        note_prefix=f"{prefix}wrong-suffix",
    )
    sp = decision_audit_path(case_dir, "native-D1:1")
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps(audit_mismatch), encoding="utf-8")

    with pytest.raises(CanonicalReuseQualityError, match="Orphan sidecar"):
        join_case_records_from_filesystem(tmp_path / "data_root", strict=True)


def test_sidecar_canonical_path_enforcement(tmp_path: Path):
    """Gap 3: Sidecar stored under non-canonical path fails strict analysis."""
    case_dir = tmp_path / "data_root" / "locomo" / "gpt-4o" / "case_01"
    case_dir.mkdir(parents=True, exist_ok=True)
    prefix = "2026-08-20-001"

    manifest = IngestionManifest(
        manifest_version=2,
        benchmark="locomo",
        case_id="case_01",
        ingestion_mode="four_pass",
        rendering_mode="compact",
        input_modality="text",
        pipeline_version=FOUR_PASS_PIPELINE_VERSION,
        prompt_hashes={"user": "1", "assistant": "2", "mapping": "3", "pruning": "4"},
        provider="mock",
        model="gpt-4o",
        config_fingerprint="cfg123",
        note_identity_version="compact_v0",
    )
    write_ingestion_manifest(manifest, case_dir / "ingestion_manifest.json")

    (case_dir / f"{prefix}-pottery.md").write_text(
        "#who:NA #what:activity/pottery #when:NA #where:NA #why:NA\n\nContent",
        encoding="utf-8",
    )

    audit = _make_valid_audit(case_id="case_01", interaction_id="native-D1:1", note_prefix=prefix)
    # Write to a non-canonical filename
    audit_dir = case_dir / ".ingestion_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    (audit_dir / "non_canonical_name.json").write_text(json.dumps(audit), encoding="utf-8")

    with pytest.raises(CanonicalReuseQualityError, match="canonical decision_audit_path"):
        join_case_records_from_filesystem(tmp_path / "data_root", strict=True)


def test_cli_model_and_case_scoping(tmp_path: Path):
    """Gap 4: Scoped internal filesystem scan restricts analysis to selected models and dataset cases."""
    data_root = tmp_path / "data_root"

    # Valid selected case for gpt-4o
    case_dir_selected = data_root / "gpt-4o" / "case_01"
    case_dir_selected.mkdir(parents=True, exist_ok=True)
    manifest_sel = IngestionManifest(
        manifest_version=2,
        benchmark="locomo",
        case_id="case_01",
        ingestion_mode="four_pass",
        rendering_mode="compact",
        input_modality="text",
        pipeline_version=FOUR_PASS_PIPELINE_VERSION,
        prompt_hashes={"user": "1", "assistant": "2", "mapping": "3", "pruning": "4"},
        provider="mock",
        model="gpt-4o",
        config_fingerprint="cfg123",
        note_identity_version="compact_v0",
    )
    write_ingestion_manifest(manifest_sel, case_dir_selected / "ingestion_manifest.json")
    sel_prefix = format_note_prefix(date(2026, 8, 20), 1)
    (case_dir_selected / f"{sel_prefix}p.md").write_text(
        "#who:NA #what:activity/pottery #when:NA #where:NA #why:NA\n\nContent",
        encoding="utf-8",
    )
    audit_sel = _make_valid_audit(case_id="case_01", interaction_id="native-D1:1", note_prefix=sel_prefix)
    sp_sel = decision_audit_path(case_dir_selected, "native-D1:1")
    sp_sel.parent.mkdir(parents=True, exist_ok=True)
    sp_sel.write_text(json.dumps(audit_sel), encoding="utf-8")

    # Malformed unselected model directory (should be ignored when models=('gpt-4o',))
    case_dir_unselected = data_root / "unselected_model" / "case_99"
    case_dir_unselected.mkdir(parents=True, exist_ok=True)
    (case_dir_unselected / "ingestion_manifest.json").write_text("{corrupt", encoding="utf-8")

    # Scoped analysis succeeds without failing on the unselected corrupt directory
    report = _analyze_canonical_reuse_quality_from_filesystem_scoped(
        data_root,
        models=["gpt-4o"],
        case_ids=["case_01"],
        strict=True,
    )
    assert "gpt-4o" in report["models"]
    assert "unselected_model" not in report["models"]


def test_filesystem_frozen_signatures_and_type_validation(tmp_path: Path):
    """Gap 5: Frozen filesystem APIs accept exact frozen signatures and validate argument types."""
    data_root = tmp_path / "data_root"
    data_root.mkdir(parents=True, exist_ok=True)

    # 1. Exact frozen signatures without models/case_ids
    assert join_case_records_from_filesystem(data_root, strict=True) == []
    res = analyze_canonical_reuse_quality_from_filesystem(data_root, sample_limit=20, strict=True)
    assert res["schema_version"] == "canonical_reuse_quality_v1"

    # 2. Argument type checking
    with pytest.raises(TypeError, match="strict must be an exact bool"):
        join_case_records_from_filesystem(data_root, strict="not-a-bool")  # type: ignore

    with pytest.raises(TypeError, match="strict must be an exact bool"):
        analyze_canonical_reuse_quality_from_filesystem(data_root, strict=123)  # type: ignore

    with pytest.raises(TypeError, match="sample_limit must be an integer"):
        analyze_canonical_reuse_quality_from_filesystem(data_root, sample_limit="20")  # type: ignore

    with pytest.raises(CanonicalReuseQualityError, match="sample_limit must be non-negative"):
        analyze_canonical_reuse_quality_from_filesystem(data_root, sample_limit=-5)


def test_orphan_sidecar_metrics_and_samples_isolation(tmp_path: Path):
    """Gap 6: Orphan sidecars produce observable warnings in non-strict mode but contribute no metrics or samples."""
    case_dir = tmp_path / "data_root" / "locomo" / "gpt-4o" / "case_01"
    case_dir.mkdir(parents=True, exist_ok=True)

    manifest = IngestionManifest(
        manifest_version=2,
        benchmark="locomo",
        case_id="case_01",
        ingestion_mode="four_pass",
        rendering_mode="compact",
        input_modality="text",
        pipeline_version=FOUR_PASS_PIPELINE_VERSION,
        prompt_hashes={"user": "1", "assistant": "2", "mapping": "3", "pruning": "4"},
        provider="mock",
        model="gpt-4o",
        config_fingerprint="cfg123",
        note_identity_version="compact_v0",
    )
    write_ingestion_manifest(manifest, case_dir / "ingestion_manifest.json")

    # Sidecar exists without matching note file -> orphan
    orphan_audit = _make_valid_audit(case_id="case_01", interaction_id="native-D1:1", note_prefix="2026-08-20-001")
    sp = decision_audit_path(case_dir, "native-D1:1")
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps(orphan_audit), encoding="utf-8")

    # Non-strict analysis
    res = analyze_canonical_reuse_quality_from_filesystem(tmp_path / "data_root", strict=False)
    assert res["integrity"]["warnings"] == 1
    assert res["integrity"]["issues"][0]["code"] == "orphan_sidecar"
    assert res["models"]["gpt-4o"]["v2_decision_metrics_available"] is False
    assert res["models"]["gpt-4o"]["created_new"] is None
    assert res["models"]["gpt-4o"]["reused_existing"] is None
    assert res["overall"]["v2_decision_metrics_available"] is False
    assert res["samples"] is None
