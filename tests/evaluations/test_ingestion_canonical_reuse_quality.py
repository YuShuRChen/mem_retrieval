"""Phase 9 Group-Resolution Ingestion-Quality Evaluation Behavior Tests.

Validates the complete evaluation contract for canonical tag reuse and group
resolution quality, including structural measures, ratio-of-sums aggregation,
review queues, outcome sampling, v1/v2 integrity, filesystem joining, privacy,
and rendering authority.
"""

from __future__ import annotations

import copy
from datetime import date, datetime
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence
from unittest.mock import patch
import pytest

from src.benchmarks.contracts import (
    BenchmarkCase,
    BenchmarkInteraction,
)
from src.benchmarks.note_identity import format_note_prefix
from src.benchmarks.locomo import LocomoAdapter
from src.methods.tag_graph.ingestion.decision_audit import (
    AUDIT_SCHEMA_VERSION,
    DecisionAuditError,
    build_decision_audit,
    decision_audit_path,
    load_decision_audit,
    write_decision_audit_atomic,
)
from src.benchmarks.locomo_rendering import LocomoInteractionRenderer
from src.benchmarks.ingestion_profiles import render_interaction_messages
from src.methods.tag_graph.ingestion.formatting import build_stored_note_text
from src.ingestion.manifest import IngestionManifest
from src.methods.tag_graph.canonical import NA
from src.methods.tag_graph.ingestion.canonical_reuse import (
    CANONICAL_ROOT_ALIASES,
    CanonicalTagPairMatch,
    compare_canonical_tag_pair,
)
from src.methods.tag_graph.ingestion.contracts import (
    FOUR_PASS_PIPELINE_VERSION,
)
from src.methods.tag_graph.notes import parse_note


def _sha256_hex(text: str) -> str:
    """Generate a deterministic valid 64-character lowercase hex key."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _make_audit_dict(
    *,
    benchmark: str = "locomo",
    case_id: str = "case_01",
    interaction_id: str = "turn_1",
    note_prefix: str = "2026-08-20-001",
    retained_candidates: int = 2,
    discarded_candidates: int = 0,
    created_new: int = 1,
    reused_existing: int = 1,
    resolution_groups: int = 2,
    deterministic_groups: int = 1,
    model_resolved_groups: int = 1,
    final_tags: int = 2,
    merged: int = 0,
    decisions: Sequence[Mapping[str, object]] | None = None,
) -> dict[str, object]:
    """Helper to build a 100% valid Phase-6 decision audit dictionary with valid 64-char keys and invariants."""
    if decisions is None:
        decisions = [
            {
                "group_key": _sha256_hex(f"{case_id}_{interaction_id}_g1"),
                "candidate_ids": ["u1"],
                "proposed_tags": ["activity/pottery_calming"],
                "existing_alternatives": ["activity/pottery_relaxing"],
                "outcome": "reuse_existing",
                "final_tag": "activity/pottery_relaxing",
                "model_checked": True,
                "reason": "pottery calming relates to pottery relaxing",
            },
            {
                "group_key": _sha256_hex(f"{case_id}_{interaction_id}_g2"),
                "candidate_ids": ["u2"],
                "proposed_tags": ["activity/origami_folding"],
                "existing_alternatives": [],
                "outcome": "isolated_new",
                "final_tag": "activity/origami_folding",
                "model_checked": False,
                "reason": "isolated new concept",
            },
        ]
    return build_decision_audit(
        benchmark=benchmark,
        case_id=case_id,
        interaction_id=interaction_id,
        note_prefix=note_prefix,
        memory_worthy=True,
        stage_status={
            "user_concepts": "LIVE",
            "assistant_concepts": "skip",
            "mapping": "LIVE",
            "pruning": "LIVE",
        },
        metrics={
            "mapping": {
                "proposed": retained_candidates + discarded_candidates,
                "retained": retained_candidates,
                "discarded": discarded_candidates,
                "expected_candidates": retained_candidates + discarded_candidates,
                "lost_candidates": 0,
                "lost_candidate_ids": [],
            },
            "pruning": {
                "proposed": retained_candidates,
                "retained": retained_candidates,
                "discarded": 0,
                "proposed_tags": retained_candidates,
                "resolution_groups": resolution_groups,
                "deterministic_groups": deterministic_groups,
                "model_resolved_groups": model_resolved_groups,
                "final_tags": final_tags,
                "merged": merged,
                "reused_existing": reused_existing,
                "created_new": created_new,
                "resolution_decisions": list(decisions),
            },
        },
    )


def _make_case_record(
    *,
    benchmark: str = "locomo",
    model: str = "gpt-4o",
    case_id: str = "case_01",
    assignments: Sequence[Mapping[str, str]] | None = None,
    audits: Sequence[Mapping[str, object]] | None = None,
) -> dict[str, object]:
    """Helper to construct a validated case record."""
    if assignments is None:
        assignments = [
            {
                "interaction_id": "turn_1",
                "note_prefix": "2026-08-20-001",
                "category": "what",
                "tag": "activity/pottery_relaxing",
            },
            {
                "interaction_id": "turn_1",
                "note_prefix": "2026-08-20-001",
                "category": "what",
                "tag": "activity/origami_folding",
            },
        ]
    if audits is None:
        audits = [_make_audit_dict(benchmark=benchmark, case_id=case_id, interaction_id="turn_1")]
    return {
        "benchmark": benchmark,
        "model": model,
        "case_id": case_id,
        "assignments": list(assignments),
        "audits": list(audits),
    }


def test_capacity_retention_is_counted_and_sampled_as_retained_proposed():
    from src.evaluations.ingestion_canonical_reuse_quality import (
        analyze_canonical_reuse_quality,
    )

    decision = {
        "group_key": _sha256_hex("capacity-fallback"),
        "candidate_ids": ["u1", "u2"],
        "proposed_tags": ["activity/pottery_calming"],
        "existing_alternatives": [],
        "outcome": "capacity_retained_proposed",
        "final_tag": "activity/pottery_calming",
        "model_checked": False,
        "reason": "capacity fallback retained proposed tag activity/pottery_calming",
    }
    audit = _make_audit_dict(
        retained_candidates=2,
        created_new=1,
        reused_existing=0,
        resolution_groups=1,
        deterministic_groups=1,
        model_resolved_groups=0,
        merged=1,
        final_tags=1,
        decisions=[decision],
    )
    record = _make_case_record(
        assignments=[
            {
                "interaction_id": "turn_1",
                "note_prefix": "2026-08-20-001",
                "category": "what",
                "tag": "activity/pottery_calming",
            },
            {
                "interaction_id": "turn_1",
                "note_prefix": "2026-08-20-002",
                "category": "what",
                "tag": "activity/pottery_calming",
            },
        ],
        audits=[audit],
    )

    result = analyze_canonical_reuse_quality([record], strict=True)

    assert result["models"]["gpt-4o"]["outcomes"][
        "capacity_retained_proposed"
    ] == 1
    assert result["samples"]["retained_proposed"] == [{
        "benchmark": "locomo",
        "model": "gpt-4o",
        "case_id": "case_01",
        "interaction_id": "turn_1",
        "group_number": 1,
        "candidate_ids": ["u1", "u2"],
        "proposed_tags": ["activity/pottery_calming"],
        "outcome": "capacity_retained_proposed",
        "final_tag": "activity/pottery_calming",
        "reason": "capacity fallback retained proposed tag activity/pottery_calming",
    }]
    assert result["samples"]["model_merges"] == []
    assert result["samples"]["model_splits"] == []
    assert result["samples"]["protected_distinction_splits"] == []


# ==============================================================================
# Fixture Conformance Test (Green without production implementation)
# ==============================================================================

def test_phase9_synthetic_fixtures_conform_to_production_contracts(tmp_path: Path):
    """Verify that ALL synthetic audit fixture generators and notes strictly conform to production validation and storage contracts."""
    # 1. Standard 2-group audit
    audit1 = _make_audit_dict(case_id="conf_01", interaction_id="t1")
    assert audit1["case_id"] == "conf_01"
    assert audit1["metrics"]["pruning"]["resolution_groups"] == 2
    for dec in audit1["metrics"]["pruning"]["resolution_decisions"]:
        assert len(dec["group_key"]) == 64
        assert dec["group_key"] == dec["group_key"].lower()

    # 2. Split audit
    k_split = _sha256_hex("conf_split")
    audit_split = _make_audit_dict(
        case_id="conf_02",
        interaction_id="t1",
        resolution_groups=1,
        deterministic_groups=0,
        model_resolved_groups=1,
        final_tags=2,
        created_new=2,
        reused_existing=0,
        decisions=[
            {"group_key": k_split, "candidate_ids": ["u1"], "proposed_tags": ["activity/swimming_alone", "activity/swimming_with_friends"], "existing_alternatives": [], "outcome": "retain_proposed", "final_tag": "activity/swimming_alone", "model_checked": True, "reason": "solo"},
            {"group_key": k_split, "candidate_ids": ["u2"], "proposed_tags": ["activity/swimming_alone", "activity/swimming_with_friends"], "existing_alternatives": [], "outcome": "retain_proposed", "final_tag": "activity/swimming_with_friends", "model_checked": True, "reason": "social"},
        ],
    )
    assert audit_split["metrics"]["pruning"]["final_tags"] == 2

    # 3. Merge audit
    k_merge = _sha256_hex("conf_merge")
    audit_merge = _make_audit_dict(
        case_id="conf_03",
        interaction_id="t1",
        resolution_groups=1,
        deterministic_groups=0,
        model_resolved_groups=1,
        final_tags=1,
        merged=1,
        created_new=1,
        reused_existing=0,
        decisions=[
            {"group_key": k_merge, "candidate_ids": ["u1", "u2"], "proposed_tags": ["activity/forest_walk", "activity/forest_walks"], "existing_alternatives": [], "outcome": "retain_proposed", "final_tag": "activity/forest_walk", "model_checked": True, "reason": "merge"},
        ],
    )
    assert audit_merge["metrics"]["pruning"]["merged"] == 1

    # 4. Big multi-candidate audit
    audit_big = _make_audit_dict(
        case_id="conf_04",
        interaction_id="t1",
        retained_candidates=10,
        resolution_groups=4,
        deterministic_groups=1,
        model_resolved_groups=3,
        final_tags=5,
        merged=5,
        reused_existing=3,
        created_new=2,
        decisions=[
            {"group_key": _sha256_hex("b_g1"), "candidate_ids": ["u1"], "proposed_tags": ["activity/t1a", "activity/t1b"], "existing_alternatives": [], "outcome": "retain_proposed", "final_tag": "activity/t1a", "model_checked": True, "reason": "r1"},
            {"group_key": _sha256_hex("b_g1"), "candidate_ids": ["u2"], "proposed_tags": ["activity/t1a", "activity/t1b"], "existing_alternatives": [], "outcome": "retain_proposed", "final_tag": "activity/t1b", "model_checked": True, "reason": "r1"},
            {"group_key": _sha256_hex("b_g2"), "candidate_ids": ["u3", "u4", "u5"], "proposed_tags": ["activity/t2"], "existing_alternatives": ["activity/t2_ext"], "outcome": "reuse_existing", "final_tag": "activity/t2_ext", "model_checked": True, "reason": "r2"},
            {"group_key": _sha256_hex("b_g3"), "candidate_ids": ["u6", "u7", "u8"], "proposed_tags": ["activity/t3"], "existing_alternatives": ["activity/t3_ext"], "outcome": "reuse_existing", "final_tag": "activity/t3_ext", "model_checked": True, "reason": "r3"},
            {"group_key": _sha256_hex("b_g4"), "candidate_ids": ["u9", "u10"], "proposed_tags": ["activity/t4"], "existing_alternatives": [], "outcome": "exact_existing", "final_tag": "activity/t4", "model_checked": False, "reason": "r4"},
        ],
    )
    assert audit_big["metrics"]["pruning"]["final_tags"] == 5

    # 5. Verify production note parsing with valid five-category header
    parsed_note = parse_note({
        "path": "2026-08-20-001-pottery.md",
        "content": "#who:NA #what:activity/pottery_relaxing #when:temporal/yesterday #where:NA #why:NA\n\nBody content of note",
    })
    assert parsed_note.turn == 1
    assert parsed_note.five_ws.what == ["activity/pottery_relaxing"]

    # 6. Verify atomic write and load_decision_audit pass production validation
    case_dir = tmp_path / "case_dir"
    case_dir.mkdir(parents=True, exist_ok=True)
    sidecar_p = write_decision_audit_atomic(case_dir, audit1)
    loaded = load_decision_audit(
        sidecar_p,
        expected_benchmark="locomo",
        expected_case_id="conf_01",
        expected_interaction_id="t1",
        expected_note_prefix="2026-08-20-001",
    )
    assert loaded["case_id"] == "conf_01"
    assert loaded["interaction_id"] == "t1"


# ==============================================================================
# Contract 1: Exact structural measures & case-first aggregation
# ==============================================================================

def test_phase9_measure_definitions_parameterized():
    """Contract 1: Exact structural measures — count/rate/factor definitions, all fields, units, and case-first aggregation."""
    from src.evaluations.ingestion_canonical_reuse_quality import (
        QUALITY_SCHEMA_VERSION,
        analyze_canonical_reuse_quality,
    )

    # Model 1: gpt-4o (3 assignments across 2 cases: pottery_relaxing x 2, origami_folding x 1)
    assignments_gpt = [
        {"interaction_id": "t1", "note_prefix": "p1", "category": "what", "tag": "activity/pottery_relaxing"},
        {"interaction_id": "t2", "note_prefix": "p2", "category": "what", "tag": "activity/pottery_relaxing"},
        {"interaction_id": "t2", "note_prefix": "p2", "category": "what", "tag": "activity/origami_folding"},
    ]
    audit_gpt_1 = _make_audit_dict(
        case_id="c1",
        interaction_id="t1",
        note_prefix="p1",
        retained_candidates=1,
        created_new=0,
        reused_existing=1,
        resolution_groups=1,
        deterministic_groups=0,
        model_resolved_groups=1,
        final_tags=1,
        decisions=[
            {
                "group_key": _sha256_hex("c1_t1_g1"),
                "candidate_ids": ["u1"],
                "proposed_tags": ["activity/pottery_calming"],
                "existing_alternatives": ["activity/pottery_relaxing"],
                "outcome": "reuse_existing",
                "final_tag": "activity/pottery_relaxing",
                "model_checked": True,
                "reason": "reuse",
            }
        ],
    )
    audit_gpt_2 = _make_audit_dict(
        case_id="c1",
        interaction_id="t2",
        note_prefix="p2",
        retained_candidates=2,
        created_new=1,
        reused_existing=1,
        resolution_groups=2,
        deterministic_groups=1,
        model_resolved_groups=1,
        final_tags=2,
        decisions=[
            {
                "group_key": _sha256_hex("c1_t2_g1"),
                "candidate_ids": ["u2"],
                "proposed_tags": ["activity/pottery_relaxing"],
                "existing_alternatives": ["activity/pottery_relaxing"],
                "outcome": "exact_existing",
                "final_tag": "activity/pottery_relaxing",
                "model_checked": False,
                "reason": "exact",
            },
            {
                "group_key": _sha256_hex("c1_t2_g2"),
                "candidate_ids": ["u3"],
                "proposed_tags": ["activity/origami_folding"],
                "existing_alternatives": [],
                "outcome": "isolated_new",
                "final_tag": "activity/origami_folding",
                "model_checked": False,
                "reason": "new",
            },
        ],
    )
    rec_gpt = _make_case_record(model="gpt-4o", case_id="c1", assignments=assignments_gpt, audits=[audit_gpt_1, audit_gpt_2])

    # Model 2: qwen3-small (2 assignments: tag_alpha x 1, tag_beta x 1)
    assignments_qwen = [
        {"interaction_id": "t1", "note_prefix": "p1", "category": "what", "tag": "activity/tag_alpha"},
        {"interaction_id": "t2", "note_prefix": "p2", "category": "what", "tag": "activity/tag_beta"},
    ]
    audit_qwen_1 = _make_audit_dict(
        case_id="c2",
        interaction_id="t1",
        note_prefix="p1",
        retained_candidates=1,
        created_new=1,
        reused_existing=0,
        resolution_groups=1,
        deterministic_groups=1,
        model_resolved_groups=0,
        final_tags=1,
        decisions=[
            {
                "group_key": _sha256_hex("c2_t1_g1"),
                "candidate_ids": ["u1"],
                "proposed_tags": ["activity/tag_alpha"],
                "existing_alternatives": [],
                "outcome": "isolated_new",
                "final_tag": "activity/tag_alpha",
                "model_checked": False,
                "reason": "new",
            }
        ],
    )
    audit_qwen_2 = _make_audit_dict(
        case_id="c2",
        interaction_id="t2",
        note_prefix="p2",
        retained_candidates=1,
        created_new=1,
        reused_existing=0,
        resolution_groups=1,
        deterministic_groups=1,
        model_resolved_groups=0,
        final_tags=1,
        decisions=[
            {
                "group_key": _sha256_hex("c2_t2_g1"),
                "candidate_ids": ["u2"],
                "proposed_tags": ["activity/tag_beta"],
                "existing_alternatives": [],
                "outcome": "isolated_new",
                "final_tag": "activity/tag_beta",
                "model_checked": False,
                "reason": "new",
            }
        ],
    )
    rec_qwen = _make_case_record(model="qwen3-small", case_id="c2", assignments=assignments_qwen, audits=[audit_qwen_1, audit_qwen_2])

    result = analyze_canonical_reuse_quality([rec_gpt, rec_qwen], strict=True)
    assert result["schema_version"] == QUALITY_SCHEMA_VERSION

    # 1. Exact ordered keys in models and overall
    expected_measure_keys = [
        "semantic_assignments",
        "unique_final_tags",
        "singleton_tags",
        "singleton_rate",
        "assignments_per_unique_tag",
        "reused_existing",
        "created_new",
        "reuse_rate",
        "new_paths_per_100_candidates",
        "resolution_groups",
        "deterministic_groups",
        "model_resolved_groups",
        "model_resolution_rate",
        "merge_factor",
        "outcomes",
        "canonical_root_violations",
        "likely_near_duplicate_pairs",
        "v2_decision_metrics_available",
    ]
    expected_outcome_keys = [
        "reuse_existing",
        "retain_proposed",
        "capacity_retained_proposed",
        "exact_existing",
        "exact_proposed",
        "isolated_new",
    ]

    # Check gpt-4o exact measures
    m_gpt = result["models"]["gpt-4o"]
    assert list(m_gpt.keys()) == expected_measure_keys
    assert list(m_gpt["outcomes"].keys()) == expected_outcome_keys
    assert m_gpt["semantic_assignments"] == 3
    assert m_gpt["unique_final_tags"] == 2
    assert m_gpt["singleton_tags"] == 1
    assert m_gpt["singleton_rate"] == 0.5
    assert m_gpt["assignments_per_unique_tag"] == 1.5
    assert m_gpt["reused_existing"] == 2
    assert m_gpt["created_new"] == 1
    assert m_gpt["reuse_rate"] == 2 / 3
    assert m_gpt["new_paths_per_100_candidates"] == 100.0 * 1 / 3
    assert m_gpt["resolution_groups"] == 3
    assert m_gpt["deterministic_groups"] == 1
    assert m_gpt["model_resolved_groups"] == 2
    assert m_gpt["model_resolution_rate"] == 2 / 3
    assert m_gpt["merge_factor"] == 3 / 3
    assert m_gpt["outcomes"] == {"reuse_existing": 1, "retain_proposed": 0, "capacity_retained_proposed": 0, "exact_existing": 1, "exact_proposed": 0, "isolated_new": 1}
    assert m_gpt["canonical_root_violations"] == 0
    assert m_gpt["likely_near_duplicate_pairs"] == []
    assert m_gpt["v2_decision_metrics_available"] is True

    # Check qwen3-small exact measures
    m_qwen = result["models"]["qwen3-small"]
    assert list(m_qwen.keys()) == expected_measure_keys
    assert list(m_qwen["outcomes"].keys()) == expected_outcome_keys
    assert m_qwen["semantic_assignments"] == 2
    assert m_qwen["unique_final_tags"] == 2
    assert m_qwen["singleton_tags"] == 2
    assert m_qwen["singleton_rate"] == 1.0
    assert m_qwen["assignments_per_unique_tag"] == 1.0
    assert m_qwen["reused_existing"] == 0
    assert m_qwen["created_new"] == 2
    assert m_qwen["reuse_rate"] == 0.0
    assert m_qwen["new_paths_per_100_candidates"] == 100.0 * 2 / 2
    assert m_qwen["resolution_groups"] == 2
    assert m_qwen["deterministic_groups"] == 2
    assert m_qwen["model_resolved_groups"] == 0
    assert m_qwen["model_resolution_rate"] == 0.0
    assert m_qwen["merge_factor"] == 2 / 2
    assert m_qwen["outcomes"] == {"reuse_existing": 0, "retain_proposed": 0, "capacity_retained_proposed": 0, "exact_existing": 0, "exact_proposed": 0, "isolated_new": 2}
    assert m_qwen["canonical_root_violations"] == 0
    assert m_qwen["likely_near_duplicate_pairs"] == []
    assert m_qwen["v2_decision_metrics_available"] is True

    # Check overall exact measures
    overall = result["overall"]
    assert list(overall.keys()) == expected_measure_keys
    assert list(overall["outcomes"].keys()) == expected_outcome_keys
    assert overall["semantic_assignments"] == 5
    assert overall["unique_final_tags"] == 4
    assert overall["singleton_tags"] == 3
    assert overall["singleton_rate"] == 3 / 4
    assert overall["assignments_per_unique_tag"] == 5 / 4
    assert overall["reused_existing"] == 2
    assert overall["created_new"] == 3
    assert overall["reuse_rate"] == 2 / 5
    assert overall["new_paths_per_100_candidates"] == 100.0 * 3 / 5
    assert overall["resolution_groups"] == 5
    assert overall["deterministic_groups"] == 3
    assert overall["model_resolved_groups"] == 2
    assert overall["model_resolution_rate"] == 2 / 5
    assert overall["merge_factor"] == 5 / 5
    assert overall["outcomes"] == {"reuse_existing": 1, "retain_proposed": 0, "capacity_retained_proposed": 0, "exact_existing": 1, "exact_proposed": 0, "isolated_new": 3}
    assert overall["canonical_root_violations"] == 0
    assert overall["likely_near_duplicate_pairs"] == []
    assert overall["v2_decision_metrics_available"] is True


def test_phase9_case_first_aggregation_counterexample():
    """Prove that singletons and unique tags are aggregated case-first rather than dataset-wide across multiple cases."""
    from src.evaluations.ingestion_canonical_reuse_quality import (
        analyze_canonical_reuse_quality,
    )

    # Case 1 has 1 assignment for 'activity/pottery_relaxing' (singleton in Case 1)
    rec1 = _make_case_record(
        model="gpt-4o",
        case_id="case_cf1",
        assignments=[{"interaction_id": "t1", "note_prefix": "p1", "category": "what", "tag": "activity/pottery_relaxing"}],
        audits=[_make_audit_dict(case_id="case_cf1", interaction_id="t1", note_prefix="p1", retained_candidates=1, final_tags=1, created_new=1, reused_existing=0, resolution_groups=1, deterministic_groups=1, model_resolved_groups=0, decisions=[{"group_key": _sha256_hex("cf1_g1"), "candidate_ids": ["u1"], "proposed_tags": ["activity/pottery_relaxing"], "existing_alternatives": [], "outcome": "isolated_new", "final_tag": "activity/pottery_relaxing", "model_checked": False, "reason": "new"}])],
    )

    # Case 2 ALSO has 1 assignment for 'activity/pottery_relaxing' (singleton in Case 2)
    rec2 = _make_case_record(
        model="gpt-4o",
        case_id="case_cf2",
        assignments=[{"interaction_id": "t1", "note_prefix": "p1", "category": "what", "tag": "activity/pottery_relaxing"}],
        audits=[_make_audit_dict(case_id="case_cf2", interaction_id="t1", note_prefix="p1", retained_candidates=1, final_tags=1, created_new=1, reused_existing=0, resolution_groups=1, deterministic_groups=1, model_resolved_groups=0, decisions=[{"group_key": _sha256_hex("cf2_g1"), "candidate_ids": ["u1"], "proposed_tags": ["activity/pottery_relaxing"], "existing_alternatives": [], "outcome": "isolated_new", "final_tag": "activity/pottery_relaxing", "model_checked": False, "reason": "new"}])],
    )

    result = analyze_canonical_reuse_quality([rec1, rec2], strict=True)
    m_stats = result["models"]["gpt-4o"]

    # Under case-first aggregation:
    # Case 1 has 1 singleton and 1 unique tag. Case 2 has 1 singleton and 1 unique tag.
    # Summed singletons = 1 + 1 = 2; Summed unique tags = 1 + 1 = 2; Singleton rate = 2 / 2 = 1.0 (100%).
    assert m_stats["singleton_tags"] == 2
    assert m_stats["unique_final_tags"] == 2
    assert m_stats["singleton_rate"] == 1.0


# ==============================================================================
# Contract 2: Zero denominators, null/na rendering, and ratio of sums
# ==============================================================================

def test_phase9_zero_denominators_and_ratio_of_sums():
    """Contract 2: Zero denominators and ratio of sums — Python None, JSON null, human n/a tied to exact fields; ratio of sums across cases and models."""
    from src.evaluations.ingestion_canonical_reuse_quality import (
        analyze_canonical_reuse_quality,
        render_canonical_reuse_quality_json,
        render_canonical_reuse_quality_summary,
    )

    # Case A: 0 assignments, 0 candidates
    empty_audit = _make_audit_dict(
        case_id="empty_case",
        interaction_id="t1",
        note_prefix="p1",
        retained_candidates=0,
        discarded_candidates=0,
        created_new=0,
        reused_existing=0,
        resolution_groups=0,
        deterministic_groups=0,
        model_resolved_groups=0,
        final_tags=0,
        decisions=[],
    )
    rec_empty = _make_case_record(
        model="model_a",
        case_id="empty_case",
        assignments=[],
        audits=[empty_audit],
    )

    # Case B: 10 candidates, 2 created new, 3 reused existing, 5 final tags, merged=5
    audit_b = _make_audit_dict(
        case_id="case_b",
        interaction_id="t1",
        note_prefix="p1",
        retained_candidates=10,
        created_new=2,
        reused_existing=3,
        resolution_groups=4,
        deterministic_groups=1,
        model_resolved_groups=3,
        final_tags=5,
        merged=5,
        decisions=[
            {"group_key": _sha256_hex("b_g1"), "candidate_ids": ["u1"], "proposed_tags": ["activity/t1a", "activity/t1b"], "existing_alternatives": [], "outcome": "retain_proposed", "final_tag": "activity/t1a", "model_checked": True, "reason": "r1"},
            {"group_key": _sha256_hex("b_g1"), "candidate_ids": ["u2"], "proposed_tags": ["activity/t1a", "activity/t1b"], "existing_alternatives": [], "outcome": "retain_proposed", "final_tag": "activity/t1b", "model_checked": True, "reason": "r1"},
            {"group_key": _sha256_hex("b_g2"), "candidate_ids": ["u3", "u4", "u5"], "proposed_tags": ["activity/t2"], "existing_alternatives": ["activity/t2_ext"], "outcome": "reuse_existing", "final_tag": "activity/t2_ext", "model_checked": True, "reason": "r2"},
            {"group_key": _sha256_hex("b_g3"), "candidate_ids": ["u6", "u7", "u8"], "proposed_tags": ["activity/t3"], "existing_alternatives": ["activity/t3_ext"], "outcome": "reuse_existing", "final_tag": "activity/t3_ext", "model_checked": True, "reason": "r3"},
            {"group_key": _sha256_hex("b_g4"), "candidate_ids": ["u9", "u10"], "proposed_tags": ["activity/t4"], "existing_alternatives": [], "outcome": "exact_existing", "final_tag": "activity/t4", "model_checked": False, "reason": "r4"},
        ],
    )
    rec_b = _make_case_record(
        model="model_b",
        case_id="case_b",
        assignments=[{"interaction_id": "t1", "note_prefix": "p1", "category": "what", "tag": "activity/t1a"}],
        audits=[audit_b],
    )

    result = analyze_canonical_reuse_quality([rec_empty, rec_b], strict=True)

    # 1. Model A: zero denominators produce exact Python None
    m_a = result["models"]["model_a"]
    assert m_a["unique_final_tags"] == 0
    assert m_a["singleton_rate"] is None
    assert m_a["assignments_per_unique_tag"] is None
    assert m_a["reuse_rate"] is None
    assert m_a["new_paths_per_100_candidates"] is None
    assert m_a["model_resolution_rate"] is None
    assert m_a["merge_factor"] is None

    # 2. Overall: Ratio of sums (0 + 2 created_new / 0 + 10 retained = 20.0 new paths per 100 candidates)
    overall = result["overall"]
    assert overall["reused_existing"] == 3
    assert overall["created_new"] == 2
    assert overall["new_paths_per_100_candidates"] == (100.0 * 2) / 10
    assert overall["reuse_rate"] == 3 / 5
    assert overall["model_resolution_rate"] == 3 / 4
    assert overall["merge_factor"] == 10 / 5

    # 3. JSON Rendering produces exact JSON null for specific None fields
    json_rendered = render_canonical_reuse_quality_json(result)
    parsed_json = json.loads(json_rendered)
    assert parsed_json["models"]["model_a"]["singleton_rate"] is None
    assert parsed_json["models"]["model_a"]["assignments_per_unique_tag"] is None
    assert parsed_json["models"]["model_a"]["reuse_rate"] is None
    assert parsed_json["models"]["model_a"]["new_paths_per_100_candidates"] is None
    assert parsed_json["models"]["model_a"]["model_resolution_rate"] is None
    assert parsed_json["models"]["model_a"]["merge_factor"] is None

    # 4. Human Summary Rendering produces exact 'n/a' for undefined fields
    summary_rendered = render_canonical_reuse_quality_summary(result)
    assert re.search(r"Singleton Rate.*n/a", summary_rendered, re.IGNORECASE)
    assert re.search(r"Assignments per Unique Tag.*n/a", summary_rendered, re.IGNORECASE)
    assert re.search(r"Reuse Rate.*n/a", summary_rendered, re.IGNORECASE)
    assert re.search(r"New Paths per 100 Candidates.*n/a", summary_rendered, re.IGNORECASE)
    assert re.search(r"Model Resolution Rate.*n/a", summary_rendered, re.IGNORECASE)
    assert re.search(r"Merge Factor.*n/a", summary_rendered, re.IGNORECASE)


# ==============================================================================
# Contract 3: Outcome samples & protected distinctions
# ==============================================================================

def test_phase9_merge_split_outcome_and_protected_samples():
    """Contract 3: Outcome samples — correct classification of merges, splits, retained proposed, and protected distinctions, and exclusion of reuse/deterministic outcomes."""
    from src.evaluations.ingestion_canonical_reuse_quality import (
        analyze_canonical_reuse_quality,
    )

    # 1 group partitioned into 2 decisions (split)
    k_split = _sha256_hex("k_split")
    split_decisions = [
        {
            "group_key": k_split,
            "candidate_ids": ["u1"],
            "proposed_tags": ["activity/swimming_alone", "activity/swimming_with_friends"],
            "existing_alternatives": [],
            "outcome": "retain_proposed",
            "final_tag": "activity/swimming_alone",
            "model_checked": True,
            "reason": "preserve solo activity",
        },
        {
            "group_key": k_split,
            "candidate_ids": ["u2"],
            "proposed_tags": ["activity/swimming_alone", "activity/swimming_with_friends"],
            "existing_alternatives": [],
            "outcome": "retain_proposed",
            "final_tag": "activity/swimming_with_friends",
            "model_checked": True,
            "reason": "preserve social activity",
        },
    ]

    # 1 decision covering 2 candidate IDs (merge)
    k_merge = _sha256_hex("k_merge")
    merge_decisions = [
        {
            "group_key": k_merge,
            "candidate_ids": ["u3", "u4"],
            "proposed_tags": ["activity/forest_walk", "activity/forest_walks"],
            "existing_alternatives": [],
            "outcome": "retain_proposed",
            "final_tag": "activity/forest_walk",
            "model_checked": True,
            "reason": "merge morphological variations",
        }
    ]

    # Protected distinction split: negation distinction
    k_neg = _sha256_hex("k_neg")
    negation_split_decisions = [
        {
            "group_key": k_neg,
            "candidate_ids": ["u5"],
            "proposed_tags": ["preference/diet/meat", "preference/diet/no_meat"],
            "existing_alternatives": [],
            "outcome": "retain_proposed",
            "final_tag": "preference/diet/meat",
            "model_checked": True,
            "reason": "distinct preference",
        },
        {
            "group_key": k_neg,
            "candidate_ids": ["u6"],
            "proposed_tags": ["preference/diet/meat", "preference/diet/no_meat"],
            "existing_alternatives": [],
            "outcome": "retain_proposed",
            "final_tag": "preference/diet/no_meat",
            "model_checked": True,
            "reason": "distinct negated preference",
        },
    ]

    # Other outcomes: reuse_existing, exact_existing, exact_proposed, isolated_new
    k_other = _sha256_hex("k_other")
    other_decisions = [
        {
            "group_key": k_other,
            "candidate_ids": ["u7"],
            "proposed_tags": ["activity/pottery_calming"],
            "existing_alternatives": ["activity/pottery_relaxing"],
            "outcome": "reuse_existing",
            "final_tag": "activity/pottery_relaxing",
            "model_checked": True,
            "reason": "reuse",
        },
        {
            "group_key": _sha256_hex("k_exact_ext"),
            "candidate_ids": ["u8"],
            "proposed_tags": ["activity/hiking"],
            "existing_alternatives": ["activity/hiking"],
            "outcome": "exact_existing",
            "final_tag": "activity/hiking",
            "model_checked": False,
            "reason": "exact ext",
        },
        {
            "group_key": _sha256_hex("k_exact_prop"),
            "candidate_ids": ["u9"],
            "proposed_tags": ["activity/running"],
            "existing_alternatives": ["activity/running"],
            "outcome": "exact_proposed",
            "final_tag": "activity/running",
            "model_checked": False,
            "reason": "exact prop",
        },
        {
            "group_key": _sha256_hex("k_iso"),
            "candidate_ids": ["u10"],
            "proposed_tags": ["activity/kayaking"],
            "existing_alternatives": [],
            "outcome": "isolated_new",
            "final_tag": "activity/kayaking",
            "model_checked": False,
            "reason": "isolated new",
        },
    ]

    audit1 = _make_audit_dict(case_id="c_samples", interaction_id="t1", resolution_groups=1, deterministic_groups=0, model_resolved_groups=1, final_tags=2, created_new=2, reused_existing=0, decisions=split_decisions)
    audit2 = _make_audit_dict(case_id="c_samples", interaction_id="t2", resolution_groups=1, deterministic_groups=0, model_resolved_groups=1, final_tags=1, merged=1, created_new=1, reused_existing=0, decisions=merge_decisions)
    audit3 = _make_audit_dict(case_id="c_samples", interaction_id="t3", resolution_groups=1, deterministic_groups=0, model_resolved_groups=1, final_tags=2, created_new=2, reused_existing=0, decisions=negation_split_decisions)
    audit4 = _make_audit_dict(case_id="c_samples", interaction_id="t4", retained_candidates=4, resolution_groups=4, deterministic_groups=3, model_resolved_groups=1, final_tags=4, created_new=1, reused_existing=3, decisions=other_decisions)

    rec = _make_case_record(
        case_id="c_samples",
        assignments=[
            {"interaction_id": "t1", "note_prefix": "p1", "category": "what", "tag": "activity/swimming_alone"},
            {"interaction_id": "t1", "note_prefix": "p1", "category": "what", "tag": "activity/swimming_with_friends"},
            {"interaction_id": "t2", "note_prefix": "p2", "category": "what", "tag": "activity/forest_walk"},
            {"interaction_id": "t3", "note_prefix": "p3", "category": "what", "tag": "preference/diet/meat"},
            {"interaction_id": "t3", "note_prefix": "p3", "category": "what", "tag": "preference/diet/no_meat"},
            {"interaction_id": "t4", "note_prefix": "p4", "category": "what", "tag": "activity/pottery_relaxing"},
            {"interaction_id": "t4", "note_prefix": "p4", "category": "what", "tag": "activity/hiking"},
            {"interaction_id": "t4", "note_prefix": "p4", "category": "what", "tag": "activity/running"},
            {"interaction_id": "t4", "note_prefix": "p4", "category": "what", "tag": "activity/kayaking"},
        ],
        audits=[audit1, audit2, audit3, audit4],
    )

    result = analyze_canonical_reuse_quality([rec], strict=True)
    samples = result["samples"]
    outcomes = result["models"]["gpt-4o"]["outcomes"]

    # Assert exact tracked outcome counts
    assert outcomes == {
        "reuse_existing": 1,
        "retain_proposed": 5,
        "capacity_retained_proposed": 0,
        "exact_existing": 1,
        "exact_proposed": 1,
        "isolated_new": 1,
    }

    # Assert exact required sample top-level keys
    assert set(samples.keys()) == {"model_merges", "model_splits", "retained_proposed", "protected_distinction_splits"}

    # Assert exact schema on every sample item
    expected_sample_keys = ["benchmark", "model", "case_id", "interaction_id", "group_number", "candidate_ids", "proposed_tags", "outcome", "final_tag", "reason"]
    for sample_class in ("model_merges", "model_splits", "retained_proposed", "protected_distinction_splits"):
        for item in samples[sample_class]:
            assert list(item.keys()) == expected_sample_keys
            assert isinstance(item["group_number"], int)

    # Verify model merges sample (contains ONLY the multi-candidate retain_proposed decision)
    assert len(samples["model_merges"]) == 1
    assert samples["model_merges"][0] == {
        "benchmark": "locomo",
        "model": "gpt-4o",
        "case_id": "c_samples",
        "interaction_id": "t2",
        "group_number": 1,
        "candidate_ids": ["u3", "u4"],
        "proposed_tags": ["activity/forest_walk", "activity/forest_walks"],
        "outcome": "retain_proposed",
        "final_tag": "activity/forest_walk",
        "reason": "merge morphological variations",
    }

    # Verify model splits sample (contains only split retain_proposed decisions)
    assert len(samples["model_splits"]) == 4
    split_tags = {s["final_tag"] for s in samples["model_splits"]}
    assert split_tags == {"activity/swimming_alone", "activity/swimming_with_friends", "preference/diet/meat", "preference/diet/no_meat"}

    # Verify protected distinction splits sample
    assert len(samples["protected_distinction_splits"]) == 2
    prot_tags = {s["final_tag"] for s in samples["protected_distinction_splits"]}
    assert prot_tags == {"preference/diet/meat", "preference/diet/no_meat"}

    # Verify retained_proposed sample contains EXACTLY the 5 retain_proposed decisions (and ZERO reuse/deterministic decisions)
    assert len(samples["retained_proposed"]) == 5
    retained_tags = {s["final_tag"] for s in samples["retained_proposed"]}
    assert "activity/pottery_relaxing" not in retained_tags
    assert "activity/hiking" not in retained_tags
    assert "activity/running" not in retained_tags
    assert "activity/kayaking" not in retained_tags


# ==============================================================================
# Contract 4: Stable bounded sampling, sorting & limits
# ==============================================================================

def test_phase9_sample_order_and_limit_boundaries():
    """Contract 4: Stable bounded sampling — exact sort order, limits (0, 1, 2, 20, above-count), invalid limit exceptions, and fresh container allocation across all four sample classes."""
    from src.evaluations.ingestion_canonical_reuse_quality import (
        CanonicalReuseQualityError,
        analyze_canonical_reuse_quality,
    )

    # Construct multiple cases with >= 25 items in ALL FOUR sample classes
    records = []
    for case_idx in range(15):
        cid = f"case_{case_idx:02d}"
        
        # 1. Model merge decision (len(candidate_ids) > 1, outcome=retain_proposed)
        merge_dec = {
            "group_key": _sha256_hex(f"gk_merge_{case_idx}"),
            "candidate_ids": [f"u_m1_{case_idx}", f"u_m2_{case_idx}"],
            "proposed_tags": [f"activity/action_{case_idx}", f"activity/action_{case_idx}_alt"],
            "existing_alternatives": [],
            "outcome": "retain_proposed",
            "final_tag": f"activity/action_{case_idx}",
            "model_checked": True,
            "reason": f"merge action {case_idx}",
        }
        
        # 2. Model split & protected distinction split (preserving negation or numeric distinction)
        k_split_neg = _sha256_hex(f"gk_split_neg_{case_idx}")
        split_dec_1 = {
            "group_key": k_split_neg,
            "candidate_ids": [f"u_s1_{case_idx}"],
            "proposed_tags": [f"preference/diet/meat_{case_idx}", f"preference/diet/no_meat_{case_idx}"],
            "existing_alternatives": [],
            "outcome": "retain_proposed",
            "final_tag": f"preference/diet/meat_{case_idx}",
            "model_checked": True,
            "reason": f"preserve distinction 1 {case_idx}",
        }
        split_dec_2 = {
            "group_key": k_split_neg,
            "candidate_ids": [f"u_s2_{case_idx}"],
            "proposed_tags": [f"preference/diet/meat_{case_idx}", f"preference/diet/no_meat_{case_idx}"],
            "existing_alternatives": [],
            "outcome": "retain_proposed",
            "final_tag": f"preference/diet/no_meat_{case_idx}",
            "model_checked": True,
            "reason": f"preserve distinction 2 {case_idx}",
        }

        decisions = [merge_dec, split_dec_1, split_dec_2]
        audit = _make_audit_dict(
            case_id=cid,
            interaction_id="turn_1",
            retained_candidates=4,
            resolution_groups=2,
            deterministic_groups=0,
            model_resolved_groups=2,
            final_tags=3,
            merged=1,
            created_new=3,
            reused_existing=0,
            decisions=decisions,
        )
        records.append(_make_case_record(case_id=cid, audits=[audit]))

    records_frozen = copy.deepcopy(records)

    # 1. Limit = 0 -> empty samples across all four classes
    res_0 = analyze_canonical_reuse_quality(records, sample_limit=0, strict=True)
    for c in ("model_merges", "model_splits", "retained_proposed", "protected_distinction_splits"):
        assert len(res_0["samples"][c]) == 0

    # 2. Limit = 1 -> exactly 1 sample in all four classes
    res_1 = analyze_canonical_reuse_quality(records, sample_limit=1, strict=True)
    for c in ("model_merges", "model_splits", "retained_proposed", "protected_distinction_splits"):
        assert len(res_1["samples"][c]) == 1

    # 3. Limit = 2 -> exactly 2 samples in all four classes
    res_2 = analyze_canonical_reuse_quality(records, sample_limit=2, strict=True)
    for c in ("model_merges", "model_splits", "retained_proposed", "protected_distinction_splits"):
        assert len(res_2["samples"][c]) == 2

    # 4. Default Limit (omitting sample_limit argument) -> defaults to 20 for classes with >= 20 items
    res_default = analyze_canonical_reuse_quality(records, strict=True)
    assert len(res_default["samples"]["model_merges"]) == 15  # 15 available merges
    assert len(res_default["samples"]["model_splits"]) == 20  # capped at default 20 (out of 30)
    assert len(res_default["samples"]["retained_proposed"]) == 20  # capped at default 20 (out of 45)
    assert len(res_default["samples"]["protected_distinction_splits"]) == 20  # capped at default 20 (out of 30)

    # Assert sort order across the complete 6-tuple for all four classes
    for c in ("model_merges", "model_splits", "retained_proposed", "protected_distinction_splits"):
        sort_keys = [
            (m["benchmark"], m["model"], m["case_id"], m["interaction_id"], m["group_number"], m["candidate_ids"][0])
            for m in res_default["samples"][c]
        ]
        assert sort_keys == sorted(sort_keys)

    # 5. Limit above count (e.g. 100) -> returns all available items without error
    res_100 = analyze_canonical_reuse_quality(records, sample_limit=100, strict=True)
    assert len(res_100["samples"]["model_merges"]) == 15
    assert len(res_100["samples"]["model_splits"]) == 30
    assert len(res_100["samples"]["retained_proposed"]) == 45
    assert len(res_100["samples"]["protected_distinction_splits"]) == 30

    # 6. Invalid limits raise exact typed exceptions
    with pytest.raises(CanonicalReuseQualityError):
        analyze_canonical_reuse_quality(records, sample_limit=-1)
    for invalid_type in ("20", 1.5, True, False, None):
        with pytest.raises(TypeError):
            analyze_canonical_reuse_quality(records, sample_limit=invalid_type)  # type: ignore

    # 7. Caller input remains strictly unchanged
    assert records == records_frozen

    # 8. Fresh container allocation across all four classes
    for c in ("model_merges", "model_splits", "retained_proposed", "protected_distinction_splits"):
        res_1["samples"][c].clear()
    res_1_again = analyze_canonical_reuse_quality(records, sample_limit=1, strict=True)
    for c in ("model_merges", "model_splits", "retained_proposed", "protected_distinction_splits"):
        assert len(res_1_again["samples"][c]) == 1


# ==============================================================================
# Contract 5: Near-duplicate queue & 5,999/6,000 threshold
# ==============================================================================

def test_phase9_near_duplicate_threshold_and_exclusion_matrix():
    """Contract 5: Near-duplicate queue — score >= 6000 threshold, deduplication, exclusions (parent/child, negation, numeric, preference/alias)."""
    from src.evaluations.ingestion_canonical_reuse_quality import (
        analyze_canonical_reuse_quality,
    )

    assignments = [
        # Pair 1: Near duplicate score >= 6000 (pottery_relaxing vs pottery_calming, score=7500) -> INCLUDED in queue
        {"interaction_id": "t1", "note_prefix": "p1", "category": "what", "tag": "activity/pottery_relaxing"},
        {"interaction_id": "t1", "note_prefix": "p1", "category": "what", "tag": "activity/pottery_calming"},

        # Pair 2: Parent/Child relationship (activity vs activity/pottery_relaxing, score=4000) -> EXCLUDED
        {"interaction_id": "t1", "note_prefix": "p1", "category": "what", "tag": "activity"},

        # Pair 3: One-sided negation difference (swimming_alone vs no_swimming_alone) -> EXCLUDED from queue
        {"interaction_id": "t1", "note_prefix": "p1", "category": "what", "tag": "activity/swimming_alone"},
        {"interaction_id": "t1", "note_prefix": "p1", "category": "what", "tag": "activity/no_swimming_alone"},

        # Pair 4: Two-sided negation difference (not_swimming vs never_swimming) -> EXCLUDED from queue
        {"interaction_id": "t1", "note_prefix": "p1", "category": "what", "tag": "activity/not_swimming"},
        {"interaction_id": "t1", "note_prefix": "p1", "category": "what", "tag": "activity/never_swimming"},

        # Pair 5: One-sided numeric difference (session vs session_1) -> EXCLUDED from queue
        {"interaction_id": "t1", "note_prefix": "p1", "category": "what", "tag": "activity/session"},
        {"interaction_id": "t1", "note_prefix": "p1", "category": "what", "tag": "activity/session_1"},

        # Pair 6: Two-sided numeric difference (session_1 vs session_2) -> EXCLUDED from queue
        {"interaction_id": "t1", "note_prefix": "p1", "category": "what", "tag": "activity/session_2"},

        # Pair 7: Low score < 6000 (e.g. hiking vs pottery) -> EXCLUDED from queue
        {"interaction_id": "t1", "note_prefix": "p1", "category": "what", "tag": "activity/hiking_mountain"},

        # Pair 8: Preference and alias metadata -> EXCLUDED from queue
        {"interaction_id": "t1", "note_prefix": "p1", "category": "extra", "tag": "preference/activity/pottery_relaxing"},
        {"interaction_id": "t1", "note_prefix": "p1", "category": "extra", "tag": "alias:pottery_relaxing"},
    ]

    rec = _make_case_record(case_id="c_near_dups", assignments=assignments)
    result = analyze_canonical_reuse_quality([rec], strict=True)

    m_stats = result["models"]["gpt-4o"]
    queue = m_stats["likely_near_duplicate_pairs"]

    # Verify Pair 1 is included once as canonical (min_path, max_path)
    assert len(queue) == 1
    item = queue[0]
    assert item["path_a"] == "activity/pottery_calming"
    assert item["path_b"] == "activity/pottery_relaxing"
    assert item["score"] == 7500
    assert item["path_a"] < item["path_b"]

    # Verify all excluded paths do NOT appear in the review queue
    all_paths_in_queue = {p for it in queue for p in (it["path_a"], it["path_b"])}
    assert "activity" not in all_paths_in_queue
    assert "activity/no_swimming_alone" not in all_paths_in_queue
    assert "activity/not_swimming" not in all_paths_in_queue
    assert "activity/never_swimming" not in all_paths_in_queue
    assert "activity/session" not in all_paths_in_queue
    assert "activity/session_1" not in all_paths_in_queue
    assert "activity/session_2" not in all_paths_in_queue
    assert "activity/hiking_mountain" not in all_paths_in_queue


def test_phase9_near_duplicate_threshold_exact_boundary():
    """Pin the exact 5,999 vs 6,000 threshold for likely near-duplicate inclusion."""
    from src.evaluations.ingestion_canonical_reuse_quality import (
        analyze_canonical_reuse_quality,
    )

    assignments = [
        {"interaction_id": "t1", "note_prefix": "p1", "category": "what", "tag": "activity/tag_a"},
        {"interaction_id": "t1", "note_prefix": "p1", "category": "what", "tag": "activity/tag_b"},
        {"interaction_id": "t1", "note_prefix": "p1", "category": "what", "tag": "activity/tag_c"},
        {"interaction_id": "t1", "note_prefix": "p1", "category": "what", "tag": "activity/tag_d"},
    ]
    rec = _make_case_record(case_id="c_thresh", assignments=assignments)

    def _mock_compare(tag1: str, tag2: str):
        t1, t2 = sorted([tag1, tag2])
        if t1 == "activity/tag_a" and t2 == "activity/tag_b":
            return CanonicalTagPairMatch(t1, t2, score=5999, reasons=("mock_below",))
        if t1 == "activity/tag_c" and t2 == "activity/tag_d":
            return CanonicalTagPairMatch(t1, t2, score=6000, reasons=("mock_threshold",))
        return None

    with patch("src.evaluations.ingestion_canonical_reuse_quality.compare_canonical_tag_pair", side_effect=_mock_compare):
        res = analyze_canonical_reuse_quality([rec], strict=True)
        q = res["models"]["gpt-4o"]["likely_near_duplicate_pairs"]

        # Score 5,999 must be EXCLUDED; Score 6,000 must be INCLUDED
        assert not any(it["path_a"] == "activity/tag_a" and it["path_b"] == "activity/tag_b" for it in q)
        assert any(it["path_a"] == "activity/tag_c" and it["path_b"] == "activity/tag_d" and it["score"] == 6000 for it in q)


# ==============================================================================
# Contract 6: Canonical syntax / root and assignment exclusions
# ==============================================================================

def test_phase9_canonical_root_and_assignment_exclusions():
    """Contract 6: Canonical syntax/root and assignment exclusions — root violations flagged; NA, preference mirrors, and alias metadata omitted from semantic assignments."""
    from src.evaluations.ingestion_canonical_reuse_quality import (
        analyze_canonical_reuse_quality,
    )

    assignments = [
        # Valid semantic assignments
        {"interaction_id": "t1", "note_prefix": "p1", "category": "what", "tag": "activity/pottery_relaxing"},
        {"interaction_id": "t1", "note_prefix": "p1", "category": "when", "tag": "temporal/yesterday"},

        # Canonical root violation: 'time/yesterday' (time is in CANONICAL_ROOT_ALIASES -> temporal)
        {"interaction_id": "t1", "note_prefix": "p1", "category": "when", "tag": "time/yesterday"},

        # Other non-aliased root (e.g. 'location/studio')
        {"interaction_id": "t1", "note_prefix": "p1", "category": "where", "tag": "location/studio"},

        # Exclusions: NA, preference mirrors, alias metadata
        {"interaction_id": "t1", "note_prefix": "p1", "category": "what", "tag": NA},
        {"interaction_id": "t1", "note_prefix": "p1", "category": "extra", "tag": "preference/activity/pottery_relaxing"},
        {"interaction_id": "t1", "note_prefix": "p1", "category": "extra", "tag": "alias:pottery_relaxing"},
    ]

    rec = _make_case_record(case_id="c_roots", assignments=assignments)
    result = analyze_canonical_reuse_quality([rec], strict=True)
    m_stats = result["models"]["gpt-4o"]

    # Exactly 4 semantic assignments (pottery_relaxing, temporal/yesterday, time/yesterday, location/studio)
    assert m_stats["semantic_assignments"] == 4
    # Exactly 1 canonical root violation ('time/yesterday')
    assert m_stats["canonical_root_violations"] == 1
    assert CANONICAL_ROOT_ALIASES["time"] == "temporal"


# ==============================================================================
# Contract 7: Version and integrity matrix
# ==============================================================================

def test_phase9_v1_unavailable_and_v2_integrity_matrix():
    """Contract 7: Version and integrity matrix — v1 decision metrics set to None with flag false; malformed v2 audits fail strictly; partial v2 availability within model."""
    from src.evaluations.ingestion_canonical_reuse_quality import (
        CanonicalReuseQualityError,
        analyze_canonical_reuse_quality,
    )

    # 1. Pure V1 Case (empty audits) -> v2 decision metrics are None and flag is False
    rec_v1 = _make_case_record(model="v1_model", case_id="c_v1", audits=[])
    res_v1 = analyze_canonical_reuse_quality([rec_v1], strict=True)
    m_v1 = res_v1["models"]["v1_model"]

    assert m_v1["v2_decision_metrics_available"] is False
    assert m_v1["reused_existing"] is None
    assert m_v1["created_new"] is None
    assert m_v1["reuse_rate"] is None
    assert m_v1["model_resolved_groups"] is None
    assert res_v1["overall"]["v2_decision_metrics_available"] is False

    # 2. Mixed Models: Model A is V1, Model B is V2
    rec_v2 = _make_case_record(model="v2_model", case_id="c_v2")
    res_mixed = analyze_canonical_reuse_quality([rec_v1, rec_v2], strict=True)
    assert res_mixed["models"]["v1_model"]["v2_decision_metrics_available"] is False
    assert res_mixed["models"]["v2_model"]["v2_decision_metrics_available"] is True
    assert res_mixed["overall"]["v2_decision_metrics_available"] is False

    # 3. Partial V2 availability within ONE model bucket (Case 1 has V2, Case 2 has V1)
    rec_m_v2 = _make_case_record(model="partial_model", case_id="c_p1")
    rec_m_v1 = _make_case_record(model="partial_model", case_id="c_p2", audits=[])
    res_partial = analyze_canonical_reuse_quality([rec_m_v2, rec_m_v1], strict=True)
    m_partial = res_partial["models"]["partial_model"]
    assert m_partial["v2_decision_metrics_available"] is False
    assert m_partial["reused_existing"] is None
    assert m_partial["created_new"] is None
    assert m_partial["reuse_rate"] is None

    # 4. Malformed V2 audits (mutated after valid construction to test failure classifications):
    valid_base_audit = _make_audit_dict(case_id="c_mut")

    # Defect A: Missing required top-level key
    rec_missing_key = copy.deepcopy(_make_case_record(model="bad_model", case_id="c_mut"))
    del rec_missing_key["case_id"]
    with pytest.raises(CanonicalReuseQualityError):
        analyze_canonical_reuse_quality([rec_missing_key], strict=True)

    # Defect B: Malformed assignment
    rec_bad_assignment = copy.deepcopy(_make_case_record(model="bad_model", case_id="c_mut"))
    rec_bad_assignment["assignments"] = [{"interaction_id": "t1", "category": "what"}]
    with pytest.raises(CanonicalReuseQualityError):
        analyze_canonical_reuse_quality([rec_bad_assignment], strict=True)

    # Defect C: Extra source-bearing input field
    rec_extra_source = copy.deepcopy(_make_case_record(model="bad_model", case_id="c_mut"))
    rec_extra_source["user_text"] = "I love pottery"
    with pytest.raises(CanonicalReuseQualityError):
        analyze_canonical_reuse_quality([rec_extra_source], strict=True)

    # Defect D: Non-exact integer / boolean in metric
    bad_audit_bool = copy.deepcopy(valid_base_audit)
    bad_audit_bool["metrics"]["pruning"]["resolution_groups"] = True
    with pytest.raises(CanonicalReuseQualityError):
        analyze_canonical_reuse_quality([_make_case_record(audits=[bad_audit_bool])], strict=True)

    # Defect E: Invariant violation: resolution_groups != deterministic + model
    bad_audit_inv = copy.deepcopy(valid_base_audit)
    bad_audit_inv["metrics"]["pruning"]["resolution_groups"] = 5
    with pytest.raises(CanonicalReuseQualityError):
        analyze_canonical_reuse_quality([_make_case_record(audits=[bad_audit_inv])], strict=True)

    # Defect F: Unknown decision outcome
    bad_audit_outcome = copy.deepcopy(valid_base_audit)
    bad_audit_outcome["metrics"]["pruning"]["resolution_decisions"][0]["outcome"] = "arbitrary_resolution"
    with pytest.raises(CanonicalReuseQualityError):
        analyze_canonical_reuse_quality([_make_case_record(audits=[bad_audit_outcome])], strict=True)

    # Defect G: Count mismatch between decisions list and resolution_groups
    bad_audit_count = copy.deepcopy(valid_base_audit)
    bad_audit_count["metrics"]["pruning"]["resolution_decisions"] = [bad_audit_count["metrics"]["pruning"]["resolution_decisions"][0]]
    with pytest.raises(CanonicalReuseQualityError):
        analyze_canonical_reuse_quality([_make_case_record(model="bad_model", case_id="c_mut", audits=[bad_audit_count])], strict=True)

    # 5. Non-strict mode: logs exact issue records
    res_non_strict = analyze_canonical_reuse_quality([_make_case_record(model="bad_model", case_id="c_mut", audits=[bad_audit_count])], strict=False)
    assert res_non_strict["integrity"]["errors"] == 1
    assert res_non_strict["integrity"]["warnings"] == 0
    assert len(res_non_strict["integrity"]["issues"]) == 1
    assert res_non_strict["integrity"]["issues"][0] == {
        "severity": "error",
        "benchmark": "locomo",
        "model": "bad_model",
        "case_id": "c_mut",
        "interaction_id": "turn_1",
        "code": "audit_count_mismatch",
    }

    # 6. Strict argument validation
    for invalid_strict in ["true", 1, None, 0]:
        with pytest.raises(TypeError):
            analyze_canonical_reuse_quality([rec_v2], strict=invalid_strict)  # type: ignore


# ==============================================================================
# Contract 8: Filesystem sidecar / note identity joining
# ==============================================================================

def test_phase9_sidecar_note_identity_join_matrix(tmp_path: Path):
    """Contract 8: Filesystem sidecar/note identity joining — real ingestion layout, ingestion_manifest.json, valid join, orphan warning, missing/duplicate note errors, cache lookalikes ignored."""
    from src.evaluations.ingestion_canonical_reuse_quality import (
        CanonicalReuseQualityError,
        analyze_canonical_reuse_quality_from_filesystem,
        join_case_records_from_filesystem,
    )

    data_root = tmp_path / "data_root"
    case_dir = data_root / "locomo" / "gpt-4o" / "case_01"
    case_dir.mkdir(parents=True, exist_ok=True)
    sidecar_dir = case_dir / ".ingestion_audit"
    sidecar_dir.mkdir(parents=True, exist_ok=True)

    # Write case-level ingestion_manifest.json (Phase 7 contract)
    manifest_file = case_dir / "ingestion_manifest.json"
    manifest_data = {
        "manifest_version": 2,
        "benchmark": "locomo",
        "case_id": "case_01",
        "ingestion_mode": "four_pass",
        "rendering_mode": "compact",
        "input_modality": "text",
        "pipeline_version": FOUR_PASS_PIPELINE_VERSION,
        "prompt_hashes": {
            "user": "5d65f9fe02bf689b",
            "assistant": "3cebe4c8d89215a9",
            "mapping": "9629d96f9b266e70",
            "pruning": "d73e20ddb49f2868",
        },
        "provider": "mock",
        "model": "gpt-4o",
        "config_fingerprint": "a1b2c3d4e5f60718",
        "note_identity_version": "compact_v0",
    }
    manifest_file.write_text(json.dumps(manifest_data), encoding="utf-8")

    # Write a valid note matching production five-category header format
    note_prefix = format_note_prefix(date(2026, 8, 20), 1)
    note_file = case_dir / f"{note_prefix}pottery.md"
    note_file.write_text(
        "#who:NA #what:activity/pottery_relaxing #when:temporal/yesterday #where:NA #why:NA\n\nBody content of note",
        encoding="utf-8",
    )

    # Write matching valid sidecar using decision_audit_path
    audit_dict = _make_audit_dict(case_id="case_01", interaction_id="turn_1", note_prefix=note_prefix)
    sidecar_p = decision_audit_path(case_dir, "turn_1")
    sidecar_p.parent.mkdir(parents=True, exist_ok=True)
    sidecar_p.write_text(json.dumps(audit_dict), encoding="utf-8")

    # Cache impostor outside .ingestion_audit/ (must be completely ignored)
    cache_impostor = case_dir / "cache_mock.json"
    cache_impostor.write_text(json.dumps({"audit": "fake"}), encoding="utf-8")

    # 1. Valid join succeeds and produces valid case records
    records = join_case_records_from_filesystem(data_root=data_root, strict=True)
    assert len(records) == 1
    rec = records[0]
    assert rec["benchmark"] == "locomo"
    assert rec["model"] == "gpt-4o"
    assert rec["case_id"] == "case_01"
    assert len(rec["assignments"]) == 2
    assert len(rec["audits"]) == 1

    # 2. Duplicate note with matching prefix raises CanonicalReuseQualityError in strict mode
    dup_note = case_dir / f"{note_prefix}pottery_duplicate.md"
    dup_note.write_text(note_file.read_text(encoding="utf-8"), encoding="utf-8")

    with pytest.raises(CanonicalReuseQualityError, match=r"(?i)multiple|duplicate"):
        join_case_records_from_filesystem(data_root=data_root, strict=True)

    dup_note.unlink()

    # 3. Mismatched case_id in sidecar raises CanonicalReuseQualityError
    mismatched_audit = copy.deepcopy(audit_dict)
    mismatched_audit["case_id"] = "wrong_case_id"
    sidecar_p.write_text(json.dumps(mismatched_audit), encoding="utf-8")

    with pytest.raises(CanonicalReuseQualityError, match=r"(?i)mismatch|case"):
        join_case_records_from_filesystem(data_root=data_root, strict=True)

    sidecar_p.write_text(json.dumps(audit_dict), encoding="utf-8")

    # 4. Missing sidecar for completed non-empty note raises CanonicalReuseQualityError in strict mode
    sidecar_p.unlink()
    with pytest.raises(CanonicalReuseQualityError, match=r"(?i)missing|sidecar"):
        join_case_records_from_filesystem(data_root=data_root, strict=True)

    # 5. Orphan sidecar (note missing) produces observable integrity warning in analyze_canonical_reuse_quality_from_filesystem
    sidecar_p.write_text(json.dumps(audit_dict), encoding="utf-8")
    note_file.unlink()

    # In strict mode: raises CanonicalReuseQualityError
    with pytest.raises(CanonicalReuseQualityError, match=r"(?i)orphan|sidecar"):
        analyze_canonical_reuse_quality_from_filesystem(data_root=data_root, strict=True)

    # In non-strict mode: returns report containing exact orphan warning in integrity
    res_orphan = analyze_canonical_reuse_quality_from_filesystem(data_root=data_root, strict=False)
    assert res_orphan["integrity"]["warnings"] == 1
    assert res_orphan["integrity"]["errors"] == 0
    assert res_orphan["integrity"]["issues"][0] == {
        "severity": "warning",
        "benchmark": "locomo",
        "model": "gpt-4o",
        "case_id": "case_01",
        "interaction_id": "turn_1",
        "code": "orphan_sidecar",
    }


# ==============================================================================
# Contract 9: Privacy and analysis boundary
# ==============================================================================

def test_phase9_reports_omit_group_key_source_and_retrieval_claims():
    """Contract 9: Privacy and analysis boundary — internal group_key join works; published reports use content-free group numbers; no source text, prompt caches, or retrieval ranking claims."""
    from src.evaluations.ingestion_canonical_reuse_quality import (
        analyze_canonical_reuse_quality,
        render_canonical_reuse_quality_json,
        render_canonical_reuse_quality_summary,
    )

    sensitive_group_key = _sha256_hex("sensitive_user_phrase_fingerprint")
    sensitive_source_text = "I love pottery at the downtown studio"
    decisions = [
        {
            "group_key": sensitive_group_key,
            "candidate_ids": ["u1", "u2"],
            "proposed_tags": ["activity/origami_craft", "activity/origami_folding"],
            "existing_alternatives": [],
            "outcome": "retain_proposed",
            "final_tag": "activity/origami_craft",
            "model_checked": True,
            "reason": "merge origami variations",
        }
    ]

    audit = _make_audit_dict(
        case_id="c_priv",
        interaction_id="turn_1",
        retained_candidates=2,
        resolution_groups=1,
        deterministic_groups=0,
        model_resolved_groups=1,
        final_tags=1,
        merged=1,
        created_new=1,
        reused_existing=0,
        decisions=decisions,
    )
    rec = _make_case_record(case_id="c_priv", audits=[audit])

    result = analyze_canonical_reuse_quality([rec], strict=True)
    json_output = render_canonical_reuse_quality_json(result)
    summary_output = render_canonical_reuse_quality_summary(result)

    # 1. Recursive check across the ENTIRE returned data structure:
    forbidden_keys = {
        "group_key",
        "user_text",
        "assistant_text",
        "candidate_content",
        "candidate_type",
        "evidence",
        "prompt",
        "hit_at_1",
        "hit_at_5",
        "hit_at_10",
        "mrr",
        "mrr_at_40",
        "query",
        "retrieval",
        "precision",
        "recall",
        "rank",
    }

    def _assert_no_forbidden_fields_recursive(node: Any):
        if isinstance(node, dict):
            for k, v in node.items():
                assert k not in forbidden_keys, f"Forbidden field '{k}' leaked into output schema"
                assert v != sensitive_group_key, f"group_key value leaked into output: {v}"
                assert v != sensitive_source_text, f"Source text leaked into output: {v}"
                _assert_no_forbidden_fields_recursive(v)
        elif isinstance(node, list):
            for item in node:
                _assert_no_forbidden_fields_recursive(item)

    _assert_no_forbidden_fields_recursive(result)

    # 2. Assert sensitive group_key, source text, and all forbidden keys/claims are absent from both JSON and Markdown renderings
    assert sensitive_group_key not in json_output
    assert sensitive_group_key not in summary_output
    assert sensitive_source_text not in json_output
    assert sensitive_source_text not in summary_output
    for forbidden in forbidden_keys:
        assert forbidden not in json_output
        assert forbidden not in summary_output

    # 3. Content-free group_number is present in sample records
    samples = result["samples"]["model_merges"]
    assert len(samples) == 1
    assert "group_number" in samples[0]
    assert isinstance(samples[0]["group_number"], int)
    assert samples[0]["group_number"] == 1

    # 4. Code-point ordering of models
    rec_b = _make_case_record(model="anthropic/claude-3", case_id="c_priv_b")
    rec_c = _make_case_record(model="meta/llama-3", case_id="c_priv_c")
    multi_model_result = analyze_canonical_reuse_quality([rec, rec_b, rec_c], strict=True)
    model_keys = list(multi_model_result["models"].keys())
    assert model_keys == sorted(model_keys)


# ==============================================================================
# Contract 10: Explicit writes and rendering authority & CLI invocation
# ==============================================================================

def test_phase9_output_schema_rendering_and_write_authority(tmp_path: Path):
    """Contract 10: Explicit writes and rendering — exact JSON/human names, units, and nulls; library writes nothing unless writer is explicitly invoked."""
    from src.evaluations.ingestion_canonical_reuse_quality import (
        QUALITY_SCHEMA_VERSION,
        analyze_canonical_reuse_quality,
        render_canonical_reuse_quality_json,
        render_canonical_reuse_quality_summary,
        write_canonical_reuse_quality_report,
    )

    rec = _make_case_record(case_id="c_render")
    result = analyze_canonical_reuse_quality([rec], strict=True)

    # 1. Top-level key order and exact structure
    expected_top_keys = ["schema_version", "models", "overall", "integrity", "samples"]
    assert list(result.keys()) == expected_top_keys
    assert result["schema_version"] == QUALITY_SCHEMA_VERSION

    # 2. JSON and Markdown rendering functions
    json_rendered = render_canonical_reuse_quality_json(result)
    parsed_json = json.loads(json_rendered)
    assert parsed_json["schema_version"] == QUALITY_SCHEMA_VERSION
    assert "models" in parsed_json
    assert "overall" in parsed_json
    assert "integrity" in parsed_json
    assert "samples" in parsed_json

    md_summary = render_canonical_reuse_quality_summary(result)
    assert "Canonical Tag Reuse & Group Resolution Quality" in md_summary
    assert "gpt-4o" in md_summary

    # 3. Assert analyze_canonical_reuse_quality did NOT write any files implicitly
    assert len(list(tmp_path.glob("*"))) == 0, "Analyzer must not write files implicitly"

    # 4. Explicit report writer writes exact authorized output files when called
    out_json_path = tmp_path / "quality_report.json"
    out_md_path = tmp_path / "quality_report.md"
    write_canonical_reuse_quality_report(result, output_json=out_json_path, output_summary=out_md_path)

    assert out_json_path.exists()
    assert out_md_path.exists()
    assert json.loads(out_json_path.read_text(encoding="utf-8"))["schema_version"] == QUALITY_SCHEMA_VERSION


def test_phase9_ingestion_quality_cli_invocation(tmp_path: Path):
    """Test integration with existing src/evaluations/ingestion_quality.py CLI entrypoint using real adapter case naming and note identity."""
    from src.evaluations.ingestion_canonical_reuse_quality import (
        QUALITY_SCHEMA_VERSION,
    )
    from src.evaluations.ingestion_quality import (
        main as ingestion_quality_main,
    )

    adapter = LocomoAdapter()
    renderer = LocomoInteractionRenderer(mode="speaker_caption")

    dataset_file = tmp_path / "dataset.json"
    dataset_file.write_text(
        json.dumps([
            {
                "sample_id": "case_01",
                "conversation": {
                    "session_1": [
                        {
                            "dia_id": "turn_1",
                            "speaker": "user",
                            "text": "I love pottery",
                        }
                    ],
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

    (case_dir / "ontology.md").write_text(
        "# Ontology\n- activity (root)\n  - activity/pottery_relaxing\n- temporal (root)\n  - temporal/yesterday\n",
        encoding="utf-8",
    )

    manifest_file = case_dir / "ingestion_manifest.json"
    manifest_file.write_text(
        json.dumps({
            "manifest_version": 2,
            "benchmark": "locomo",
            "case_id": "case_01",
            "ingestion_mode": "four_pass",
            "rendering_mode": "compact",
            "input_modality": "text",
            "pipeline_version": FOUR_PASS_PIPELINE_VERSION,
            "prompt_hashes": {
                "user": "5d65f9fe02bf689b",
                "assistant": "3cebe4c8d89215a9",
                "mapping": "9629d96f9b266e70",
                "pruning": "d73e20ddb49f2868",
            },
            "provider": "mock",
            "model": "gpt-4o",
            "config_fingerprint": "a1b2c3d4e5f60718",
            "note_identity_version": "compact_v0",
        }),
        encoding="utf-8",
    )

    note_prefix = format_note_prefix(date(2026, 8, 20), 1)
    messages, metadata = render_interaction_messages(case.interactions[0], renderer)
    rendered_body = build_stored_note_text(messages, metadata).strip()
    (case_dir / f"{note_prefix}pottery.md").write_text(
        f"#who:NA #what:activity/pottery_relaxing #when:temporal/yesterday #where:NA #why:NA\n\n{rendered_body}",
        encoding="utf-8",
    )

    audit_dict = _make_audit_dict(case_id="case_01", interaction_id="turn_1", note_prefix=note_prefix)
    sidecar_p = decision_audit_path(case_dir, "turn_1")
    sidecar_p.parent.mkdir(parents=True, exist_ok=True)
    sidecar_p.write_text(json.dumps(audit_dict), encoding="utf-8")

    out_json = tmp_path / "output.json"
    out_turns_csv = tmp_path / "output_turns.csv"

    # Zero files written before CLI call
    assert not out_json.exists()
    assert not out_turns_csv.exists()

    # Call existing entrypoint with --dataset, --data-root, --output-json, --output-turns-csv, --models
    ingestion_quality_main(
        [
            "--dataset",
            str(dataset_file),
            "--data-root",
            str(data_root),
            "--output-json",
            str(out_json),
            "--output-turns-csv",
            str(out_turns_csv),
            "--models",
            "gpt-4o",
        ]
    )

    assert out_json.exists()
    assert out_turns_csv.exists()

    # Assert legacy CSV output contains the turn row
    csv_lines = out_turns_csv.read_text(encoding="utf-8").strip().splitlines()
    assert len(csv_lines) == 2
    assert csv_lines[0].startswith("model,case_id,source_id,filename")
    assert "gpt-4o,case_01,turn_1" in csv_lines[1]

    # Assert legacy output summary payload and canonical reuse integration
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert "models" in payload
    assert "canonical_reuse" in payload
    assert payload["canonical_reuse"]["schema_version"] == QUALITY_SCHEMA_VERSION
