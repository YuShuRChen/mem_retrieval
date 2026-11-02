import copy
from datetime import date
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional
from types import SimpleNamespace
import pytest

try:
    import src.methods.tag_graph.ingestion.decision_audit as decision_audit_mod
    AUDIT_SCHEMA_VERSION = getattr(decision_audit_mod, "AUDIT_SCHEMA_VERSION", None)
    DecisionAuditError = getattr(decision_audit_mod, "DecisionAuditError", None)
    decision_audit_path = getattr(decision_audit_mod, "decision_audit_path", None)
    build_decision_audit = getattr(decision_audit_mod, "build_decision_audit", None)
    write_decision_audit_atomic = getattr(decision_audit_mod, "write_decision_audit_atomic", None)
    load_decision_audit = getattr(decision_audit_mod, "load_decision_audit", None)
    repair_note_prefix_mismatches_for_resume = getattr(
        decision_audit_mod, "repair_note_prefix_mismatches_for_resume", None
    )
    quarantine_inconsistent_cases_for_resume = getattr(
        decision_audit_mod,
        "quarantine_inconsistent_cases_for_resume",
        None,
    )
except ModuleNotFoundError as e:
    if e.name != "src.methods.tag_graph.ingestion.decision_audit":
        raise
    AUDIT_SCHEMA_VERSION = None
    DecisionAuditError = None
    decision_audit_path = None
    build_decision_audit = None
    write_decision_audit_atomic = None
    load_decision_audit = None
    repair_note_prefix_mismatches_for_resume = None
    quarantine_inconsistent_cases_for_resume = None

import src.methods.tag_graph.ingestion.contracts as ingestion_contracts
FOUR_PASS_PIPELINE_VERSION = getattr(ingestion_contracts, "FOUR_PASS_PIPELINE_VERSION", None)

EXPECTED_PIPELINE_VERSION = "four_pass_hierarchical_v6"
EXPECTED_SCHEMA_VERSION = "canonical_reuse_audit_v1"


class _AuditErrorFallback(ValueError):
    pass


def _err_type():
    return DecisionAuditError if DecisionAuditError is not None else _AuditErrorFallback


def _make_valid_compact_decision(
    *,
    outcome: str = "reuse_existing",
    group_key: str = "8f8c0b6f9c5d36b2e6a779f46c05e11d25b8a5c1044751b2c501f11788f22f94",
    candidate_ids: list[str] = None,
    proposed_tags: list[str] = None,
    existing_alternatives: list[str] = None,
    model_checked: bool = None,
    final_tag: str = None,
    reason: str = "Both describe pottery as calming or relaxing.",
) -> dict[str, Any]:
    if candidate_ids is None:
        candidate_ids = ["u1", "u2"]
    if proposed_tags is None:
        proposed_tags = ["activity/pottery_calming"]
    if existing_alternatives is None:
        existing_alternatives = ["activity/pottery_relaxing"]

    if outcome == "reuse_existing":
        if model_checked is None:
            model_checked = True
        if final_tag is None:
            final_tag = "activity/pottery_relaxing"
    elif outcome == "retain_proposed":
        if model_checked is None:
            model_checked = True
        if final_tag is None:
            final_tag = "activity/pottery_calming"
    elif outcome == "exact_existing":
        if model_checked is None:
            model_checked = False
        if final_tag is None:
            final_tag = "activity/pottery_relaxing"
    elif outcome == "exact_proposed":
        if model_checked is None:
            model_checked = False
        if final_tag is None:
            final_tag = "activity/pottery_calming"
    elif outcome == "isolated_new":
        if model_checked is None:
            model_checked = False
        if final_tag is None:
            final_tag = "activity/pottery_calming"
    else:
        if model_checked is None:
            model_checked = True
        if final_tag is None:
            final_tag = proposed_tags[0]

    return {
        "group_key": group_key,
        "candidate_ids": list(candidate_ids),
        "proposed_tags": list(proposed_tags),
        "existing_alternatives": list(existing_alternatives),
        "model_checked": model_checked,
        "outcome": outcome,
        "final_tag": final_tag,
        "reason": reason,
    }


def _make_valid_audit_dict(
    *,
    benchmark: str = "locomo",
    case_id: str = "case_01",
    interaction_id: str = "turn_001",
    note_prefix: str = "2026-07-21-001-",
    memory_worthy: bool = True,
    stage_status: Mapping[str, str] = None,
    mapping_metrics: Mapping[str, Any] = None,
    pruning_metrics: Mapping[str, Any] = None,
) -> dict[str, Any]:
    if stage_status is None:
        stage_status = {
            "user_concepts": "LIVE",
            "assistant_concepts": "LIVE",
            "mapping": "LIVE",
            "pruning": "LIVE",
        }
    if mapping_metrics is None:
        mapping_metrics = {
            "proposed": 2,
            "retained": 2,
            "discarded": 0,
            "expected_candidates": 2,
            "lost_candidates": 0,
            "lost_candidate_ids": [],
            "canonical_root_rewrites": 1,
        }
    if pruning_metrics is None:
        pruning_metrics = {
            "proposed": 2,
            "retained": 2,
            "discarded": 0,
            "proposed_tags": 2,
            "resolution_groups": 1,
            "deterministic_groups": 0,
            "model_resolved_groups": 1,
            "final_tags": 1,
            "merged": 1,
            "reused_existing": 1,
            "created_new": 0,
            "resolution_decisions": [_make_valid_compact_decision()],
        }

    return {
        "schema_version": EXPECTED_SCHEMA_VERSION,
        "pipeline_version": EXPECTED_PIPELINE_VERSION,
        "benchmark": benchmark,
        "case_id": case_id,
        "interaction_id": interaction_id,
        "note_prefix": note_prefix,
        "memory_worthy": memory_worthy,
        "stage_status": dict(stage_status),
        "metrics": {
            "mapping": dict(mapping_metrics),
            "pruning": dict(pruning_metrics),
        },
    }


# ============================================================================
# Row 7: Compact decision record validation
# ============================================================================
@pytest.mark.parametrize(
    "case_id, decision_mutator, metrics_adjuster, should_pass, fail_match",
    [
        ("valid_reuse_existing", lambda d: d.update(_make_valid_compact_decision(outcome="reuse_existing")), lambda m: None, True, None),
        ("valid_retain_proposed", lambda d: d.update(_make_valid_compact_decision(outcome="retain_proposed")), lambda m: m["pruning"].update({"reused_existing": 0, "created_new": 1}), True, None),
        ("valid_exact_existing", lambda d: d.update(_make_valid_compact_decision(outcome="exact_existing")), lambda m: m["pruning"].update({"deterministic_groups": 1, "model_resolved_groups": 0}), True, None),
        ("valid_exact_proposed", lambda d: d.update(_make_valid_compact_decision(outcome="exact_proposed")), lambda m: m["pruning"].update({"deterministic_groups": 1, "model_resolved_groups": 0, "reused_existing": 0, "created_new": 1}), True, None),
        ("valid_isolated_new", lambda d: d.update(_make_valid_compact_decision(outcome="isolated_new")), lambda m: m["pruning"].update({"deterministic_groups": 1, "model_resolved_groups": 0, "reused_existing": 0, "created_new": 1}), True, None),
        ("valid_dotted_tag_syntax", lambda d: d.update(_make_valid_compact_decision(proposed_tags=["activity/version.2"], final_tag="activity/version.2", outcome="retain_proposed")), lambda m: m["pruning"].update({"reused_existing": 0, "created_new": 1}), True, None),
        ("missing_group_key", lambda d: d.pop("group_key"), lambda m: None, False, "group_key"),
        ("missing_candidate_ids", lambda d: d.pop("candidate_ids"), lambda m: None, False, "candidate_ids"),
        ("missing_proposed_tags", lambda d: d.pop("proposed_tags"), lambda m: None, False, "proposed_tags"),
        ("missing_existing_alternatives", lambda d: d.pop("existing_alternatives"), lambda m: None, False, "existing_alternatives"),
        ("missing_model_checked", lambda d: d.pop("model_checked"), lambda m: None, False, "model_checked"),
        ("missing_outcome", lambda d: d.pop("outcome"), lambda m: None, False, "outcome"),
        ("missing_final_tag", lambda d: d.pop("final_tag"), lambda m: None, False, "final_tag"),
        ("missing_reason", lambda d: d.pop("reason"), lambda m: None, False, "reason"),
        ("extra_decision_field", lambda d: d.update({"unexpected_field": 123}), lambda m: None, False, "unexpected"),
        ("invalid_unknown_outcome", lambda d: d.update({"outcome": "unknown_outcome"}), lambda m: None, False, "outcome"),
        ("invalid_outcome_unhashable_list", lambda d: d.update({"outcome": ["reuse_existing"]}), lambda m: None, False, "outcome"),
        ("invalid_outcome_unhashable_dict", lambda d: d.update({"outcome": {"type": "reuse_existing"}}), lambda m: None, False, "outcome"),
        ("invalid_reuse_model_checked_false", lambda d: d.update({"outcome": "reuse_existing", "model_checked": False}), lambda m: None, False, "model_checked"),
        ("invalid_retain_model_checked_false", lambda d: d.update({"outcome": "retain_proposed", "model_checked": False}), lambda m: m["pruning"].update({"reused_existing": 0, "created_new": 1}), False, "model_checked"),
        ("invalid_exact_existing_model_checked_true", lambda d: d.update({"outcome": "exact_existing", "model_checked": True}), lambda m: m["pruning"].update({"deterministic_groups": 1, "model_resolved_groups": 0}), False, "model_checked"),
        ("invalid_exact_proposed_model_checked_true", lambda d: d.update({"outcome": "exact_proposed", "model_checked": True}), lambda m: m["pruning"].update({"deterministic_groups": 1, "model_resolved_groups": 0, "reused_existing": 0, "created_new": 1}), False, "model_checked"),
        ("invalid_isolated_new_model_checked_true", lambda d: d.update({"outcome": "isolated_new", "model_checked": True}), lambda m: m["pruning"].update({"deterministic_groups": 1, "model_resolved_groups": 0, "reused_existing": 0, "created_new": 1}), False, "model_checked"),
        ("invalid_reuse_not_in_alternatives", lambda d: d.update({"outcome": "reuse_existing", "model_checked": True, "final_tag": "activity/unrelated"}), lambda m: None, False, "existing_alternatives"),
        ("invalid_retain_not_in_proposed", lambda d: d.update({"outcome": "retain_proposed", "model_checked": True, "final_tag": "activity/unrelated"}), lambda m: m["pruning"].update({"reused_existing": 0, "created_new": 1}), False, "proposed_tags"),
        ("invalid_candidate_id_non_string", lambda d: d.update({"candidate_ids": ["u1", 123]}), lambda m: None, False, "candidate_id"),
        ("invalid_candidate_ids_duplicate", lambda d: d.update({"candidate_ids": ["u1", "u1"]}), lambda m: None, False, "duplicate"),
        ("invalid_candidate_ids_empty", lambda d: d.update({"candidate_ids": []}), lambda m: None, False, "candidate_ids"),
        ("invalid_candidate_ids_empty_string_element", lambda d: d.update({"candidate_ids": ["u1", ""]}), lambda m: None, False, "candidate_id"),
        ("invalid_candidate_ids_only_empty_string", lambda d: d.update({"candidate_ids": [""]}), lambda m: None, False, "candidate_id"),
        ("invalid_proposed_tags_empty", lambda d: d.update({"proposed_tags": []}), lambda m: None, False, "proposed_tags"),
        ("invalid_proposed_tags_non_string", lambda d: d.update({"proposed_tags": [123]}), lambda m: None, False, "proposed_tags"),
        ("invalid_proposed_tags_duplicate", lambda d: d.update({"proposed_tags": ["activity/pottery", "activity/pottery"]}), lambda m: None, False, "proposed_tags"),
        ("invalid_proposed_tags_non_canonical", lambda d: d.update({"proposed_tags": ["not canonical!"]}), lambda m: None, False, "canonical"),
        ("invalid_proposed_tag_uppercase", lambda d: d.update({"proposed_tags": ["Activity/Pottery"]}), lambda m: None, False, r"canonical|tag|syntax"),
        ("invalid_proposed_tag_leading_underscore", lambda d: d.update({"proposed_tags": ["_bad/root"]}), lambda m: None, False, r"canonical|tag|syntax"),
        ("invalid_proposed_tag_leading_hyphen", lambda d: d.update({"proposed_tags": ["-bad/root"]}), lambda m: None, False, r"canonical|tag|syntax"),
        ("invalid_proposed_tag_noncanonical_root_time", lambda d: d.update({"proposed_tags": ["time/yesterday"]}), lambda m: None, False, r"canonical|tag|alias|root"),
        ("invalid_proposed_tag_forbidden_none", lambda d: d.update({"proposed_tags": ["none/tag"]}), lambda m: None, False, r"canonical|tag|syntax|placeholder"),
        ("invalid_proposed_tag_forbidden_unknown", lambda d: d.update({"proposed_tags": ["topic/unknown"]}), lambda m: None, False, r"canonical|tag|syntax|placeholder"),
        ("invalid_proposed_tag_over_depth", lambda d: d.update({"proposed_tags": ["a/b/c/d/e/f/g"]}), lambda m: None, False, r"canonical|tag|syntax|depth"),
        ("invalid_proposed_tag_leading_whitespace", lambda d: d.update({"proposed_tags": [" activity/pottery"]}), lambda m: None, False, r"canonical|tag|syntax"),
        ("invalid_proposed_tag_trailing_whitespace", lambda d: d.update({"proposed_tags": ["activity/pottery "]}), lambda m: None, False, r"canonical|tag|syntax"),
        ("invalid_proposed_tag_malformed_leading_slash", lambda d: d.update({"proposed_tags": ["/activity/pottery"]}), lambda m: None, False, r"canonical|tag|syntax"),
        ("invalid_proposed_tag_malformed_trailing_slash", lambda d: d.update({"proposed_tags": ["activity/pottery/"]}), lambda m: None, False, r"canonical|tag|syntax"),
        ("invalid_proposed_tag_malformed_double_slash", lambda d: d.update({"proposed_tags": ["activity//pottery"]}), lambda m: None, False, r"canonical|tag|syntax"),
        ("invalid_proposed_tag_malformed_colon", lambda d: d.update({"proposed_tags": ["activity:pottery"]}), lambda m: None, False, r"canonical|tag|syntax"),
        ("invalid_proposed_tag_malformed_hash", lambda d: d.update({"proposed_tags": ["activity#pottery"]}), lambda m: None, False, r"canonical|tag|syntax"),
        ("invalid_proposed_tag_trailing_dot", lambda d: d.update({"proposed_tags": ["activity/version."]}), lambda m: None, False, r"canonical|tag|syntax"),
        ("invalid_proposed_tag_double_dot", lambda d: d.update({"proposed_tags": ["activity/version..2"]}), lambda m: None, False, r"canonical|tag|syntax"),
        ("invalid_existing_alternatives_non_string", lambda d: d.update({"existing_alternatives": [123]}), lambda m: None, False, "existing_alternatives"),
        ("invalid_existing_alternatives_duplicate", lambda d: d.update({"existing_alternatives": ["activity/relaxing", "activity/relaxing"]}), lambda m: None, False, "existing_alternatives"),
        ("invalid_existing_alternatives_non_canonical", lambda d: d.update({"existing_alternatives": ["not canonical!"]}), lambda m: None, False, "canonical"),
        ("invalid_model_checked_non_bool_str", lambda d: d.update({"model_checked": "true"}), lambda m: None, False, "model_checked"),
        ("invalid_model_checked_non_bool_int", lambda d: d.update({"model_checked": 1}), lambda m: None, False, "model_checked"),
        ("invalid_final_tag_non_string", lambda d: d.update({"final_tag": 123}), lambda m: None, False, "final_tag"),
        ("invalid_non_canonical_final_tag_in_alternatives", lambda d: d.update({"existing_alternatives": ["invalid tag!"], "final_tag": "invalid tag!"}), lambda m: None, False, "canonical"),
        ("invalid_non_string_reason", lambda d: d.update({"reason": 123}), lambda m: None, False, "reason"),
        ("invalid_empty_reason", lambda d: d.update({"reason": ""}), lambda m: None, False, "reason"),
    ],
    ids=[
        "valid_reuse_existing",
        "valid_retain_proposed",
        "valid_exact_existing",
        "valid_exact_proposed",
        "valid_isolated_new",
        "valid_dotted_tag_syntax",
        "missing_group_key",
        "missing_candidate_ids",
        "missing_proposed_tags",
        "missing_existing_alternatives",
        "missing_model_checked",
        "missing_outcome",
        "missing_final_tag",
        "missing_reason",
        "extra_decision_field",
        "invalid_unknown_outcome",
        "invalid_outcome_unhashable_list",
        "invalid_outcome_unhashable_dict",
        "invalid_reuse_model_checked_false",
        "invalid_retain_model_checked_false",
        "invalid_exact_existing_model_checked_true",
        "invalid_exact_proposed_model_checked_true",
        "invalid_isolated_new_model_checked_true",
        "invalid_reuse_not_in_alternatives",
        "invalid_retain_not_in_proposed",
        "invalid_candidate_id_non_string",
        "invalid_candidate_ids_duplicate",
        "invalid_candidate_ids_empty",
        "invalid_candidate_ids_empty_string_element",
        "invalid_candidate_ids_only_empty_string",
        "invalid_proposed_tags_empty",
        "invalid_proposed_tags_non_string",
        "invalid_proposed_tags_duplicate",
        "invalid_proposed_tags_non_canonical",
        "invalid_proposed_tag_uppercase",
        "invalid_proposed_tag_leading_underscore",
        "invalid_proposed_tag_leading_hyphen",
        "invalid_proposed_tag_noncanonical_root_time",
        "invalid_proposed_tag_forbidden_none",
        "invalid_proposed_tag_forbidden_unknown",
        "invalid_proposed_tag_over_depth",
        "invalid_proposed_tag_leading_whitespace",
        "invalid_proposed_tag_trailing_whitespace",
        "invalid_proposed_tag_malformed_leading_slash",
        "invalid_proposed_tag_malformed_trailing_slash",
        "invalid_proposed_tag_malformed_double_slash",
        "invalid_proposed_tag_malformed_colon",
        "invalid_proposed_tag_malformed_hash",
        "invalid_proposed_tag_trailing_dot",
        "invalid_proposed_tag_double_dot",
        "invalid_existing_alternatives_non_string",
        "invalid_existing_alternatives_duplicate",
        "invalid_existing_alternatives_non_canonical",
        "invalid_model_checked_non_bool_str",
        "invalid_model_checked_non_bool_int",
        "invalid_final_tag_non_string",
        "invalid_non_canonical_final_tag_in_alternatives",
        "invalid_non_string_reason",
        "invalid_empty_reason",
    ],
)
def test_phase6_compact_decision_outcome_matrix(case_id, decision_mutator, metrics_adjuster, should_pass, fail_match):
    assert build_decision_audit is not None, "build_decision_audit is absent"

    decision = _make_valid_compact_decision()
    decision_mutator(decision)

    metrics = {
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
            "reused_existing": 1,
            "created_new": 0,
            "resolution_decisions": [decision],
        },
    }
    metrics_adjuster(metrics)

    if should_pass:
        audit = build_decision_audit(
            benchmark="bm",
            case_id="c1",
            interaction_id="t1",
            note_prefix="2026-07-21-001-",
            memory_worthy=True,
            stage_status={"user_concepts": "LIVE", "assistant_concepts": "LIVE", "mapping": "LIVE", "pruning": "LIVE"},
            metrics=metrics,
        )
        rec = audit["metrics"]["pruning"]["resolution_decisions"][0]
        assert rec["outcome"] == decision["outcome"]
        assert tuple(rec.keys()) == (
            "group_key",
            "candidate_ids",
            "proposed_tags",
            "existing_alternatives",
            "model_checked",
            "outcome",
            "final_tag",
            "reason",
        )
    else:
        with pytest.raises(_err_type(), match=fail_match):
            build_decision_audit(
                benchmark="bm",
                case_id="c1",
                interaction_id="t1",
                note_prefix="2026-07-21-001-",
                memory_worthy=True,
                stage_status={"user_concepts": "LIVE", "assistant_concepts": "LIVE", "mapping": "LIVE", "pruning": "LIVE"},
                metrics=metrics,
            )


def test_compact_decision_accepts_six_component_paths():
    """Audit sidecars preserve the same six-component tag contract as runtime."""
    assert build_decision_audit is not None, "build_decision_audit is absent"

    tag = "activity/john/metal_detecting/found_coins/multiple_times"
    decision = _make_valid_compact_decision(
        proposed_tags=[tag],
        existing_alternatives=[tag],
        final_tag=tag,
    )
    metrics = {
        "mapping": {
            "proposed": 2, "retained": 2, "discarded": 0,
            "expected_candidates": 2, "lost_candidates": 0,
            "lost_candidate_ids": [],
        },
        "pruning": {
            "proposed": 2, "retained": 2, "discarded": 0,
            "proposed_tags": 2, "resolution_groups": 1,
            "deterministic_groups": 0, "model_resolved_groups": 1,
            "final_tags": 1, "merged": 1, "reused_existing": 1,
            "created_new": 0, "resolution_decisions": [decision],
        },
    }

    audit = build_decision_audit(
        benchmark="bm", case_id="c1", interaction_id="t1",
        note_prefix="2026-07-21-001-", memory_worthy=True,
        stage_status={key: "LIVE" for key in ("user_concepts", "assistant_concepts", "mapping", "pruning")},
        metrics=metrics,
    )
    assert audit["metrics"]["pruning"]["resolution_decisions"][0]["final_tag"] == tag


@pytest.mark.parametrize(
    "case_id, decisions, should_pass, fail_match",
    [
        (
            "valid_multiple_records_full_coverage",
            [
                _make_valid_compact_decision(group_key="8f8c0b6f9c5d36b2e6a779f46c05e11d25b8a5c1044751b2c501f11788f22f94", candidate_ids=["u1", "u2"], outcome="reuse_existing"),
                _make_valid_compact_decision(group_key="a1b2c3d4e5f60718293a4b5c6d7e8f90123456789abcdef0123456789abcdef0", candidate_ids=["u3"], outcome="isolated_new", model_checked=False, final_tag="activity/origami", proposed_tags=["activity/origami"], existing_alternatives=[]),
            ],
            True,
            None,
        ),
        (
            "invalid_missing_candidate_coverage",
            [
                _make_valid_compact_decision(candidate_ids=["u1"], outcome="retain_proposed", final_tag="activity/pottery_calming"),
            ],
            False,
            "coverage",
        ),
        (
            "invalid_duplicate_candidate_across_decisions",
            [
                _make_valid_compact_decision(group_key="1111111111111111111111111111111111111111111111111111111111111111", candidate_ids=["u1", "u2"]),
                _make_valid_compact_decision(group_key="2222222222222222222222222222222222222222222222222222222222222222", candidate_ids=["u2", "u3"]),
            ],
            False,
            "duplicate",
        ),
    ],
    ids=[
        "valid_multiple_records_full_coverage",
        "invalid_missing_candidate_coverage",
        "invalid_duplicate_candidate_across_decisions",
    ],
)
def test_phase6_compact_decision_multiple_records_coverage(case_id, decisions, should_pass, fail_match):
    assert build_decision_audit is not None, "build_decision_audit is absent"

    metrics = {
        "mapping": {
            "proposed": 3,
            "retained": 3,
            "discarded": 0,
            "expected_candidates": 3,
            "lost_candidates": 0,
            "lost_candidate_ids": [],
        },
        "pruning": {
            "proposed": 3,
            "retained": 3,
            "discarded": 0,
            "proposed_tags": 3,
            "resolution_groups": len(decisions),
            "deterministic_groups": sum(1 for d in decisions if not d.get("model_checked")),
            "model_resolved_groups": sum(1 for d in decisions if d.get("model_checked")),
            "final_tags": len(decisions),
            "merged": 3 - len(decisions),
            "reused_existing": sum(1 for d in decisions if d.get("outcome") in {"reuse_existing", "exact_existing"}),
            "created_new": sum(1 for d in decisions if d.get("outcome") in {"retain_proposed", "exact_proposed", "isolated_new"}),
            "resolution_decisions": decisions,
        },
    }

    if should_pass:
        audit = build_decision_audit(
            benchmark="bm",
            case_id="c1",
            interaction_id="t1",
            note_prefix="2026-07-21-001-",
            memory_worthy=True,
            stage_status={"user_concepts": "LIVE", "assistant_concepts": "LIVE", "mapping": "LIVE", "pruning": "LIVE"},
            metrics=metrics,
        )
        assert audit["metrics"]["pruning"]["resolution_decisions"] == decisions
        assert tuple(audit["metrics"]["pruning"]["resolution_decisions"][0].keys()) == (
            "group_key",
            "candidate_ids",
            "proposed_tags",
            "existing_alternatives",
            "model_checked",
            "outcome",
            "final_tag",
            "reason",
        )
    else:
        with pytest.raises(_err_type(), match=fail_match):
            build_decision_audit(
                benchmark="bm",
                case_id="c1",
                interaction_id="t1",
                note_prefix="2026-07-21-001-",
                memory_worthy=True,
                stage_status={"user_concepts": "LIVE", "assistant_concepts": "LIVE", "mapping": "LIVE", "pruning": "LIVE"},
                metrics=metrics,
            )


# ============================================================================
# Row 8: Fingerprint privacy
# ============================================================================
@pytest.mark.parametrize(
    "case_id, group_key, is_valid",
    [
        ("valid_64_lower_hex", "8f8c0b6f9c5d36b2e6a779f46c05e11d25b8a5c1044751b2c501f11788f22f94", True),
        ("invalid_uppercase_hex", "8F8C0B6F9C5D36B2E6A779F46C05E11D25B8A5C1044751B2C501F11788F22F94", False),
        ("invalid_short_len", "8f8c0b6f9c5d36b2e6a779f4", False),
        ("invalid_non_hex_chars", "8f8c0b6f9c5d36b2e6a779f46c05e11d25b8a5c1044751b2c501f11788f22fzz", False),
        ("invalid_ordinal_shorthand", "g1_of_1", False),
    ],
    ids=[
        "valid_64_lower_hex",
        "invalid_uppercase_hex",
        "invalid_short_len",
        "invalid_non_hex_chars",
        "invalid_ordinal_shorthand",
    ],
)
def test_phase6_group_key_is_internal_fingerprint(tmp_path: Path, case_id: str, group_key: str, is_valid: bool):
    assert build_decision_audit is not None, "build_decision_audit is absent"
    assert write_decision_audit_atomic is not None, "write_decision_audit_atomic is absent"
    assert load_decision_audit is not None, "load_decision_audit is absent"

    decision = _make_valid_compact_decision(group_key=group_key)
    audit = _make_valid_audit_dict()
    audit["metrics"]["pruning"]["resolution_decisions"] = [decision]

    if is_valid:
        written_path = write_decision_audit_atomic(tmp_path, audit)
        loaded = load_decision_audit(
            written_path,
            expected_benchmark=audit["benchmark"],
            expected_case_id=audit["case_id"],
            expected_interaction_id=audit["interaction_id"],
            expected_note_prefix=audit["note_prefix"],
        )
        assert loaded["metrics"]["pruning"]["resolution_decisions"][0]["group_key"] == group_key

        # Verify exact permitted nested schema
        assert tuple(loaded.keys()) == (
            "schema_version",
            "pipeline_version",
            "benchmark",
            "case_id",
            "interaction_id",
            "note_prefix",
            "memory_worthy",
            "stage_status",
            "metrics",
        )
        assert tuple(loaded["stage_status"].keys()) == ("user_concepts", "assistant_concepts", "mapping", "pruning")
        assert tuple(loaded["metrics"].keys()) == ("mapping", "pruning")
        assert tuple(loaded["metrics"]["pruning"]["resolution_decisions"][0].keys()) == (
            "group_key",
            "candidate_ids",
            "proposed_tags",
            "existing_alternatives",
            "model_checked",
            "outcome",
            "final_tag",
            "reason",
        )
    else:
        with pytest.raises(_err_type()):
            write_decision_audit_atomic(tmp_path, audit)


@pytest.mark.parametrize(
    "prohibited_field, sentinel_val",
    [
        ("candidate_content", "RAW_USER_UTTERANCE_TEXT_12345"),
        ("dialogue", "PRIVATE_CONVERSATION_HISTORY_67890"),
        ("prompt", "INTERNAL_SYSTEM_PROMPT_ABCDE"),
        ("secret", "SUPER_SECRET_TOKEN_XYZ"),
    ],
    ids=[
        "candidate_content",
        "dialogue",
        "prompt",
        "secret",
    ],
)
def test_phase6_prohibited_content_injection_rejected(prohibited_field: str, sentinel_val: str):
    assert build_decision_audit is not None, "build_decision_audit is absent"

    audit = _make_valid_audit_dict()
    # Inject prohibited field into decision record
    audit["metrics"]["pruning"]["resolution_decisions"][0][prohibited_field] = sentinel_val

    with pytest.raises(_err_type()):
        build_decision_audit(
            benchmark=audit["benchmark"],
            case_id=audit["case_id"],
            interaction_id=audit["interaction_id"],
            note_prefix=audit["note_prefix"],
            memory_worthy=True,
            stage_status=audit["stage_status"],
            metrics=audit["metrics"],
        )


# ============================================================================
# Row 9: Audit path and identity
# ============================================================================
@pytest.mark.parametrize(
    "case_id, interaction_id, should_pass",
    [
        ("plain_id", "turn-001", True),
        ("unicode_id", "turn-001-café-🍵", True),
        ("long_id", "turn-" + "a" * 256, True),
        ("slash_id", "session/01/turn-001", True),
        ("backslash_id", r"session\01\turn-001", True),
        ("dot_segment_id", "../../../etc/passwd", True),
        ("whitespace_distinct_id", " turn 001 ", True),
        ("empty_interaction_id", "", False),
        ("none_interaction_id", None, False),
        ("int_interaction_id", 12345, False),
    ],
    ids=[
        "plain_id",
        "unicode_id",
        "long_id",
        "slash_id",
        "backslash_id",
        "dot_segment_id",
        "whitespace_distinct_id",
        "empty_interaction_id",
        "none_interaction_id",
        "int_interaction_id",
    ],
)
def test_phase6_audit_path_unicode_long_separator_ids(tmp_path: Path, case_id: str, interaction_id: str, should_pass: bool):
    assert decision_audit_path is not None, "decision_audit_path is absent"
    assert build_decision_audit is not None, "build_decision_audit is absent"
    assert write_decision_audit_atomic is not None, "write_decision_audit_atomic is absent"
    assert load_decision_audit is not None, "load_decision_audit is absent"

    if not should_pass:
        with pytest.raises(_err_type()):
            decision_audit_path(tmp_path, interaction_id)
        with pytest.raises(_err_type()):
            build_decision_audit(
                benchmark="locomo",
                case_id="case_01",
                interaction_id=interaction_id,
                note_prefix="2026-07-21-001-",
                memory_worthy=True,
                stage_status={"user_concepts": "LIVE", "assistant_concepts": "LIVE", "mapping": "LIVE", "pruning": "LIVE"},
                metrics={"mapping": {}, "pruning": {}},
            )
        return

    expected_hash = hashlib.sha256(interaction_id.encode("utf-8")).hexdigest()
    path = decision_audit_path(tmp_path, interaction_id)

    assert path.parent == tmp_path / ".ingestion_audit"
    assert path.name == f"{expected_hash}.json"
    assert interaction_id not in str(path.relative_to(tmp_path))

    audit = _make_valid_audit_dict(interaction_id=interaction_id)
    written_path = write_decision_audit_atomic(tmp_path, audit)
    assert written_path == path

    loaded = load_decision_audit(
        written_path,
        expected_benchmark=audit["benchmark"],
        expected_case_id=audit["case_id"],
        expected_interaction_id=interaction_id,
        expected_note_prefix=audit["note_prefix"],
    )
    assert loaded["interaction_id"] == interaction_id


@pytest.mark.parametrize(
    "param_name, invalid_val",
    [
        ("benchmark_empty", ""),
        ("benchmark_int", 123),
        ("case_id_empty", ""),
        ("case_id_none", None),
        ("note_prefix_empty", ""),
        ("note_prefix_int", 456),
    ],
    ids=[
        "benchmark_empty",
        "benchmark_int",
        "case_id_empty",
        "case_id_none",
        "note_prefix_empty",
        "note_prefix_int",
    ],
)
def test_phase6_identity_argument_validation(tmp_path: Path, param_name: str, invalid_val: Any):
    assert build_decision_audit is not None, "build_decision_audit is absent"
    assert load_decision_audit is not None, "load_decision_audit is absent"

    kwargs = {
        "benchmark": "locomo",
        "case_id": "c1",
        "interaction_id": "t1",
        "note_prefix": "2026-07-21-001-",
    }
    if "benchmark" in param_name:
        kwargs["benchmark"] = invalid_val
    elif "case_id" in param_name:
        kwargs["case_id"] = invalid_val
    elif "note_prefix" in param_name:
        kwargs["note_prefix"] = invalid_val

    with pytest.raises(_err_type()):
        build_decision_audit(
            benchmark=kwargs["benchmark"],
            case_id=kwargs["case_id"],
            interaction_id=kwargs["interaction_id"],
            note_prefix=kwargs["note_prefix"],
            memory_worthy=True,
            stage_status={"user_concepts": "LIVE", "assistant_concepts": "LIVE", "mapping": "LIVE", "pruning": "LIVE"},
            metrics={"mapping": {}, "pruning": {}},
        )


@pytest.mark.parametrize(
    "mismatch_arg, invalid_val",
    [
        ("expected_benchmark_mismatch", "wrong_bm"),
        ("expected_benchmark_empty", ""),
        ("expected_benchmark_int", 123),
        ("expected_case_mismatch", "wrong_case"),
        ("expected_case_empty", ""),
        ("expected_case_none", None),
        ("expected_interaction_mismatch", "wrong_int"),
        ("expected_interaction_empty", ""),
        ("expected_interaction_none", None),
        ("expected_prefix_mismatch", "wrong_prefix"),
        ("expected_prefix_empty", ""),
        ("expected_prefix_int", 999),
    ],
    ids=[
        "expected_benchmark_mismatch",
        "expected_benchmark_empty",
        "expected_benchmark_int",
        "expected_case_mismatch",
        "expected_case_empty",
        "expected_case_none",
        "expected_interaction_mismatch",
        "expected_interaction_empty",
        "expected_interaction_none",
        "expected_prefix_mismatch",
        "expected_prefix_empty",
        "expected_prefix_int",
    ],
)
def test_phase6_loader_argument_validation_and_mismatch(tmp_path: Path, mismatch_arg: str, invalid_val: Any):
    assert write_decision_audit_atomic is not None, "write_decision_audit_atomic is absent"
    assert load_decision_audit is not None, "load_decision_audit is absent"

    audit = _make_valid_audit_dict(benchmark="locomo-🍵", case_id="c_01-café", interaction_id="t_001", note_prefix="2026-07-21-001-日本語-prefix-")
    path = write_decision_audit_atomic(tmp_path, audit)

    kwargs = {
        "expected_benchmark": "locomo-🍵",
        "expected_case_id": "c_01-café",
        "expected_interaction_id": "t_001",
        "expected_note_prefix": "2026-07-21-001-日本語-prefix-",
    }
    if "expected_benchmark" in mismatch_arg:
        kwargs["expected_benchmark"] = invalid_val
    elif "expected_case" in mismatch_arg:
        kwargs["expected_case_id"] = invalid_val
    elif "expected_interaction" in mismatch_arg:
        kwargs["expected_interaction_id"] = invalid_val
    elif "expected_prefix" in mismatch_arg:
        kwargs["expected_note_prefix"] = invalid_val

    with pytest.raises(_err_type()):
        load_decision_audit(path, **kwargs)

    # Valid load preserves exact unicode code points across all 4 identity fields
    loaded = load_decision_audit(
        path,
        expected_benchmark="locomo-🍵",
        expected_case_id="c_01-café",
        expected_interaction_id="t_001",
        expected_note_prefix="2026-07-21-001-日本語-prefix-",
    )
    assert loaded["benchmark"] == "locomo-🍵"
    assert loaded["case_id"] == "c_01-café"
    assert loaded["interaction_id"] == "t_001"
    assert loaded["note_prefix"] == "2026-07-21-001-日本語-prefix-"


# ============================================================================
# Row 10: Schema, bytes, and immutability
# ============================================================================
@pytest.mark.parametrize(
    "case_id, mutation_fn, should_pass, fail_match, test_builder",
    [
        ("valid_baseline", lambda a: None, True, None, True),
        ("valid_all_stage_cache_and_skip_statuses", lambda a: a["stage_status"].update({"user_concepts": "cache", "assistant_concepts": "skip", "mapping": "skip", "pruning": "cache"}), True, None, True),
        ("valid_with_optional_mapping_fields", lambda a: a["metrics"]["mapping"].update({"recovered_reserved_preference_prefixes": 1, "canonical_root_rewrites": 2, "clock_separator_normalizations": 3}), True, None, True),
        ("valid_empty_mapping_and_pruning", lambda a: a.update({"memory_worthy": False, "metrics": {"mapping": {}, "pruning": {}}}), True, None, True),
        ("missing_schema_version", lambda a: a.pop("schema_version"), False, r"schema_version", False),
        ("wrong_schema_version", lambda a: a.update({"schema_version": "v1"}), False, r"schema_version", False),
        ("wrong_pipeline_version", lambda a: a.update({"pipeline_version": "v1"}), False, r"pipeline_version", False),
        ("missing_stage_status_key", lambda a: a["stage_status"].pop("pruning"), False, r"stage_status", True),
        ("extra_stage_status_key", lambda a: a["stage_status"].update({"unexpected": "LIVE"}), False, r"stage_status|unexpected|extra", True),
        ("invalid_stage_status_val", lambda a: a["stage_status"].update({"pruning": "complete"}), False, r"stage_status|status", True),
        ("invalid_stage_status_success", lambda a: a["stage_status"].update({"pruning": "success"}), False, r"stage_status|status", True),
        ("invalid_stage_status_case", lambda a: a["stage_status"].update({"pruning": "live"}), False, r"stage_status|status", True),
        ("invalid_stage_status_unhashable_list", lambda a: a["stage_status"].update({"pruning": ["LIVE"]}), False, r"stage_status|status", True),
        ("invalid_stage_status_unhashable_dict", lambda a: a["stage_status"].update({"pruning": {"status": "LIVE"}}), False, r"stage_status|status", True),
        ("missing_metrics_mapping_key", lambda a: a["metrics"].pop("mapping"), False, r"mapping", True),
        ("missing_metrics_pruning_key", lambda a: a["metrics"].pop("pruning"), False, r"pruning", True),
        ("extra_metrics_key", lambda a: a["metrics"].update({"unexpected": {}}), False, r"metrics|unexpected|extra", True),
        ("extra_top_level_key", lambda a: a.update({"unexpected": 123}), False, r"unexpected|extra", False),
        ("non_bool_memory_worthy_str", lambda a: a.update({"memory_worthy": "true"}), False, r"memory_worthy|bool", True),
        ("non_bool_memory_worthy_int", lambda a: a.update({"memory_worthy": 1}), False, r"memory_worthy|bool", True),
        # Mapping required keys
        ("missing_mapping_proposed", lambda a: a["metrics"]["mapping"].pop("proposed"), False, r"proposed", True),
        ("missing_mapping_retained", lambda a: a["metrics"]["mapping"].pop("retained"), False, r"retained", True),
        ("missing_mapping_discarded", lambda a: a["metrics"]["mapping"].pop("discarded"), False, r"discarded", True),
        ("missing_mapping_expected", lambda a: a["metrics"]["mapping"].pop("expected_candidates"), False, r"expected_candidates", True),
        ("missing_mapping_lost", lambda a: a["metrics"]["mapping"].pop("lost_candidates"), False, r"lost_candidates", True),
        ("missing_mapping_lost_ids", lambda a: a["metrics"]["mapping"].pop("lost_candidate_ids"), False, r"lost_candidate_ids", True),
        ("extra_mapping_key", lambda a: a["metrics"]["mapping"].update({"unexpected": 1}), False, r"mapping|unexpected|extra", True),
        # Mapping plain-integer and negative rejection
        ("mapping_bool_proposed", lambda a: a["metrics"]["mapping"].update({"proposed": True}), False, r"integer|bool", True),
        ("mapping_bool_retained", lambda a: a["metrics"]["mapping"].update({"retained": True}), False, r"integer|bool", True),
        ("mapping_bool_discarded", lambda a: a["metrics"]["mapping"].update({"discarded": True}), False, r"integer|bool", True),
        ("mapping_bool_expected", lambda a: a["metrics"]["mapping"].update({"expected_candidates": True}), False, r"integer|bool", True),
        ("mapping_bool_lost", lambda a: a["metrics"]["mapping"].update({"lost_candidates": True}), False, r"integer|bool", True),
        ("mapping_bool_canonical_rewrites", lambda a: a["metrics"]["mapping"].update({"canonical_root_rewrites": True}), False, r"integer|bool", True),
        ("mapping_bool_recovered_prefixes", lambda a: a["metrics"]["mapping"].update({"recovered_reserved_preference_prefixes": True}), False, r"integer|bool", True),
        ("mapping_bool_clock_separator_normalizations", lambda a: a["metrics"]["mapping"].update({"clock_separator_normalizations": True}), False, r"integer|bool", True),
        ("mapping_negative_proposed", lambda a: a["metrics"]["mapping"].update({"proposed": -1}), False, r"non-negative|negative|>=\s*0", True),
        ("mapping_negative_retained", lambda a: a["metrics"]["mapping"].update({"retained": -1}), False, r"non-negative|negative|>=\s*0", True),
        ("mapping_negative_discarded", lambda a: a["metrics"]["mapping"].update({"discarded": -1}), False, r"non-negative|negative|>=\s*0", True),
        ("mapping_negative_expected", lambda a: a["metrics"]["mapping"].update({"expected_candidates": -1}), False, r"non-negative|negative|>=\s*0", True),
        ("mapping_negative_lost", lambda a: a["metrics"]["mapping"].update({"lost_candidates": -1}), False, r"non-negative|negative|>=\s*0", True),
        ("mapping_negative_canonical_rewrites", lambda a: a["metrics"]["mapping"].update({"canonical_root_rewrites": -1}), False, r"non-negative|negative|>=\s*0", True),
        ("mapping_negative_recovered_prefixes", lambda a: a["metrics"]["mapping"].update({"recovered_reserved_preference_prefixes": -1}), False, r"non-negative|negative|>=\s*0", True),
        ("mapping_negative_clock_separator_normalizations", lambda a: a["metrics"]["mapping"].update({"clock_separator_normalizations": -1}), False, r"non-negative|negative|>=\s*0", True),
        # Mapping lost_candidate_ids rules
        ("mapping_lost_ids_non_string_element", lambda a: a["metrics"]["mapping"].update({"expected_candidates": 3, "lost_candidates": 1, "lost_candidate_ids": [123]}), False, r"\bstr(?:ing)?\b", True),
        ("mapping_lost_ids_empty_string_element", lambda a: a["metrics"]["mapping"].update({"expected_candidates": 3, "lost_candidates": 1, "lost_candidate_ids": [""]}), False, r"empty|non-empty", True),
        ("mapping_lost_ids_duplicates", lambda a: a["metrics"]["mapping"].update({"expected_candidates": 4, "lost_candidates": 2, "lost_candidate_ids": ["u1", "u1"]}), False, r"duplicate|unique", True),
        ("mapping_lost_ids_len_mismatch", lambda a: a["metrics"]["mapping"].update({"lost_candidates": 1, "lost_candidate_ids": []}), False, r"length|count", True),
        # Mapping invariants
        ("mapping_proposed_sum_mismatch", lambda a: a["metrics"]["mapping"].update({"proposed": 5, "expected_candidates": 5}), False, r"proposed|retained|discarded", True),
        ("mapping_expected_sum_mismatch", lambda a: a["metrics"]["mapping"].update({"expected_candidates": 5}), False, r"expected_candidates|proposed|lost_candidates", True),
        # Pruning required keys
        ("missing_pruning_proposed", lambda a: a["metrics"]["pruning"].pop("proposed"), False, r"proposed", True),
        ("missing_pruning_retained", lambda a: a["metrics"]["pruning"].pop("retained"), False, r"retained", True),
        ("missing_pruning_discarded", lambda a: a["metrics"]["pruning"].pop("discarded"), False, r"discarded", True),
        ("missing_pruning_proposed_tags", lambda a: a["metrics"]["pruning"].pop("proposed_tags"), False, r"proposed_tags", True),
        ("missing_pruning_resolution_groups", lambda a: a["metrics"]["pruning"].pop("resolution_groups"), False, r"resolution_groups", True),
        ("missing_pruning_deterministic_groups", lambda a: a["metrics"]["pruning"].pop("deterministic_groups"), False, r"deterministic_groups", True),
        ("missing_pruning_model_resolved_groups", lambda a: a["metrics"]["pruning"].pop("model_resolved_groups"), False, r"model_resolved_groups", True),
        ("missing_pruning_final_tags", lambda a: a["metrics"]["pruning"].pop("final_tags"), False, r"final_tags", True),
        ("missing_pruning_merged", lambda a: a["metrics"]["pruning"].pop("merged"), False, r"merged", True),
        ("missing_pruning_reused_existing", lambda a: a["metrics"]["pruning"].pop("reused_existing"), False, r"reused_existing", True),
        ("missing_pruning_created_new", lambda a: a["metrics"]["pruning"].pop("created_new"), False, r"created_new", True),
        ("missing_pruning_resolution_decisions", lambda a: a["metrics"]["pruning"].pop("resolution_decisions"), False, r"resolution_decisions", True),
        ("extra_pruning_key", lambda a: a["metrics"]["pruning"].update({"unexpected": 123}), False, r"pruning|unexpected|extra", True),
        # Pruning plain-integer and negative rejection
        ("pruning_bool_proposed", lambda a: a["metrics"]["pruning"].update({"proposed": True}), False, r"integer|bool", True),
        ("pruning_bool_retained", lambda a: a["metrics"]["pruning"].update({"retained": True}), False, r"integer|bool", True),
        ("pruning_bool_discarded", lambda a: a["metrics"]["pruning"].update({"discarded": True}), False, r"integer|bool", True),
        ("pruning_bool_proposed_tags", lambda a: a["metrics"]["pruning"].update({"proposed_tags": True}), False, r"integer|bool", True),
        ("pruning_bool_resolution_groups", lambda a: a["metrics"]["pruning"].update({"resolution_groups": True}), False, r"integer|bool", True),
        ("pruning_bool_deterministic_groups", lambda a: a["metrics"]["pruning"].update({"deterministic_groups": True}), False, r"integer|bool", True),
        ("pruning_bool_model_resolved_groups", lambda a: a["metrics"]["pruning"].update({"model_resolved_groups": True}), False, r"integer|bool", True),
        ("pruning_bool_final_tags", lambda a: a["metrics"]["pruning"].update({"final_tags": True}), False, r"integer|bool", True),
        ("pruning_bool_merged", lambda a: a["metrics"]["pruning"].update({"merged": True}), False, r"integer|bool", True),
        ("pruning_bool_reused_existing", lambda a: a["metrics"]["pruning"].update({"reused_existing": True}), False, r"integer|bool", True),
        ("pruning_bool_created_new", lambda a: a["metrics"]["pruning"].update({"created_new": True}), False, r"integer|bool", True),
        ("pruning_negative_proposed", lambda a: a["metrics"]["pruning"].update({"proposed": -1}), False, r"non-negative|negative|>=\s*0", True),
        ("pruning_negative_retained", lambda a: a["metrics"]["pruning"].update({"retained": -1}), False, r"non-negative|negative|>=\s*0", True),
        ("pruning_negative_discarded", lambda a: a["metrics"]["pruning"].update({"discarded": -1}), False, r"non-negative|negative|>=\s*0", True),
        ("pruning_negative_proposed_tags", lambda a: a["metrics"]["pruning"].update({"proposed_tags": -1}), False, r"non-negative|negative|>=\s*0", True),
        ("pruning_negative_resolution_groups", lambda a: a["metrics"]["pruning"].update({"resolution_groups": -1}), False, r"non-negative|negative|>=\s*0", True),
        ("pruning_negative_deterministic_groups", lambda a: a["metrics"]["pruning"].update({"deterministic_groups": -1}), False, r"non-negative|negative|>=\s*0", True),
        ("pruning_negative_model_resolved_groups", lambda a: a["metrics"]["pruning"].update({"model_resolved_groups": -1}), False, r"non-negative|negative|>=\s*0", True),
        ("pruning_negative_final_tags", lambda a: a["metrics"]["pruning"].update({"final_tags": -1}), False, r"non-negative|negative|>=\s*0", True),
        ("pruning_negative_merged", lambda a: a["metrics"]["pruning"].update({"merged": -1}), False, r"non-negative|negative|>=\s*0", True),
        ("pruning_negative_reused_existing", lambda a: a["metrics"]["pruning"].update({"reused_existing": -1}), False, r"non-negative|negative|>=\s*0", True),
        ("pruning_negative_created_new", lambda a: a["metrics"]["pruning"].update({"created_new": -1}), False, r"non-negative|negative|>=\s*0", True),
        # Pruning invariants
        ("pruning_discarded_nonzero", lambda a: a["metrics"]["pruning"].update({"discarded": 1}), False, r"discarded|0", True),
        ("pruning_retained_mismatch", lambda a: a["metrics"]["pruning"].update({"proposed": 4, "retained": 3}), False, r"retained|proposed", True),
        ("pruning_resolution_groups_mismatch", lambda a: a["metrics"]["pruning"].update({"resolution_groups": 3}), False, r"resolution_groups|deterministic|model_resolved", True),
        ("pruning_final_tags_sum_mismatch", lambda a: a["metrics"]["pruning"].update({"reused_existing": 0, "created_new": 0}), False, r"final_tags|reused_existing|created_new", True),
        ("pruning_merged_invariant_mismatch", lambda a: a["metrics"]["pruning"].update({"merged": 0}), False, r"merged|proposed_tags|final_tags", True),
        ("pruning_final_tags_exceeds_retained", lambda a: a["metrics"]["pruning"].update({"proposed": 2, "retained": 2, "proposed_tags": 2, "resolution_groups": 2, "deterministic_groups": 0, "model_resolved_groups": 2, "final_tags": 3, "merged": 0, "reused_existing": 2, "created_new": 1}), False, r"final_tags|retained", True),
    ],
    ids=[
        "valid_baseline",
        "valid_all_stage_cache_and_skip_statuses",
        "valid_with_optional_mapping_fields",
        "valid_empty_mapping_and_pruning",
        "missing_schema_version",
        "wrong_schema_version",
        "wrong_pipeline_version",
        "missing_stage_status_key",
        "extra_stage_status_key",
        "invalid_stage_status_val",
        "invalid_stage_status_success",
        "invalid_stage_status_case",
        "invalid_stage_status_unhashable_list",
        "invalid_stage_status_unhashable_dict",
        "missing_metrics_mapping_key",
        "missing_metrics_pruning_key",
        "extra_metrics_key",
        "extra_top_level_key",
        "non_bool_memory_worthy_str",
        "non_bool_memory_worthy_int",
        "missing_mapping_proposed",
        "missing_mapping_retained",
        "missing_mapping_discarded",
        "missing_mapping_expected",
        "missing_mapping_lost",
        "missing_mapping_lost_ids",
        "extra_mapping_key",
        "mapping_bool_proposed",
        "mapping_bool_retained",
        "mapping_bool_discarded",
        "mapping_bool_expected",
        "mapping_bool_lost",
        "mapping_bool_canonical_rewrites",
        "mapping_bool_recovered_prefixes",
        "mapping_bool_clock_separator_normalizations",
        "mapping_negative_proposed",
        "mapping_negative_retained",
        "mapping_negative_discarded",
        "mapping_negative_expected",
        "mapping_negative_lost",
        "mapping_negative_canonical_rewrites",
        "mapping_negative_recovered_prefixes",
        "mapping_negative_clock_separator_normalizations",
        "mapping_lost_ids_non_string_element",
        "mapping_lost_ids_empty_string_element",
        "mapping_lost_ids_duplicates",
        "mapping_lost_ids_len_mismatch",
        "mapping_proposed_sum_mismatch",
        "mapping_expected_sum_mismatch",
        "missing_pruning_proposed",
        "missing_pruning_retained",
        "missing_pruning_discarded",
        "missing_pruning_proposed_tags",
        "missing_pruning_resolution_groups",
        "missing_pruning_deterministic_groups",
        "missing_pruning_model_resolved_groups",
        "missing_pruning_final_tags",
        "missing_pruning_merged",
        "missing_pruning_reused_existing",
        "missing_pruning_created_new",
        "missing_pruning_resolution_decisions",
        "extra_pruning_key",
        "pruning_bool_proposed",
        "pruning_bool_retained",
        "pruning_bool_discarded",
        "pruning_bool_proposed_tags",
        "pruning_bool_resolution_groups",
        "pruning_bool_deterministic_groups",
        "pruning_bool_model_resolved_groups",
        "pruning_bool_final_tags",
        "pruning_bool_merged",
        "pruning_bool_reused_existing",
        "pruning_bool_created_new",
        "pruning_negative_proposed",
        "pruning_negative_retained",
        "pruning_negative_discarded",
        "pruning_negative_proposed_tags",
        "pruning_negative_resolution_groups",
        "pruning_negative_deterministic_groups",
        "pruning_negative_model_resolved_groups",
        "pruning_negative_final_tags",
        "pruning_negative_merged",
        "pruning_negative_reused_existing",
        "pruning_negative_created_new",
        "pruning_discarded_nonzero",
        "pruning_retained_mismatch",
        "pruning_resolution_groups_mismatch",
        "pruning_final_tags_sum_mismatch",
        "pruning_merged_invariant_mismatch",
        "pruning_final_tags_exceeds_retained",
    ],
)
def test_phase6_audit_schema_bytes_and_validation_matrix(
    tmp_path: Path, case_id: str, mutation_fn: Any, should_pass: bool, fail_match: Optional[str], test_builder: bool
):
    assert build_decision_audit is not None, "build_decision_audit is absent"
    assert write_decision_audit_atomic is not None, "write_decision_audit_atomic is absent"
    assert load_decision_audit is not None, "load_decision_audit is absent"

    # Production exports verification
    assert AUDIT_SCHEMA_VERSION == EXPECTED_SCHEMA_VERSION
    assert FOUR_PASS_PIPELINE_VERSION == EXPECTED_PIPELINE_VERSION

    audit = _make_valid_audit_dict()
    mutation_fn(audit)

    if should_pass:
        # 1. Test builder on valid input
        built = build_decision_audit(
            benchmark=audit["benchmark"],
            case_id=audit["case_id"],
            interaction_id=audit["interaction_id"],
            note_prefix=audit["note_prefix"],
            memory_worthy=audit["memory_worthy"],
            stage_status=audit["stage_status"],
            metrics=audit["metrics"],
        )
        assert built == audit

        # 2. Test writer on valid input
        p1 = write_decision_audit_atomic(tmp_path / "c1", audit)
        b1 = p1.read_bytes()

        # Exact canonical UTF-8 bytes matching json.dumps specification
        expected_bytes = json.dumps(
            audit,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8") + b"\n"
        assert b1 == expected_bytes

        # 3. Test loader on valid written file
        loaded = load_decision_audit(
            p1,
            expected_benchmark=audit["benchmark"],
            expected_case_id=audit["case_id"],
            expected_interaction_id=audit["interaction_id"],
            expected_note_prefix=audit["note_prefix"],
        )
        assert list(loaded.keys()) == [
            "schema_version",
            "pipeline_version",
            "benchmark",
            "case_id",
            "interaction_id",
            "note_prefix",
            "memory_worthy",
            "stage_status",
            "metrics",
        ]
        assert list(loaded["stage_status"].keys()) == [
            "user_concepts",
            "assistant_concepts",
            "mapping",
            "pruning",
        ]
        assert loaded["schema_version"] == EXPECTED_SCHEMA_VERSION
        assert loaded["pipeline_version"] == EXPECTED_PIPELINE_VERSION
    else:
        # 1. Test builder rejection (when input is a builder-managed parameter)
        if test_builder:
            with pytest.raises(_err_type(), match=fail_match):
                build_decision_audit(
                    benchmark=audit.get("benchmark", "bm"),
                    case_id=audit.get("case_id", "c1"),
                    interaction_id=audit.get("interaction_id", "t1"),
                    note_prefix=audit.get("note_prefix", "2026-07-21-001-"),
                    memory_worthy=audit.get("memory_worthy", True),
                    stage_status=audit.get("stage_status", {}),
                    metrics=audit.get("metrics", {}),
                )

        # 2. Test writer rejection
        with pytest.raises(_err_type(), match=fail_match):
            write_decision_audit_atomic(tmp_path / f"write_{case_id}", audit)

        # 3. Test loader rejection against manually persisted malformed JSON
        malformed_file = tmp_path / f"load_{case_id}.json"
        malformed_file.write_text(json.dumps(audit), encoding="utf-8")
        with pytest.raises(_err_type(), match=fail_match):
            load_decision_audit(
                malformed_file,
                expected_benchmark=audit.get("benchmark", "bm"),
                expected_case_id=audit.get("case_id", "c1"),
                expected_interaction_id=audit.get("interaction_id", "t1"),
                expected_note_prefix=audit.get("note_prefix", "2026-07-21-001-"),
            )


def test_phase6_audit_loader_malformed_json_and_schema_rejection(tmp_path: Path):
    assert load_decision_audit is not None, "load_decision_audit is absent"

    audit_file = tmp_path / "corrupt.json"

    # 1. Malformed JSON syntax
    audit_file.write_text("{corrupted json syntax", encoding="utf-8")
    with pytest.raises(_err_type()):
        load_decision_audit(audit_file, expected_benchmark="bm", expected_case_id="c1", expected_interaction_id="t1", expected_note_prefix="p-")

    # 2. Malformed load-time schema (e.g. valid JSON but missing schema_version)
    audit_file.write_text(json.dumps({"pipeline_version": "v2"}), encoding="utf-8")
    with pytest.raises(_err_type()):
        load_decision_audit(audit_file, expected_benchmark="bm", expected_case_id="c1", expected_interaction_id="t1", expected_note_prefix="p-")


def test_phase6_audit_caller_immutability_and_deep_fresh_nesting(tmp_path: Path):
    assert build_decision_audit is not None, "build_decision_audit is absent"
    assert write_decision_audit_atomic is not None, "write_decision_audit_atomic is absent"

    input_stage_status = {"user_concepts": "LIVE", "assistant_concepts": "LIVE", "mapping": "LIVE", "pruning": "LIVE"}
    decision = _make_valid_compact_decision()
    input_metrics = {
        "mapping": {
            "proposed": 2,
            "retained": 2,
            "discarded": 0,
            "expected_candidates": 3,
            "lost_candidates": 1,
            "lost_candidate_ids": ["u_lost_1"],
            "canonical_root_rewrites": 1,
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
            "reused_existing": 1,
            "created_new": 0,
            "resolution_decisions": [decision],
        },
    }

    audit = build_decision_audit(
        benchmark="bm",
        case_id="c1",
        interaction_id="t1",
        note_prefix="2026-07-21-001-",
        memory_worthy=True,
        stage_status=input_stage_status,
        metrics=input_metrics,
    )

    # Deep freshness: nested objects and lists are not aliased
    assert audit["stage_status"] is not input_stage_status
    assert audit["metrics"] is not input_metrics
    assert audit["metrics"]["mapping"] is not input_metrics["mapping"]
    assert audit["metrics"]["mapping"]["lost_candidate_ids"] is not input_metrics["mapping"]["lost_candidate_ids"]
    assert audit["metrics"]["pruning"] is not input_metrics["pruning"]
    assert audit["metrics"]["pruning"]["resolution_decisions"] is not input_metrics["pruning"]["resolution_decisions"]
    assert audit["metrics"]["pruning"]["resolution_decisions"][0] is not decision
    assert audit["metrics"]["pruning"]["resolution_decisions"][0]["candidate_ids"] is not decision["candidate_ids"]

    # Mutating caller inputs after build does not mutate built audit
    input_stage_status["pruning"] = "corrupted"
    input_metrics["mapping"]["proposed"] = 999
    input_metrics["mapping"]["lost_candidate_ids"].append("u_corrupted")
    decision["candidate_ids"].append("u_corrupted")
    assert audit["stage_status"]["pruning"] == "LIVE"
    assert audit["metrics"]["mapping"]["proposed"] == 2
    assert audit["metrics"]["mapping"]["lost_candidate_ids"] == ["u_lost_1"]
    assert audit["metrics"]["pruning"]["resolution_decisions"][0]["candidate_ids"] == ["u1", "u2"]

    # 1. Caller immutability on builder validation failure (constructed afresh with single defect)
    fresh_valid_metrics = _make_valid_audit_dict()["metrics"]
    invalid_builder_metrics = copy.deepcopy(fresh_valid_metrics)
    invalid_builder_metrics["mapping"]["proposed"] = 999
    invalid_builder_copy = copy.deepcopy(invalid_builder_metrics)
    with pytest.raises(_err_type()):
        build_decision_audit(
            benchmark="bm",
            case_id="c1",
            interaction_id="t1",
            note_prefix="2026-07-21-001-",
            memory_worthy=True,
            stage_status={"user_concepts": "LIVE", "assistant_concepts": "LIVE", "mapping": "LIVE", "pruning": "LIVE"},
            metrics=invalid_builder_metrics,
        )
    assert invalid_builder_metrics == invalid_builder_copy

    # 2. Caller immutability on writer validation failure (otherwise-valid audit with one defect)
    invalid_writer_audit = _make_valid_audit_dict()
    invalid_writer_audit["metrics"]["mapping"]["proposed"] = 999
    invalid_writer_copy = copy.deepcopy(invalid_writer_audit)
    with pytest.raises(_err_type()):
        write_decision_audit_atomic(tmp_path / "writer_fail", invalid_writer_audit)
    assert invalid_writer_audit == invalid_writer_copy

    # 3. Caller immutability on writer I/O failure (otherwise-valid audit, blocked filesystem)
    valid_writer_audit = _make_valid_audit_dict()
    valid_writer_copy = copy.deepcopy(valid_writer_audit)
    blocked_path = tmp_path / "blocked_case_file"
    blocked_path.write_text("ordinary file blocking directory creation", encoding="utf-8")
    with pytest.raises(OSError):
        write_decision_audit_atomic(blocked_path, valid_writer_audit)
    assert valid_writer_audit == valid_writer_copy


# ============================================================================
# Row 11: Atomic persistence and idempotence
# ============================================================================
@pytest.mark.parametrize(
    "case_id, allow_replace, mutate_existing, same_identity, failure_injection, should_succeed",
    [
        ("initial_write", False, False, True, None, True),
        ("identical_replay", False, False, True, None, True),
        ("conflict_replace_false", False, True, True, None, False),
        ("conflict_replace_true_same_id", True, True, True, None, True),
        ("conflict_replace_true_diff_schema", True, True, False, "diff_schema", False),
        ("conflict_replace_true_diff_pipeline", True, True, False, "diff_pipeline", False),
        ("conflict_replace_true_diff_benchmark", True, True, False, "diff_bm", False),
        ("conflict_replace_true_diff_case", True, True, False, "diff_case", False),
        ("conflict_replace_true_diff_interaction", True, True, False, "diff_int", False),
        ("conflict_replace_true_diff_prefix", True, True, False, "diff_prefix", False),
        ("validation_before_io_no_dir_created", False, False, True, "invalid_audit_pre_io", False),
        ("temp_write_failure_cleans_temp_preserves_orig", True, True, True, "temp_write_failure", False),
        ("flush_failure_cleans_temp_preserves_orig", True, True, True, "flush_failure", False),
        ("fsync_failure_cleans_temp_preserves_orig", True, True, True, "fsync_failure", False),
        ("replace_failure_cleans_temp_preserves_orig", True, True, True, "replace_failure", False),
    ],
    ids=[
        "initial_write",
        "identical_replay",
        "conflict_replace_false",
        "conflict_replace_true_same_id",
        "conflict_replace_true_diff_schema",
        "conflict_replace_true_diff_pipeline",
        "conflict_replace_true_diff_benchmark",
        "conflict_replace_true_diff_case",
        "conflict_replace_true_diff_interaction",
        "conflict_replace_true_diff_prefix",
        "validation_before_io_no_dir_created",
        "temp_write_failure_cleans_temp_preserves_orig",
        "flush_failure_cleans_temp_preserves_orig",
        "fsync_failure_cleans_temp_preserves_orig",
        "replace_failure_cleans_temp_preserves_orig",
    ],
)
def test_phase6_atomic_write_failure_and_replace_matrix(
    tmp_path: Path, monkeypatch, case_id: str, allow_replace: bool, mutate_existing: bool, same_identity: bool, failure_injection: str, should_succeed: bool
):
    assert write_decision_audit_atomic is not None, "write_decision_audit_atomic is absent"
    assert load_decision_audit is not None, "load_decision_audit is absent"

    case_dir = tmp_path / "case_01"

    if failure_injection == "invalid_audit_pre_io":
        uncreated_case_dir = tmp_path / "never_created_case_dir"
        invalid_audit = {"schema_version": "invalid"}
        with pytest.raises(_err_type()):
            write_decision_audit_atomic(uncreated_case_dir, invalid_audit)
        assert not uncreated_case_dir.exists()
        assert not (uncreated_case_dir / ".ingestion_audit").exists()
        return

    audit1 = _make_valid_audit_dict(case_id="case_01", interaction_id="turn_001")
    path1 = write_decision_audit_atomic(case_dir, audit1)
    assert path1.exists()
    original_bytes = path1.read_bytes()

    if case_id == "initial_write":
        assert path1.is_file()
        assert same_identity is True
        return

    if case_id == "identical_replay":
        path2 = write_decision_audit_atomic(case_dir, audit1, allow_replace_uncommitted=False)
        assert path2 == path1
        assert path2.read_bytes() == original_bytes
        return

    audit2 = _make_valid_audit_dict(case_id="case_01", interaction_id="turn_001")
    path_other = None
    conflicting_canonical_bytes = None

    if mutate_existing:
        audit2["metrics"]["mapping"]["canonical_root_rewrites"] = 99
        if failure_injection == "diff_schema":
            audit2["schema_version"] = "other_schema_v2"
        elif failure_injection == "diff_pipeline":
            audit2["pipeline_version"] = "other_pipeline_v3"
        elif failure_injection == "diff_bm":
            audit2["benchmark"] = "other_bm"
        elif failure_injection == "diff_case":
            audit2["case_id"] = "other_case"
        elif failure_injection == "diff_int":
            # For diff_int, seed canonical existing audit at the other_int hash path with body interaction_id="turn_001"
            audit2["interaction_id"] = "other_int"
            h_other = hashlib.sha256(b"other_int").hexdigest()
            path_other = case_dir / ".ingestion_audit" / f"{h_other}.json"
            conflicting_existing = _make_valid_audit_dict(case_id="case_01", interaction_id="turn_001")
            conflicting_canonical_bytes = json.dumps(
                conflicting_existing, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode("utf-8") + b"\n"
            path_other.write_bytes(conflicting_canonical_bytes)
        elif failure_injection == "diff_prefix":
            audit2["note_prefix"] = "2026-07-21-999-"

    audit_dir = case_dir / ".ingestion_audit"
    pre_inventory = set(p.name for p in audit_dir.iterdir())

    if failure_injection == "temp_write_failure":
        real_open = open

        def fail_write(*args, **kwargs):
            handle = real_open(*args, **kwargs)
            handle.write = lambda *a, **k: (_ for _ in ()).throw(OSError("simulated disk write error"))
            return handle

        monkeypatch.setattr("builtins.open", fail_write)
        with pytest.raises(OSError):
            write_decision_audit_atomic(case_dir, audit2, allow_replace_uncommitted=True)
        assert path1.read_bytes() == original_bytes
        post_inventory = set(p.name for p in audit_dir.iterdir())
        assert post_inventory == pre_inventory
        return

    if failure_injection == "flush_failure":
        real_open = open

        def fail_flush(*args, **kwargs):
            handle = real_open(*args, **kwargs)
            handle.flush = lambda: (_ for _ in ()).throw(OSError("simulated flush error"))
            return handle

        monkeypatch.setattr("builtins.open", fail_flush)
        with pytest.raises(OSError):
            write_decision_audit_atomic(case_dir, audit2, allow_replace_uncommitted=True)
        assert path1.read_bytes() == original_bytes
        post_inventory = set(p.name for p in audit_dir.iterdir())
        assert post_inventory == pre_inventory
        return

    if failure_injection == "fsync_failure":
        def fail_fsync(fd):
            raise OSError("simulated fsync error")

        monkeypatch.setattr(os, "fsync", fail_fsync)
        with pytest.raises(OSError):
            write_decision_audit_atomic(case_dir, audit2, allow_replace_uncommitted=True)
        assert path1.read_bytes() == original_bytes
        post_inventory = set(p.name for p in audit_dir.iterdir())
        assert post_inventory == pre_inventory
        return

    if failure_injection == "replace_failure":
        def fail_replace(src, dst):
            raise OSError("simulated atomic replace crash")

        monkeypatch.setattr(os, "replace", fail_replace)
        with pytest.raises(OSError):
            write_decision_audit_atomic(case_dir, audit2, allow_replace_uncommitted=True)
        assert path1.read_bytes() == original_bytes
        post_inventory = set(p.name for p in audit_dir.iterdir())
        assert post_inventory == pre_inventory
        return

    if should_succeed:
        path2 = write_decision_audit_atomic(case_dir, audit2, allow_replace_uncommitted=allow_replace)
        assert path2 == path1
        loaded = load_decision_audit(
            path2,
            expected_benchmark=audit2["benchmark"],
            expected_case_id=audit2["case_id"],
            expected_interaction_id=audit2["interaction_id"],
            expected_note_prefix=audit2["note_prefix"],
        )
        assert loaded["metrics"]["mapping"]["canonical_root_rewrites"] == 99
    else:
        with pytest.raises(_err_type()):
            write_decision_audit_atomic(case_dir, audit2, allow_replace_uncommitted=allow_replace)
        assert path1.read_bytes() == original_bytes
        if path_other is not None and conflicting_canonical_bytes is not None:
            assert path_other.read_bytes() == conflicting_canonical_bytes


def test_phase6_atomic_write_mkstemp_close_failure_cleanup(tmp_path: Path, monkeypatch):
    """Implementation-level test: verify that if os.close fails immediately after mkstemp,

    the temporary file is safely cleaned up and no orphan temp files remain in .ingestion_audit.
    """
    case_dir = tmp_path / "case_01"
    audit = _make_valid_audit_dict(case_id="case_01", interaction_id="turn_001")

    real_close = os.close
    close_called = False

    def failing_close(fd):
        nonlocal close_called
        close_called = True
        real_close(fd)
        raise OSError("simulated close failure after mkstemp")

    monkeypatch.setattr(os, "close", failing_close)

    with pytest.raises(OSError, match="simulated close failure"):
        write_decision_audit_atomic(case_dir, audit)

    assert close_called
    audit_dir = case_dir / ".ingestion_audit"
    if audit_dir.exists():
        temp_files = list(audit_dir.glob(".tmp_audit_*"))
        assert len(temp_files) == 0, f"Found leaked temp files: {temp_files}"


def test_model_partitioned_group_multi_decision_audit_regression(tmp_path: Path):
    """Phase 6 defect regression discovered by Phase 8:

    A single model-resolved similarity group (resolution_groups=1) can produce
    multiple partition decisions sharing the same group_key with disjoint candidate
    partitions and complete candidate coverage.
    """
    case_dir = tmp_path / "case_01"
    group_key = "8f8c0b6f9c5d36b2e6a779f46c05e11d25b8a5c1044751b2c501f11788f22f94"
    decisions = [
        _make_valid_compact_decision(
            group_key=group_key,
            candidate_ids=["u1"],
            proposed_tags=["activity/pottery_relaxing"],
            existing_alternatives=["activity/pottery_relaxing"],
            model_checked=True,
            outcome="reuse_existing",
            final_tag="activity/pottery_relaxing",
            reason="candidate describes pottery relaxing",
        ),
        _make_valid_compact_decision(
            group_key=group_key,
            candidate_ids=["u2"],
            proposed_tags=["activity/pottery_creative_relaxation"],
            existing_alternatives=["activity/pottery_relaxing"],
            model_checked=True,
            outcome="retain_proposed",
            final_tag="activity/pottery_creative_relaxation",
            reason="candidate describes creative relaxation",
        ),
    ]

    metrics = {
        "mapping": {
            "proposed": 2,
            "retained": 2,
            "discarded": 0,
            "expected_candidates": 2,
            "lost_candidates": 0,
            "lost_candidate_ids": [],
            "canonical_root_rewrites": 0,
        },
        "pruning": {
            "proposed": 2,
            "retained": 2,
            "discarded": 0,
            "proposed_tags": 2,
            "resolution_groups": 1,
            "deterministic_groups": 0,
            "model_resolved_groups": 1,
            "final_tags": 2,
            "merged": 0,
            "reused_existing": 1,
            "created_new": 1,
            "resolution_decisions": decisions,
        },
    }

    # 1. Build decision audit
    audit = build_decision_audit(
        benchmark="locomo",
        case_id="case_01",
        interaction_id="turn_001",
        note_prefix="2026-07-21-001-",
        memory_worthy=True,
        stage_status={
            "user_concepts": "LIVE",
            "assistant_concepts": "skip",
            "mapping": "LIVE",
            "pruning": "LIVE",
        },
        metrics=metrics,
    )

    assert len(audit["metrics"]["pruning"]["resolution_decisions"]) == 2
    assert audit["metrics"]["pruning"]["resolution_groups"] == 1

    # 2. Write atomically and load
    audit_path = write_decision_audit_atomic(case_dir, audit)
    loaded = load_decision_audit(
        audit_path,
        expected_benchmark="locomo",
        expected_case_id="case_01",
        expected_interaction_id="turn_001",
        expected_note_prefix="2026-07-21-001-",
    )

    assert len(loaded["metrics"]["pruning"]["resolution_decisions"]) == 2
    assert loaded["metrics"]["pruning"]["resolution_groups"] == 1
    assert loaded["metrics"]["pruning"]["resolution_decisions"][0]["final_tag"] == "activity/pottery_relaxing"
    assert loaded["metrics"]["pruning"]["resolution_decisions"][1]["final_tag"] == "activity/pottery_creative_relaxation"


def test_distinct_decision_group_keys_mismatch_resolution_groups_raises():
    """Negative counterpart: two distinct decision group_key values with resolution_groups=1

    must raise DecisionAuditError naming the group-count mismatch.
    """
    key1 = "8f8c0b6f9c5d36b2e6a779f46c05e11d25b8a5c1044751b2c501f11788f22f94"
    key2 = "9f8c0b6f9c5d36b2e6a779f46c05e11d25b8a5c1044751b2c501f11788f22f95"
    decisions = [
        _make_valid_compact_decision(
            group_key=key1,
            candidate_ids=["u1"],
            proposed_tags=["activity/pottery_relaxing"],
            outcome="reuse_existing",
            final_tag="activity/pottery_relaxing",
        ),
        _make_valid_compact_decision(
            group_key=key2,
            candidate_ids=["u2"],
            proposed_tags=["activity/pottery_creative_relaxation"],
            outcome="retain_proposed",
            final_tag="activity/pottery_creative_relaxation",
        ),
    ]

    metrics = {
        "mapping": {
            "proposed": 2,
            "retained": 2,
            "discarded": 0,
            "expected_candidates": 2,
            "lost_candidates": 0,
            "lost_candidate_ids": [],
            "canonical_root_rewrites": 0,
        },
        "pruning": {
            "proposed": 2,
            "retained": 2,
            "discarded": 0,
            "proposed_tags": 2,
            "resolution_groups": 1,
            "deterministic_groups": 0,
            "model_resolved_groups": 1,
            "final_tags": 2,
            "merged": 0,
            "reused_existing": 1,
            "created_new": 1,
            "resolution_decisions": decisions,
        },
    }

    with pytest.raises(_err_type(), match=r"(?i)resolution_groups|group_key|group"):
        build_decision_audit(
            benchmark="locomo",
            case_id="case_01",
            interaction_id="turn_001",
            note_prefix="2026-07-21-001-",
            memory_worthy=True,
            stage_status={
                "user_concepts": "LIVE",
                "assistant_concepts": "skip",
                "mapping": "LIVE",
                "pruning": "LIVE",
            },
            metrics=metrics,
        )


def test_retry_resume_repairs_only_a_verified_note_prefix_mismatch(tmp_path: Path):
    assert repair_note_prefix_mismatches_for_resume is not None
    case_dir = tmp_path / "case-1"
    case_dir.mkdir()
    expected_prefix = "2026-07-21-001-"
    interaction_id = "turn-1"
    (case_dir / f"{expected_prefix}memory.md").write_text(
        "memory", encoding="utf-8"
    )
    audit = _make_valid_audit_dict(
        case_id="case-1",
        interaction_id=interaction_id,
        note_prefix="2026-07-21-999-",
    )
    write_decision_audit_atomic(case_dir, audit)
    case = SimpleNamespace(
        source="locomo",
        case_id="case-1",
        artifact_name="case-1",
        turns=(SimpleNamespace(
            turn_id=interaction_id,
            occurred_on=date(2026, 7, 21),
            ordinal=1,
        ),),
    )

    assert repair_note_prefix_mismatches_for_resume((case,), tmp_path) == 1
    loaded = load_decision_audit(
        decision_audit_path(case_dir, interaction_id),
        expected_benchmark="locomo",
        expected_case_id="case-1",
        expected_interaction_id=interaction_id,
        expected_note_prefix=expected_prefix,
    )

    assert loaded["note_prefix"] == expected_prefix


def test_retry_resume_quarantines_entire_case_when_one_note_lacks_audit(
    tmp_path: Path,
):
    assert quarantine_inconsistent_cases_for_resume is not None
    case_dir = tmp_path / "case-1"
    case_dir.mkdir()
    orphan_prefix = "2026-07-21-001-"
    verified_prefix = "2026-07-21-002-"
    orphan_note = case_dir / f"{orphan_prefix}orphan.md"
    verified_note = case_dir / f"{verified_prefix}verified.md"
    orphan_note.write_text("orphan", encoding="utf-8")
    verified_note.write_text("verified", encoding="utf-8")
    (case_dir / "ontology.md").write_text("ontology", encoding="utf-8")
    cache_marker = case_dir / ".cache" / "prompt.json"
    cache_marker.parent.mkdir()
    cache_marker.write_text("cached", encoding="utf-8")
    write_decision_audit_atomic(
        case_dir,
        _make_valid_audit_dict(
            case_id="case-1",
            interaction_id="turn-2",
            note_prefix=verified_prefix,
        ),
    )
    case = SimpleNamespace(
        source="locomo",
        case_id="case-1",
        artifact_name="case-1",
        turns=(
            SimpleNamespace(
                turn_id="turn-1",
                occurred_on=date(2026, 7, 21),
                ordinal=1,
            ),
            SimpleNamespace(
                turn_id="turn-2",
                occurred_on=date(2026, 7, 21),
                ordinal=2,
            ),
        ),
    )

    quarantined = quarantine_inconsistent_cases_for_resume((case,), tmp_path)

    assert len(quarantined) == 1
    assert quarantined[0]["case_id"] == "case-1"
    assert not case_dir.exists()
    destination = Path(str(quarantined[0]["destination"]))
    assert (destination / orphan_note.name).read_text(encoding="utf-8") == "orphan"
    assert (destination / verified_note.name).read_text(encoding="utf-8") == "verified"
    assert (destination / "ontology.md").read_text(encoding="utf-8") == "ontology"
    assert (destination / ".cache" / "prompt.json").read_text(
        encoding="utf-8"
    ) == "cached"
    assert (destination / ".ingestion_audit").is_dir()
    assert (destination / "full_case_reset.json").is_file()
    assert quarantine_inconsistent_cases_for_resume((case,), tmp_path) == ()


def test_retry_resume_quarantines_later_notes_after_an_earlier_gap(
    tmp_path: Path,
):
    assert quarantine_inconsistent_cases_for_resume is not None
    case_dir = tmp_path / "case-gap"
    case_dir.mkdir()
    first_prefix = "2026-07-21-001-"
    third_prefix = "2026-07-21-003-"
    first_note = case_dir / f"{first_prefix}first.md"
    third_note = case_dir / f"{third_prefix}third.md"
    first_note.write_text("first", encoding="utf-8")
    third_note.write_text("third", encoding="utf-8")
    for turn_id, prefix in (("turn-1", first_prefix), ("turn-3", third_prefix)):
        write_decision_audit_atomic(
            case_dir,
            _make_valid_audit_dict(
                case_id="case-gap",
                interaction_id=turn_id,
                note_prefix=prefix,
            ),
        )
    case = SimpleNamespace(
        source="locomo",
        case_id="case-gap",
        artifact_name="case-gap",
        turns=tuple(
            SimpleNamespace(
                turn_id=f"turn-{ordinal}",
                occurred_on=date(2026, 7, 21),
                ordinal=ordinal,
            )
            for ordinal in (1, 2, 3)
        ),
    )

    quarantined = quarantine_inconsistent_cases_for_resume((case,), tmp_path)

    assert len(quarantined) == 1
    assert not case_dir.exists()
    assert any(
        "non_contiguous_note:interaction=3:first_gap=2" in issue
        for issue in quarantined[0]["issues"]
    )
    destination = Path(str(quarantined[0]["destination"]))
    assert (destination / first_note.name).read_text(encoding="utf-8") == "first"
    assert (destination / third_note.name).read_text(encoding="utf-8") == "third"


def test_retry_resume_refuses_to_repoint_a_shared_duplicate_interaction_audit(
    tmp_path: Path,
):
    assert repair_note_prefix_mismatches_for_resume is not None
    case_dir = tmp_path / "case-duplicate"
    case_dir.mkdir()
    duplicate_turns = (
        SimpleNamespace(
            turn_id="same-session:turn-001",
            occurred_on=date(2026, 7, 21),
            ordinal=1,
        ),
        SimpleNamespace(
            turn_id="same-session:turn-001",
            occurred_on=date(2026, 7, 22),
            ordinal=1,
        ),
    )
    case = SimpleNamespace(
        source="longmemeval",
        case_id="case-duplicate",
        artifact_name="case-duplicate",
        turns=duplicate_turns,
    )

    with pytest.raises(_err_type(), match="duplicate interaction identities"):
        repair_note_prefix_mismatches_for_resume((case,), tmp_path)
