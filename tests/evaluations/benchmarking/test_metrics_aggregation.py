import unittest
import pytest
from pathlib import Path
from typing import Any
import json
import copy

from src.ingestion.contracts import (
    IngestionCaseResult,
    InteractionIngestionResult,
)
import src.methods.tag_graph.ingestion.metrics as metrics_mod
from src.methods.tag_graph.ingestion.metrics import (
    empty_ingestion_metrics,
    add_ingestion_metrics,
    aggregate_case_metrics,
    extract_ingestion_metric_details,
    summarize_case_results,
    INGESTION_METRIC_KEYS,
)

TURN_TO_CASE_METRIC_KEYS = getattr(metrics_mod, "TURN_TO_CASE_METRIC_KEYS", None)
extract_turn_ingestion_metrics = getattr(metrics_mod, "extract_turn_ingestion_metrics", None)
derive_ingestion_rates = getattr(metrics_mod, "derive_ingestion_rates", None)
format_ingestion_rate = getattr(metrics_mod, "format_ingestion_rate", None)


class TestMetricsAggregation(unittest.TestCase):
    def test_empty_metrics(self):
        metrics = empty_ingestion_metrics()
        self.assertEqual(len(metrics), len(INGESTION_METRIC_KEYS))
        for k in INGESTION_METRIC_KEYS:
            self.assertEqual(metrics[k], 0)

    def test_add_ingestion_metrics(self):
        dest = empty_ingestion_metrics()
        
        # Test numeric strings, normal integers, and missing keys
        source = {
            "pass3_proposed": 5,
            "pass3_retained": "3",  # numeric string
            "pass3_discarded": 2,
            "pass3_expected": None,  # None value
            # pass3_lost is missing
            "pass4_proposed": "invalid",  # malformed value
            "unknown_key": 999  # unknown key
        }
        
        add_ingestion_metrics(dest, source)
        
        self.assertEqual(dest["pass3_proposed"], 5)
        self.assertEqual(dest["pass3_retained"], 3)
        self.assertEqual(dest["pass3_discarded"], 2)
        self.assertEqual(dest["pass3_expected"], 0)
        self.assertEqual(dest["pass3_lost"], 0)
        self.assertEqual(dest["pass4_proposed"], 0)
        self.assertNotIn("unknown_key", dest)

    def test_add_ingestion_metrics_legacy_coercion_including_boolean(self):
        dest = empty_ingestion_metrics()
        source = {
            "pass3_proposed": True,   # int(True) == 1
            "pass3_retained": False,  # int(False) == 0
            "pass3_discarded": "4",   # int("4") == 4
            "pass4_retained": 3,
        }
        add_ingestion_metrics(dest, source)
        self.assertEqual(dest["pass3_proposed"], 1)
        self.assertEqual(dest["pass3_retained"], 0)
        self.assertEqual(dest["pass3_discarded"], 4)
        self.assertEqual(dest["pass4_retained"], 3)

    def test_aggregate_case_metrics_and_mutation(self):
        # Two case results
        res1 = IngestionCaseResult(
            source="b1", case_id="c1", output_dir=Path("."),
            interactions=(), processed_count=0, skipped_count=0, failed_count=0,
            metrics={"pass3_proposed": 2, "pass4_retained": 1}
        )
        res2 = IngestionCaseResult(
            source="b1", case_id="c2", output_dir=Path("."),
            interactions=(), processed_count=0, skipped_count=0, failed_count=0,
            metrics={"pass3_proposed": 3, "pass4_retained": 4}
        )
        
        agg = aggregate_case_metrics([res1, res2])
        self.assertEqual(agg["pass3_proposed"], 5)
        self.assertEqual(agg["pass4_retained"], 5)
        
        # Verify no mutation of source mappings
        self.assertEqual(res1.metrics["pass3_proposed"], 2)
        self.assertEqual(res2.metrics["pass4_retained"], 4)

    def test_extract_ingestion_metric_details(self):
        metrics = {
            "mapping": {
                "proposed": 1,
                "lost_candidate_ids": ["c1", "c2"]
            },
            "warnings": ["something went wrong"]
        }
        details = extract_ingestion_metric_details(metrics)
        self.assertEqual(details["lost_candidate_ids"], ["c1", "c2"])
        self.assertEqual(details["warnings"], ["something went wrong"])

    def test_summarize_case_results(self):
        inter1 = InteractionIngestionResult(
            interaction_id="t1", note_path=Path("."), skipped_existing=True,
            memory_worthy=True, stage_status={}, metrics={}
        )
        inter2 = InteractionIngestionResult(
            interaction_id="t2", note_path=Path("."), skipped_existing=False,
            memory_worthy=True, stage_status={}, metrics={}
        )
        
        res1 = IngestionCaseResult(
            source="b1", case_id="c1", output_dir=Path("."),
            interactions=(inter1, inter2), processed_count=2, skipped_count=1, failed_count=0,
            metrics={"pass3_proposed": 2}
        )
        
        summary = summarize_case_results([res1])
        self.assertEqual(summary.total_cases, 1)
        self.assertEqual(summary.succeeded_cases, 1)
        self.assertEqual(summary.failed_cases, 0)
        self.assertEqual(summary.skipped_interactions, 1)
        self.assertEqual(summary.processed_interactions, 2)
        self.assertEqual(summary.metrics["pass3_proposed"], 2)



# ============================================================================
# Phase 6 Behavior Tests
# ============================================================================

EXPECTED_ALL_INGESTION_METRIC_KEYS = (
    "pass3_proposed",
    "pass3_retained",
    "pass3_discarded",
    "pass3_expected",
    "pass3_lost",
    "pass4_proposed",
    "pass4_retained",
    "pass4_discarded",
    "turns_zero_surviving_tags",
    "pass3_canonical_root_rewrites",
    "pass4_proposed_tags",
    "pass4_resolution_groups",
    "pass4_deterministic_groups",
    "pass4_model_resolved_groups",
    "pass4_final_tags",
    "pass4_merged",
    "pass4_reused_existing",
    "pass4_created_new",
)

EXPECTED_NEW_KEYS = (
    "pass3_canonical_root_rewrites",
    "pass4_proposed_tags",
    "pass4_resolution_groups",
    "pass4_deterministic_groups",
    "pass4_model_resolved_groups",
    "pass4_final_tags",
    "pass4_merged",
    "pass4_reused_existing",
    "pass4_created_new",
)

EXPECTED_TURN_TO_CASE_TUPLES = (
    ("mapping", "canonical_root_rewrites", "pass3_canonical_root_rewrites"),
    ("pruning", "proposed_tags", "pass4_proposed_tags"),
    ("pruning", "resolution_groups", "pass4_resolution_groups"),
    ("pruning", "deterministic_groups", "pass4_deterministic_groups"),
    ("pruning", "model_resolved_groups", "pass4_model_resolved_groups"),
    ("pruning", "final_tags", "pass4_final_tags"),
    ("pruning", "merged", "pass4_merged"),
    ("pruning", "reused_existing", "pass4_reused_existing"),
    ("pruning", "created_new", "pass4_created_new"),
)


def _make_valid_turn_metrics():
    return {
        "mapping": {
            "proposed": 3,
            "retained": 3,
            "discarded": 0,
            "expected_candidates": 3,
            "lost_candidates": 0,
            "lost_candidate_ids": [],
            "canonical_root_rewrites": 1,
            "recovered_reserved_preference_prefixes": 0,
            "clock_separator_normalizations": 2,
        },
        "pruning": {
            "proposed": 3,
            "retained": 3,
            "discarded": 0,
            "proposed_tags": 3,
            "resolution_groups": 2,
            "deterministic_groups": 1,
            "model_resolved_groups": 1,
            "final_tags": 2,
            "merged": 1,
            "reused_existing": 1,
            "created_new": 1,
            "resolution_decisions": [
                {
                    "group_key": "8f8c0b6f9c5d36b2e6a779f46c05e11d25b8a5c1044751b2c501f11788f22f94",
                    "candidate_ids": ["u1", "u2"],
                    "proposed_tags": ["activity/pottery_calming"],
                    "existing_alternatives": ["activity/pottery_relaxing"],
                    "model_checked": True,
                    "outcome": "reuse_existing",
                    "final_tag": "activity/pottery_relaxing",
                    "reason": "Both describe pottery as calming or relaxing.",
                },
                {
                    "group_key": "a1b2c3d4e5f60718293a4b5c6d7e8f90123456789abcdef0123456789abcdef0",
                    "candidate_ids": ["u3"],
                    "proposed_tags": ["activity/origami"],
                    "existing_alternatives": [],
                    "model_checked": False,
                    "outcome": "isolated_new",
                    "final_tag": "activity/origami",
                    "reason": "Deterministic single candidate.",
                },
            ],
        },
    }


def test_phase6_metric_key_order_and_turn_mapping():
    assert TURN_TO_CASE_METRIC_KEYS is not None, "TURN_TO_CASE_METRIC_KEYS is absent"
    assert extract_turn_ingestion_metrics is not None, "extract_turn_ingestion_metrics is absent"

    # Exact tuple equality for TURN_TO_CASE_METRIC_KEYS
    assert TURN_TO_CASE_METRIC_KEYS == EXPECTED_TURN_TO_CASE_TUPLES

    # Entire ordered registry
    assert INGESTION_METRIC_KEYS == EXPECTED_ALL_INGESTION_METRIC_KEYS

    turn_metrics = _make_valid_turn_metrics()
    extracted = extract_turn_ingestion_metrics(turn_metrics)
    assert extracted == {
        "pass3_canonical_root_rewrites": 1,
        "pass4_proposed_tags": 3,
        "pass4_resolution_groups": 2,
        "pass4_deterministic_groups": 1,
        "pass4_model_resolved_groups": 1,
        "pass4_final_tags": 2,
        "pass4_merged": 1,
        "pass4_reused_existing": 1,
        "pass4_created_new": 1,
    }


@pytest.mark.parametrize(
    "case_id, mutation_fn, should_pass, fail_match",
    [
        ("valid_complete", lambda m: None, True, None),
        ("valid_absent_canonical_root_rewrites", lambda m: m["mapping"].pop("canonical_root_rewrites"), True, None),
        ("valid_absent_recovered_prefixes", lambda m: m["mapping"].pop("recovered_reserved_preference_prefixes"), True, None),
        ("missing_outer_mapping", lambda m: m.pop("mapping"), False, "mapping"),
        ("missing_outer_pruning", lambda m: m.pop("pruning"), False, "pruning"),
        ("non_dict_outer_mapping", lambda m: m.update({"mapping": "bad"}), False, "mapping"),
        ("non_dict_outer_pruning", lambda m: m.update({"pruning": 123}), False, "pruning"),
        ("extra_outer_key", lambda m: m.update({"unexpected": {}}), False, "unexpected"),
        ("missing_mapping_proposed", lambda m: m["mapping"].pop("proposed"), False, "proposed"),
        ("missing_mapping_retained", lambda m: m["mapping"].pop("retained"), False, "retained"),
        ("missing_mapping_discarded", lambda m: m["mapping"].pop("discarded"), False, "discarded"),
        ("missing_mapping_expected", lambda m: m["mapping"].pop("expected_candidates"), False, "expected_candidates"),
        ("missing_mapping_lost", lambda m: m["mapping"].pop("lost_candidates"), False, "lost_candidates"),
        ("missing_mapping_lost_ids", lambda m: m["mapping"].pop("lost_candidate_ids"), False, "lost_candidate_ids"),
        ("extra_mapping_key", lambda m: m["mapping"].update({"unexpected": 1}), False, "unexpected"),
        ("mapping_invariant_proposed_sum", lambda m: m["mapping"].update({"proposed": 5, "expected_candidates": 5}), False, "proposed"),
        ("mapping_invariant_expected_sum", lambda m: m["mapping"].update({"expected_candidates": 5}), False, "expected_candidates"),
        ("mapping_invariant_lost_ids_len", lambda m: m["mapping"].update({"lost_candidate_ids": ["u1"]}), False, "lost_candidates"),
        ("mapping_invariant_lost_ids_unique", lambda m: m["mapping"].update({"expected_candidates": 5, "lost_candidates": 2, "lost_candidate_ids": ["u1", "u1"]}), False, "unique"),
        # Mapping numeric boolean rejection across all 7 numeric mapping fields
        ("mapping_bool_proposed", lambda m: m["mapping"].update({"proposed": True}), False, "integer"),
        ("mapping_bool_retained", lambda m: m["mapping"].update({"retained": True}), False, "integer"),
        ("mapping_bool_discarded", lambda m: m["mapping"].update({"discarded": True}), False, "integer"),
        ("mapping_bool_expected_candidates", lambda m: m["mapping"].update({"expected_candidates": True}), False, "integer"),
        ("mapping_bool_lost_candidates", lambda m: m["mapping"].update({"lost_candidates": True}), False, "integer"),
        ("mapping_bool_canonical_root_rewrites", lambda m: m["mapping"].update({"canonical_root_rewrites": True}), False, "integer"),
        ("mapping_bool_recovered_prefixes", lambda m: m["mapping"].update({"recovered_reserved_preference_prefixes": True}), False, "integer"),
        ("mapping_bool_clock_separator_normalizations", lambda m: m["mapping"].update({"clock_separator_normalizations": True}), False, "integer"),
        # Mapping numeric negative rejection across all 7 numeric mapping fields
        ("mapping_negative_proposed", lambda m: m["mapping"].update({"proposed": -1}), False, "non-negative"),
        ("mapping_negative_retained", lambda m: m["mapping"].update({"retained": -1}), False, "non-negative"),
        ("mapping_negative_discarded", lambda m: m["mapping"].update({"discarded": -1}), False, "non-negative"),
        ("mapping_negative_expected_candidates", lambda m: m["mapping"].update({"expected_candidates": -1}), False, "non-negative"),
        ("mapping_negative_lost_candidates", lambda m: m["mapping"].update({"lost_candidates": -1}), False, "non-negative"),
        ("mapping_negative_canonical_root_rewrites", lambda m: m["mapping"].update({"canonical_root_rewrites": -1}), False, "non-negative"),
        ("mapping_negative_recovered_prefixes", lambda m: m["mapping"].update({"recovered_reserved_preference_prefixes": -1}), False, "non-negative"),
        ("mapping_negative_clock_separator_normalizations", lambda m: m["mapping"].update({"clock_separator_normalizations": -1}), False, "non-negative"),
        ("missing_pruning_proposed", lambda m: m["pruning"].pop("proposed"), False, "proposed"),
        ("missing_pruning_retained", lambda m: m["pruning"].pop("retained"), False, "retained"),
        ("missing_pruning_discarded", lambda m: m["pruning"].pop("discarded"), False, "discarded"),
        ("missing_pruning_proposed_tags", lambda m: m["pruning"].pop("proposed_tags"), False, "proposed_tags"),
        ("missing_pruning_resolution_groups", lambda m: m["pruning"].pop("resolution_groups"), False, "resolution_groups"),
        ("missing_pruning_deterministic_groups", lambda m: m["pruning"].pop("deterministic_groups"), False, "deterministic_groups"),
        ("missing_pruning_model_resolved_groups", lambda m: m["pruning"].pop("model_resolved_groups"), False, "model_resolved_groups"),
        ("missing_pruning_final_tags", lambda m: m["pruning"].pop("final_tags"), False, "final_tags"),
        ("missing_pruning_merged", lambda m: m["pruning"].pop("merged"), False, "merged"),
        ("missing_pruning_reused_existing", lambda m: m["pruning"].pop("reused_existing"), False, "reused_existing"),
        ("missing_pruning_created_new", lambda m: m["pruning"].pop("created_new"), False, "created_new"),
        ("missing_pruning_resolution_decisions", lambda m: m["pruning"].pop("resolution_decisions"), False, "resolution_decisions"),
        ("extra_pruning_key", lambda m: m["pruning"].update({"unexpected": 123}), False, "unexpected"),
        # Pruning numeric boolean rejection across all 11 numeric pruning fields
        ("pruning_bool_proposed", lambda m: m["pruning"].update({"proposed": True}), False, "integer"),
        ("pruning_bool_retained", lambda m: m["pruning"].update({"retained": True}), False, "integer"),
        ("pruning_bool_discarded", lambda m: m["pruning"].update({"discarded": True}), False, "integer"),
        ("pruning_bool_proposed_tags", lambda m: m["pruning"].update({"proposed_tags": True}), False, "integer"),
        ("pruning_bool_resolution_groups", lambda m: m["pruning"].update({"resolution_groups": True}), False, "integer"),
        ("pruning_bool_deterministic_groups", lambda m: m["pruning"].update({"deterministic_groups": True}), False, "integer"),
        ("pruning_bool_model_resolved_groups", lambda m: m["pruning"].update({"model_resolved_groups": True}), False, "integer"),
        ("pruning_bool_final_tags", lambda m: m["pruning"].update({"final_tags": True}), False, "integer"),
        ("pruning_bool_merged", lambda m: m["pruning"].update({"merged": True}), False, "integer"),
        ("pruning_bool_reused_existing", lambda m: m["pruning"].update({"reused_existing": True}), False, "integer"),
        ("pruning_bool_created_new", lambda m: m["pruning"].update({"created_new": True}), False, "integer"),
        # Pruning numeric negative rejection across all 11 numeric pruning fields
        ("pruning_negative_proposed", lambda m: m["pruning"].update({"proposed": -1}), False, "non-negative"),
        ("pruning_negative_retained", lambda m: m["pruning"].update({"retained": -1}), False, "non-negative"),
        ("pruning_negative_discarded", lambda m: m["pruning"].update({"discarded": -1}), False, "non-negative"),
        ("pruning_negative_proposed_tags", lambda m: m["pruning"].update({"proposed_tags": -1}), False, "non-negative"),
        ("pruning_negative_resolution_groups", lambda m: m["pruning"].update({"resolution_groups": -1}), False, "non-negative"),
        ("pruning_negative_deterministic_groups", lambda m: m["pruning"].update({"deterministic_groups": -1}), False, "non-negative"),
        ("pruning_negative_model_resolved_groups", lambda m: m["pruning"].update({"model_resolved_groups": -1}), False, "non-negative"),
        ("pruning_negative_final_tags", lambda m: m["pruning"].update({"final_tags": -1}), False, "non-negative"),
        ("pruning_negative_merged", lambda m: m["pruning"].update({"merged": -1}), False, "non-negative"),
        ("pruning_negative_reused_existing", lambda m: m["pruning"].update({"reused_existing": -1}), False, "non-negative"),
        ("pruning_negative_created_new", lambda m: m["pruning"].update({"created_new": -1}), False, "non-negative"),
        ("pruning_discarded_nonzero", lambda m: m["pruning"].update({"discarded": 1}), False, "discarded"),
        ("pruning_retained_mismatch", lambda m: m["pruning"].update({"proposed": 4, "retained": 3}), False, "retained"),
        ("pruning_resolution_groups_mismatch", lambda m: m["pruning"].update({"resolution_groups": 3}), False, "resolution_groups"),
        ("pruning_final_tags_sum_mismatch", lambda m: m["pruning"].update({"reused_existing": 1, "created_new": 0}), False, "final_tags"),
        ("pruning_merged_invariant_mismatch", lambda m: m["pruning"].update({"merged": 0}), False, "merged"),
        ("pruning_final_tags_exceeds_retained", lambda m: m["pruning"].update({"proposed": 2, "retained": 2, "proposed_tags": 2, "resolution_groups": 2, "deterministic_groups": 0, "model_resolved_groups": 2, "final_tags": 3, "merged": 0, "reused_existing": 2, "created_new": 1}), False, "final_tags"),
    ],
    ids=[
        "valid_complete",
        "valid_absent_canonical_root_rewrites",
        "valid_absent_recovered_prefixes",
        "missing_outer_mapping",
        "missing_outer_pruning",
        "non_dict_outer_mapping",
        "non_dict_outer_pruning",
        "extra_outer_key",
        "missing_mapping_proposed",
        "missing_mapping_retained",
        "missing_mapping_discarded",
        "missing_mapping_expected",
        "missing_mapping_lost",
        "missing_mapping_lost_ids",
        "extra_mapping_key",
        "mapping_invariant_proposed_sum",
        "mapping_invariant_expected_sum",
        "mapping_invariant_lost_ids_len",
        "mapping_invariant_lost_ids_unique",
        "mapping_bool_proposed",
        "mapping_bool_retained",
        "mapping_bool_discarded",
        "mapping_bool_expected_candidates",
        "mapping_bool_lost_candidates",
        "mapping_bool_canonical_root_rewrites",
        "mapping_bool_recovered_prefixes",
        "mapping_bool_clock_separator_normalizations",
        "mapping_negative_proposed",
        "mapping_negative_retained",
        "mapping_negative_discarded",
        "mapping_negative_expected_candidates",
        "mapping_negative_lost_candidates",
        "mapping_negative_canonical_root_rewrites",
        "mapping_negative_recovered_prefixes",
        "mapping_negative_clock_separator_normalizations",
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
def test_phase6_nonempty_turn_metrics_validation_matrix(case_id: str, mutation_fn: Any, should_pass: bool, fail_match: str):
    assert extract_turn_ingestion_metrics is not None, "extract_turn_ingestion_metrics is absent"

    metrics = _make_valid_turn_metrics()
    mutation_fn(metrics)

    metrics_copy = copy.deepcopy(metrics)

    if should_pass:
        res = extract_turn_ingestion_metrics(metrics)
        assert isinstance(res, dict)
        assert tuple(res.keys()) == EXPECTED_NEW_KEYS
        if case_id == "valid_complete":
            assert res == {
                "pass3_canonical_root_rewrites": 1,
                "pass4_proposed_tags": 3,
                "pass4_resolution_groups": 2,
                "pass4_deterministic_groups": 1,
                "pass4_model_resolved_groups": 1,
                "pass4_final_tags": 2,
                "pass4_merged": 1,
                "pass4_reused_existing": 1,
                "pass4_created_new": 1,
            }
        elif case_id == "valid_absent_canonical_root_rewrites":
            assert res == {
                "pass3_canonical_root_rewrites": 0,
                "pass4_proposed_tags": 3,
                "pass4_resolution_groups": 2,
                "pass4_deterministic_groups": 1,
                "pass4_model_resolved_groups": 1,
                "pass4_final_tags": 2,
                "pass4_merged": 1,
                "pass4_reused_existing": 1,
                "pass4_created_new": 1,
            }
        elif case_id == "valid_absent_recovered_prefixes":
            assert res == {
                "pass3_canonical_root_rewrites": 1,
                "pass4_proposed_tags": 3,
                "pass4_resolution_groups": 2,
                "pass4_deterministic_groups": 1,
                "pass4_model_resolved_groups": 1,
                "pass4_final_tags": 2,
                "pass4_merged": 1,
                "pass4_reused_existing": 1,
                "pass4_created_new": 1,
            }
        assert metrics == metrics_copy, "extract_turn_ingestion_metrics mutated caller's input"
    else:
        with pytest.raises(ValueError, match=fail_match):
            extract_turn_ingestion_metrics(metrics)
        assert metrics == metrics_copy, "extract_turn_ingestion_metrics mutated caller's input on failure"


def test_phase6_empty_pruning_is_zero_without_decision():
    assert extract_turn_ingestion_metrics is not None, "extract_turn_ingestion_metrics is absent"

    # Genuine empty pruning skip with valid mapping
    metrics = {
        "mapping": {
            "proposed": 1,
            "retained": 1,
            "discarded": 0,
            "expected_candidates": 1,
            "lost_candidates": 0,
            "lost_candidate_ids": [],
        },
        "pruning": {},
    }
    extracted = extract_turn_ingestion_metrics(metrics)
    assert extracted == {
        "pass3_canonical_root_rewrites": 0,
        "pass4_proposed_tags": 0,
        "pass4_resolution_groups": 0,
        "pass4_deterministic_groups": 0,
        "pass4_model_resolved_groups": 0,
        "pass4_final_tags": 0,
        "pass4_merged": 0,
        "pass4_reused_existing": 0,
        "pass4_created_new": 0,
    }
    assert "resolution_decisions" not in extracted

    # Partially populated pruning object with otherwise 100% valid mapping is invalid, not empty
    invalid_partial = {
        "mapping": {
            "proposed": 1,
            "retained": 1,
            "discarded": 0,
            "expected_candidates": 1,
            "lost_candidates": 0,
            "lost_candidate_ids": [],
        },
        "pruning": {"proposed": 0},
    }
    with pytest.raises(ValueError):
        extract_turn_ingestion_metrics(invalid_partial)


@pytest.mark.parametrize(
    "case_id, metrics_input, expected_rates, expected_formatted",
    [
        (
            "normal_rates",
            {
                "pass4_reused_existing": 2,
                "pass4_created_new": 1,
                "pass4_final_tags": 3,
                "pass4_retained": 5,
                "pass4_model_resolved_groups": 1,
                "pass4_resolution_groups": 2,
            },
            {
                "existing_reuse_rate": 2 / 3,
                "new_paths_per_100_candidates": 20.0,
                "model_resolution_rate": 0.5,
            },
            {
                "existing_reuse_rate": "0.6667",
                "new_paths_per_100_candidates": "20.0000",
                "model_resolution_rate": "0.5000",
            },
        ),
        (
            "zero_denominators",
            {
                "pass4_reused_existing": 0,
                "pass4_created_new": 0,
                "pass4_final_tags": 0,
                "pass4_retained": 0,
                "pass4_model_resolved_groups": 0,
                "pass4_resolution_groups": 0,
            },
            {
                "existing_reuse_rate": None,
                "new_paths_per_100_candidates": None,
                "model_resolution_rate": None,
            },
            {
                "existing_reuse_rate": "n/a",
                "new_paths_per_100_candidates": "n/a",
                "model_resolution_rate": "n/a",
            },
        ),
    ],
    ids=[
        "normal_rates",
        "zero_denominators",
    ],
)
def test_phase6_derived_rates_parameterized(case_id, metrics_input, expected_rates, expected_formatted):
    assert derive_ingestion_rates is not None, "derive_ingestion_rates is absent"
    assert format_ingestion_rate is not None, "format_ingestion_rate is absent"

    input_copy = copy.deepcopy(metrics_input)
    rates = derive_ingestion_rates(metrics_input)
    assert metrics_input == input_copy, "derive_ingestion_rates mutated caller's input"
    assert list(rates.keys()) == ["existing_reuse_rate", "new_paths_per_100_candidates", "model_resolution_rate"]

    # JSON null validation for zero denominators
    serialized_json = json.dumps(rates)
    if case_id == "zero_denominators":
        assert '"existing_reuse_rate":null' in serialized_json.replace(" ", "")
        assert '"new_paths_per_100_candidates":null' in serialized_json.replace(" ", "")
        assert '"model_resolution_rate":null' in serialized_json.replace(" ", "")

    for k, expected_v in expected_rates.items():
        if expected_v is None:
            assert rates[k] is None
            assert format_ingestion_rate(rates[k]) == "n/a"
        else:
            assert abs(rates[k] - expected_v) < 1e-6
            assert format_ingestion_rate(rates[k]) == expected_formatted[k]

    # Real case aggregation path proving ratio of sums vs average of percentages:
    # Case A: 1 reuse / 1 final tag (100%)
    # Case B: 0 reuse / 9 final tags (0%)
    # Aggregate through aggregate_case_metrics -> 1 reuse / 10 final tags = 10.0% (0.1000), NOT average (50.0%)
    resA = IngestionCaseResult(
        source="b1", case_id="cA", output_dir=Path("."), interactions=(),
        processed_count=1, skipped_count=0, failed_count=0,
        metrics={"pass4_reused_existing": 1, "pass4_created_new": 0, "pass4_final_tags": 1, "pass4_retained": 1, "pass4_model_resolved_groups": 1, "pass4_resolution_groups": 1},
    )
    resB = IngestionCaseResult(
        source="b1", case_id="cB", output_dir=Path("."), interactions=(),
        processed_count=1, skipped_count=0, failed_count=0,
        metrics={"pass4_reused_existing": 0, "pass4_created_new": 9, "pass4_final_tags": 9, "pass4_retained": 9, "pass4_model_resolved_groups": 0, "pass4_resolution_groups": 9},
    )
    aggregated_metrics = aggregate_case_metrics([resA, resB])
    agg_rates = derive_ingestion_rates(aggregated_metrics)
    assert abs(agg_rates["existing_reuse_rate"] - 0.1) < 1e-6
    assert format_ingestion_rate(agg_rates["existing_reuse_rate"]) == "0.1000"

    # Reject booleans, NaN, Inf, non-numbers
    with pytest.raises((ValueError, TypeError)):
        format_ingestion_rate(True)
    with pytest.raises((ValueError, TypeError)):
        format_ingestion_rate(False)
    with pytest.raises(ValueError):
        format_ingestion_rate(float("nan"))
    with pytest.raises(ValueError):
        format_ingestion_rate(float("inf"))
    with pytest.raises(ValueError):
        format_ingestion_rate(float("-inf"))
    with pytest.raises((ValueError, TypeError)):
        format_ingestion_rate("0.5")


def test_phase6_public_summary_contains_only_aggregate_values():
    SENTINEL_PROHIBITED_SECRET = "SUPER_SECRET_INTERNAL_TOKEN_XYZ123"
    SENTINEL_PROHIBITED_REASON = "Confidential internal decision prose"

    # Inject every prohibited field class into raw case metrics
    injected_raw_metrics = {
        "pass3_proposed": 2,
        "pass3_retained": 2,
        "pass3_discarded": 0,
        "pass3_expected": 2,
        "pass3_lost": 0,
        "pass4_proposed": 2,
        "pass4_retained": 2,
        "pass4_discarded": 0,
        "turns_zero_surviving_tags": 0,
        "pass3_canonical_root_rewrites": 1,
        "pass4_proposed_tags": 2,
        "pass4_resolution_groups": 1,
        "pass4_deterministic_groups": 0,
        "pass4_model_resolved_groups": 1,
        "pass4_final_tags": 1,
        "pass4_merged": 1,
        "pass4_reused_existing": 1,
        "pass4_created_new": 0,
        # Prohibited fields:
        "resolution_decisions": [
            {
                "group_key": "8f8c0b6f9c5d36b2e6a779f46c05e11d25b8a5c1044751b2c501f11788f22f94",
                "reason": SENTINEL_PROHIBITED_REASON,
                "candidate_content": "raw private user text",
                "dialogue": "private conversation",
                "prompt": "secret internal prompt",
                "secret": SENTINEL_PROHIBITED_SECRET,
                "path": "/private/dir/note.md",
                "error": "internal error trace",
            }
        ],
        "reason": "prohibited reason at top level",
        "group_key": "prohibited group key",
        "candidate_content": "prohibited candidate content",
        "dialogue": "prohibited dialogue",
        "prompt": "prohibited prompt",
        "secret": SENTINEL_PROHIBITED_SECRET,
        "path": "/private/path",
        "error": "prohibited error",
    }

    inter = InteractionIngestionResult(
        interaction_id="t1",
        note_path=Path("note.md"),
        skipped_existing=False,
        memory_worthy=True,
        stage_status={"mapping": "LIVE", "pruning": "LIVE"},
        metrics=injected_raw_metrics,
    )
    case_res = IngestionCaseResult(
        source="b1",
        case_id="c1",
        output_dir=Path("."),
        interactions=(inter,),
        processed_count=1,
        skipped_count=0,
        failed_count=0,
        metrics=injected_raw_metrics,
    )
    summary = summarize_case_results([case_res])

    # 1. Exact complete base-key set and order assertion
    assert tuple(summary.metrics.keys()) == EXPECTED_ALL_INGESTION_METRIC_KEYS

    # 2. Exact expected values for every base metric
    assert summary.metrics["pass3_proposed"] == 2
    assert summary.metrics["pass3_retained"] == 2
    assert summary.metrics["pass3_discarded"] == 0
    assert summary.metrics["pass3_expected"] == 2
    assert summary.metrics["pass3_lost"] == 0
    assert summary.metrics["pass4_proposed"] == 2
    assert summary.metrics["pass4_retained"] == 2
    assert summary.metrics["pass4_discarded"] == 0
    assert summary.metrics["turns_zero_surviving_tags"] == 0
    assert summary.metrics["pass3_canonical_root_rewrites"] == 1
    assert summary.metrics["pass4_proposed_tags"] == 2
    assert summary.metrics["pass4_resolution_groups"] == 1
    assert summary.metrics["pass4_deterministic_groups"] == 0
    assert summary.metrics["pass4_model_resolved_groups"] == 1
    assert summary.metrics["pass4_final_tags"] == 1
    assert summary.metrics["pass4_merged"] == 1
    assert summary.metrics["pass4_reused_existing"] == 1
    assert summary.metrics["pass4_created_new"] == 0

    # 3. Exact numeric types (booleans strictly rejected as integers)
    for k, v in summary.metrics.items():
        assert not isinstance(v, bool), f"Boolean value for metric '{k}' is invalid"
        assert isinstance(v, int), f"Metric '{k}' must be an integer"

    # 4. Injected sentinel values strictly absent from serialized public result
    serialized_public = json.dumps(summary.__dict__, default=str)
    assert SENTINEL_PROHIBITED_SECRET not in serialized_public
    assert SENTINEL_PROHIBITED_REASON not in serialized_public
