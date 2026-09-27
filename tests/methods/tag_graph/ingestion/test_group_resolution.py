"""Tests for Pass-4 group resolution, prompt formatting, capacity, validator, and orchestration."""

import json
import unittest
from unittest.mock import MagicMock

from src.methods.tag_graph.ingestion.errors import (
    GroupResolutionClosedSetConflictError,
    GroupResolutionError,
    GroupResolutionValidationError,
    StructuralResponseError,
)
from src.methods.tag_graph.ingestion.group_resolution import (
    calculate_group_output_budget,
    resolve_tag_groups,
    validate_group_resolution_response,
    validate_resolution_reason,
)
from src.methods.tag_graph.ingestion.prompts import format_group_resolution_prompt
from src.methods.tag_graph.ingestion.stage_runner import IngestionStageRunner, StageRunResult
from src.methods.tag_graph.ingestion.tag_grouping import (
    TagResolutionGroup,
    build_tag_resolution_groups,
)


class TestGroupResolution(unittest.TestCase):
    def test_01_validate_resolution_reason(self):
        # Valid reuse_existing reason
        r_reuse = validate_resolution_reason("both denote pottery", decision="reuse_existing")
        self.assertEqual(r_reuse, "both denote pottery")

        # Valid retain_proposed reason
        r_retain = validate_resolution_reason("creative pottery aspect distinction", decision="retain_proposed")
        self.assertEqual(r_retain, "creative pottery aspect distinction")

        # Short reuse reason < 4 chars -> raises StructuralResponseError
        with self.assertRaises(StructuralResponseError):
            validate_resolution_reason("abc", decision="reuse_existing")

        # Short retain reason < 12 chars -> raises StructuralResponseError
        with self.assertRaises(StructuralResponseError):
            validate_resolution_reason("short reason", decision="retain_proposed")

        # Generic denylist reason -> raises StructuralResponseError
        for bad in ["different", "more_specific", "new_concept", "no_equivalent", "not_equivalent", "none"]:
            with self.assertRaises(StructuralResponseError):
                validate_resolution_reason(bad, decision="retain_proposed")

        # Control characters -> raises StructuralResponseError
        with self.assertRaises(StructuralResponseError):
            validate_resolution_reason("invalid\x00reason", decision="reuse_existing")

        # Leading/trailing whitespace -> raises StructuralResponseError
        with self.assertRaises(StructuralResponseError):
            validate_resolution_reason("  both denote pottery  ", decision="reuse_existing")

    def test_02_format_group_resolution_prompt(self):
        proposed = [
            {"candidate_id": "u1", "candidate_content": "pottery class is calming", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming"},
            {"candidate_id": "u2", "candidate_content": "pottery class is relaxing", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_relaxing"},
        ]
        groups = build_tag_resolution_groups(proposed_mappings=proposed, current_tags=["activity/pottery_relaxing"])
        prompt = format_group_resolution_prompt(group=groups[0], proposed_mappings=proposed)
        self.assertIn("u1", prompt)
        self.assertIn("u2", prompt)
        self.assertIn("activity/pottery_calming", prompt)
        self.assertIn("activity/pottery_relaxing", prompt)
        self.assertIn(groups[0].group_key, prompt)

    def test_03_validate_group_resolution_response(self):
        proposed = [
            {"candidate_id": "u1", "candidate_content": "pottery class is calming", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming"},
            {"candidate_id": "u2", "candidate_content": "pottery class is relaxing", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_relaxing"},
        ]
        groups = build_tag_resolution_groups(proposed_mappings=proposed, current_tags=["activity/pottery_relaxing"])
        g = groups[0]

        valid_raw = {
            "resolutions": [
                {
                    "candidate_ids": ["u1", "u2"],
                    "decision": "reuse_existing",
                    "reason": "both candidates describe pottery as calming or relaxing",
                    "tag": "activity/pottery_relaxing",
                }
            ]
        }
        res = validate_group_resolution_response(valid_raw, group=g, proposed_mappings=proposed)
        self.assertEqual(len(res["resolutions"]), 1)
        self.assertEqual(res["resolutions"][0]["tag"], "activity/pottery_relaxing")

        # The decision has exactly one legal existing path, so an unsupported
        # copied string is deterministically normalized to that path.
        bad_tag_raw = {
            "resolutions": [
                {
                    "candidate_ids": ["u1", "u2"],
                    "decision": "reuse_existing",
                    "reason": "both candidates describe pottery as calming or relaxing",
                    "tag": "activity/invented_tag",
                }
            ]
        }
        repaired = validate_group_resolution_response(
            bad_tag_raw,
            group=g,
            proposed_mappings=proposed,
        )
        self.assertEqual(
            repaired["resolutions"][0]["tag"],
            "activity/pottery_relaxing",
        )

        # Incomplete candidate partition -> raises StructuralResponseError
        incomplete_raw = {
            "resolutions": [
                {
                    "candidate_ids": ["u1"],
                    "decision": "reuse_existing",
                    "reason": "only u1 assigned",
                    "tag": "activity/pottery_relaxing",
                }
            ]
        }
        with self.assertRaises(GroupResolutionValidationError) as incomplete:
            validate_group_resolution_response(incomplete_raw, group=g, proposed_mappings=proposed)
        self.assertEqual(incomplete.exception.code, "incomplete_partition")
        self.assertEqual(incomplete.exception.details["missing_candidate_ids"], ["u2"])

    def test_unique_partition_proposed_path_repairs_copy_error_only_when_unambiguous(self):
        singleton = [
            {
                "candidate_id": "a1",
                "candidate_content": "assistant suggested a distinctive account name",
                "candidate_type": "fact",
                "category": "what",
                "tag": "recommendation/assistant/name_distinctive_example",
            }
        ]
        singleton_group = build_tag_resolution_groups(
            proposed_mappings=singleton,
            current_tags=["recommendation/assistant/name_other_example"],
        )[0]
        repaired = validate_group_resolution_response(
            {
                "resolutions": [
                    {
                        "candidate_ids": ["a1"],
                        "decision": "retain_proposed",
                        "reason": "preserve the distinctive suggested account name",
                        "tag": "recommendation/assistant/name_distinctive_examplified",
                    }
                ]
            },
            group=singleton_group,
            proposed_mappings=singleton,
        )
        self.assertEqual(
            repaired["resolutions"][0]["tag"],
            "recommendation/assistant/name_distinctive_example",
        )

        # Exact paths from the other decision's closed set are semantic
        # inconsistencies, not copy errors, even when each decision has only
        # one legal path.
        with self.assertRaises(GroupResolutionValidationError) as retain_existing:
            validate_group_resolution_response(
                {
                    "resolutions": [
                        {
                            "candidate_ids": ["a1"],
                            "decision": "retain_proposed",
                            "reason": "preserve the distinctive suggested account name",
                            "tag": "recommendation/assistant/name_other_example",
                        }
                    ]
                },
                group=singleton_group,
                proposed_mappings=singleton,
            )
        self.assertEqual(
            retain_existing.exception.code,
            "unsupported_proposed_path",
        )

        with self.assertRaises(GroupResolutionValidationError) as reuse_proposed:
            validate_group_resolution_response(
                {
                    "resolutions": [
                        {
                            "candidate_ids": ["a1"],
                            "decision": "reuse_existing",
                            "reason": "reuse the supplied existing account-name path",
                            "tag": "recommendation/assistant/name_distinctive_example",
                        }
                    ]
                },
                group=singleton_group,
                proposed_mappings=singleton,
            )
        self.assertEqual(
            reuse_proposed.exception.code,
            "unsupported_existing_path",
        )

        ambiguous = [
            {
                "candidate_id": "u1",
                "candidate_content": "pottery is calming",
                "candidate_type": "fact",
                "category": "what",
                "tag": "activity/pottery_calming",
            },
            {
                "candidate_id": "u2",
                "candidate_content": "pottery is relaxing",
                "candidate_type": "fact",
                "category": "what",
                "tag": "activity/pottery_relaxing",
            },
        ]
        ambiguous_group = build_tag_resolution_groups(
            proposed_mappings=ambiguous,
            current_tags=[],
        )[0]
        with self.assertRaises(GroupResolutionValidationError) as invalid_path:
            validate_group_resolution_response(
                {
                    "resolutions": [
                        {
                            "candidate_ids": ["u1", "u2"],
                            "decision": "retain_proposed",
                            "reason": "preserve one of the distinct pottery meanings",
                            "tag": "activity/pottery_invented",
                        }
                    ]
                },
                group=ambiguous_group,
                proposed_mappings=ambiguous,
            )
        self.assertEqual(
            invalid_path.exception.code,
            "unsupported_proposed_path",
        )

    def test_04_calculate_group_output_budget(self):
        proposed = [
            {"candidate_id": "u1", "candidate_content": "pottery class is calming", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming"},
            {"candidate_id": "u2", "candidate_content": "pottery class is relaxing", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_relaxing"},
        ]
        groups = build_tag_resolution_groups(proposed_mappings=proposed, current_tags=["activity/pottery_relaxing"])
        budget = calculate_group_output_budget(group=groups[0], proposed_mappings=proposed)
        self.assertGreaterEqual(budget, 4096)

    def test_closed_set_conflict_is_a_structured_terminal_result(self):
        proposed = [
            {"candidate_id": "u1", "candidate_content": "delivery is by email", "candidate_type": "fact", "category": "what", "tag": "delivery/method"},
            {"candidate_id": "u2", "candidate_content": "delivery is by postal mail", "candidate_type": "fact", "category": "what", "tag": "delivery/method"},
        ]
        group = build_tag_resolution_groups(
            proposed_mappings=proposed,
            current_tags=["delivery/method"],
        )[0]
        response = {
            "resolutions": [],
            "closed_set_conflict": {
                "candidate_ids": ["u1", "u2"],
                "reason": (
                    "The candidates specify different delivery channels but every "
                    "supplied path collapses that distinction."
                ),
            },
        }

        with self.assertRaises(GroupResolutionClosedSetConflictError) as conflict:
            validate_group_resolution_response(
                response,
                group=group,
                proposed_mappings=proposed,
            )

        self.assertEqual(conflict.exception.code, "closed_set_conflict")
        self.assertEqual(
            conflict.exception.details["candidate_ids"],
            ["u1", "u2"],
        )

    def test_05_resolve_tag_groups_capabilities_and_preflight(self):
        proposed = [
            {"candidate_id": "u1", "candidate_content": "pottery class is calming", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming"},
            {"candidate_id": "u2", "candidate_content": "pottery class is relaxing", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_relaxing"},
        ]
        groups = build_tag_resolution_groups(proposed_mappings=proposed, current_tags=["activity/pottery_relaxing"])
        runner = MagicMock(spec=IngestionStageRunner)

        # Non-int capability -> raises ValueError
        with self.assertRaises(ValueError):
            resolve_tag_groups(
                groups=groups,
                proposed_mappings=proposed,
                current_tags=["activity/pottery_relaxing"],
                stage_runner=runner,
                model_context_limit=True,  # bool is invalid
                model_output_limit=32768,
            )

        # Context limit too small -> lossless deterministic fallback, with no
        # impossible provider request.
        result = resolve_tag_groups(
            groups=groups,
            proposed_mappings=proposed,
            current_tags=["activity/pottery_relaxing"],
            stage_runner=runner,
            model_context_limit=10,
            model_output_limit=32768,
        )
        runner.run.assert_not_called()
        self.assertTrue(result.cached)

    def test_06_resolve_tag_groups_deterministic_only(self):
        # 1 isolated proposed tag -> deterministic isolated_new, no LLM call
        proposed = [
            {"candidate_id": "u1", "candidate_content": "unique fact", "candidate_type": "fact", "category": "what", "tag": "activity/unique_tag"}
        ]
        groups = build_tag_resolution_groups(proposed_mappings=proposed, current_tags=[])
        runner = MagicMock(spec=IngestionStageRunner)

        res = resolve_tag_groups(
            groups=groups,
            proposed_mappings=proposed,
            current_tags=[],
            stage_runner=runner,
            model_context_limit=65536,
            model_output_limit=32768,
        )
        runner.run.assert_not_called()
        self.assertTrue(res.cached)
        self.assertEqual(len(res.mappings), 1)
        self.assertEqual(res.mappings[0]["tag"], "activity/unique_tag")
        self.assertEqual(res.metrics["deterministic_groups"], 1)
        self.assertEqual(res.metrics["model_resolved_groups"], 0)

    def test_07_resolve_tag_groups_ambiguous_llm_call(self):
        proposed = [
            {"candidate_id": "u1", "candidate_content": "pottery class is calming", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming"},
            {"candidate_id": "u2", "candidate_content": "pottery class is relaxing", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_relaxing"},
        ]
        groups = build_tag_resolution_groups(proposed_mappings=proposed, current_tags=["activity/pottery_relaxing"])
        runner = MagicMock(spec=IngestionStageRunner)

        res_dict = {
            "resolutions": [
                {
                    "candidate_ids": ["u1", "u2"],
                    "decision": "reuse_existing",
                    "reason": "both candidates describe pottery as calming or relaxing",
                    "tag": "activity/pottery_relaxing",
                }
            ]
        }
        mock_stage_res = StageRunResult(
            text=json.dumps(res_dict),
            parsed=res_dict,
            cached=False,
        )
        runner.run.return_value = mock_stage_res

        res = resolve_tag_groups(
            groups=groups,
            proposed_mappings=proposed,
            current_tags=["activity/pottery_relaxing"],
            stage_runner=runner,
            model_context_limit=65536,
            model_output_limit=32768,
        )

        runner.run.assert_called_once()
        self.assertFalse(res.cached)
        self.assertEqual(len(res.mappings), 1)
        self.assertEqual(res.mappings[0]["tag"], "activity/pottery_relaxing")
        self.assertEqual(res.mappings[0]["candidate_ids"], ["u1", "u2"])
        self.assertEqual(res.mappings[0]["categories"], ["what"])
        self.assertEqual(res.metrics["model_resolved_groups"], 1)
        self.assertEqual(res.metrics["reused_existing"], 1)
        self.assertEqual(res.metrics["created_new"], 0)

    def test_08_later_group_failure_atomicity(self):
        # 2 ambiguous groups: g1 succeeds, g2 fails
        proposed = [
            {"candidate_id": "u1", "candidate_content": "pottery class is calming", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming"},
            {"candidate_id": "u2", "candidate_content": "pottery class is relaxing", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_relaxing"},
            {"candidate_id": "u3", "candidate_content": "swimming pool visit", "candidate_type": "fact", "category": "what", "tag": "activity/swimming_pool_visit"},
            {"candidate_id": "u4", "candidate_content": "swimming pool outing", "candidate_type": "fact", "category": "what", "tag": "activity/swimming_pool"},
        ]
        groups = build_tag_resolution_groups(
            proposed_mappings=proposed,
            current_tags=["activity/pottery_relaxing", "activity/swimming_pool"]
        )
        self.assertEqual(len(groups), 2)

        runner = MagicMock(spec=IngestionStageRunner)
        res_dict_1 = {
            "resolutions": [
                {
                    "candidate_ids": ["u1", "u2"],
                    "decision": "reuse_existing",
                    "reason": "both candidates describe pottery as calming or relaxing",
                    "tag": "activity/pottery_relaxing",
                }
            ]
        }
        res_dict_2 = {"resolutions": "invalid_not_a_list"}

        runner.run.side_effect = [
            StageRunResult(text=json.dumps(res_dict_1), parsed=res_dict_1, cached=False),
            StructuralResponseError("Failed on group 2"),
        ]

        with self.assertRaises(StructuralResponseError):
            resolve_tag_groups(
                groups=groups,
                proposed_mappings=proposed,
                current_tags=["activity/pottery_relaxing", "vehicle/bus_office"],
                stage_runner=runner,
                model_context_limit=65536,
                model_output_limit=32768,
            )

    def test_09_structured_resolution_decisions_and_audit(self):
        proposed = [
            {"candidate_id": "u1", "candidate_content": "pottery class is calming", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming"},
            {"candidate_id": "u2", "candidate_content": "pottery class is relaxing", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_relaxing"},
        ]
        groups = build_tag_resolution_groups(proposed_mappings=proposed, current_tags=["activity/pottery_relaxing"])
        runner = MagicMock(spec=IngestionStageRunner)

        res_dict = {
            "resolutions": [
                {
                    "candidate_ids": ["u1", "u2"],
                    "decision": "reuse_existing",
                    "reason": "both candidates describe pottery as calming or relaxing",
                    "tag": "activity/pottery_relaxing",
                }
            ]
        }
        runner.run.return_value = StageRunResult(text=json.dumps(res_dict), parsed=res_dict, cached=False)

        res = resolve_tag_groups(
            groups=groups,
            proposed_mappings=proposed,
            current_tags=["activity/pottery_relaxing"],
            stage_runner=runner,
            model_context_limit=65536,
            model_output_limit=32768,
        )

        decisions = res.metrics["resolution_decisions"]
        self.assertIsInstance(decisions, (tuple, list))
        self.assertEqual(len(decisions), 1)
        rec = decisions[0]
        self.assertIsInstance(rec, dict)
        EXACT_EIGHT_KEYS = {
            "candidate_ids", "existing_alternatives", "final_tag",
            "group_key", "model_checked", "outcome", "proposed_tags", "reason"
        }
        self.assertEqual(set(rec.keys()), EXACT_EIGHT_KEYS)
        self.assertEqual(rec["candidate_ids"], ["u1", "u2"])
        self.assertEqual(rec["proposed_tags"], ["activity/pottery_calming", "activity/pottery_relaxing"])
        self.assertEqual(rec["existing_alternatives"], ["activity/pottery_relaxing"])
        self.assertEqual(rec["model_checked"], True)
        self.assertEqual(rec["outcome"], "reuse_existing")
        self.assertEqual(rec["final_tag"], "activity/pottery_relaxing")

        audit = res.mappings[0]["resolution_audit"]
        self.assertIsInstance(audit, (tuple, list))
        self.assertEqual(len(audit), 1)
        self.assertEqual(set(audit[0].keys()), EXACT_EIGHT_KEYS)
        self.assertEqual(audit[0]["final_tag"], "activity/pottery_relaxing")

    def test_10_exact_str_type_check_reason(self):
        class StrSubclass(str):
            pass

        with self.assertRaises(StructuralResponseError):
            validate_resolution_reason(StrSubclass("both denote pottery"), decision="reuse_existing")

    def test_11_forged_group_key_rejected_in_resolver_and_formatter(self):
        from src.methods.tag_graph.ingestion.tag_grouping import TagResolutionGroup
        proposed = [{"candidate_id": "u1", "candidate_content": "pottery class", "candidate_type": "fact", "category": "what", "tag": "activity/pottery"}]
        g = build_tag_resolution_groups(proposed_mappings=proposed, current_tags=[])[0]
        forged_g = TagResolutionGroup(
            group_key="0" * 64,
            candidate_ids=g.candidate_ids,
            proposed_tags=g.proposed_tags,
            existing_alternatives=g.existing_alternatives,
            deterministic_outcome=g.deterministic_outcome,
        )

        runner = MagicMock(spec=IngestionStageRunner)

        # Formatter rejects forged key
        with self.assertRaises(GroupResolutionError):
            format_group_resolution_prompt(group=forged_g, proposed_mappings=proposed)

        # Deterministic resolver rejects forged key
        with self.assertRaises(GroupResolutionError):
            resolve_tag_groups(
                groups=[forged_g],
                proposed_mappings=proposed,
                current_tags=[],
                stage_runner=runner,
                model_context_limit=65536,
                model_output_limit=32768,
            )

    def test_12_prompt_byte_boundary_preflight(self):
        proposed = [
            {"candidate_id": "u1", "candidate_content": "pottery calming", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming"},
            {"candidate_id": "u2", "candidate_content": "pottery relaxing", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_relaxing"},
        ]
        groups = build_tag_resolution_groups(proposed_mappings=proposed, current_tags=["activity/pottery_relaxing"])
        runner = MagicMock(spec=IngestionStageRunner)

        # Mock format_group_resolution_prompt to return exact 32,768 bytes -> preflight passes
        with unittest.mock.patch("src.methods.tag_graph.ingestion.group_resolution.format_group_resolution_prompt", return_value="a" * 32768):
            res_dict = {
                "resolutions": [{"candidate_ids": ["u1", "u2"], "decision": "reuse_existing", "reason": "both describe pottery", "tag": "activity/pottery_relaxing"}]
            }
            runner.run.return_value = StageRunResult(text=json.dumps(res_dict), parsed=res_dict, cached=False)
            resolve_tag_groups(
                groups=groups,
                proposed_mappings=proposed,
                current_tags=["activity/pottery_relaxing"],
                stage_runner=runner,
                model_context_limit=100000,
                model_output_limit=32768,
            )

        # 32,769 bytes -> deterministic lossless fallback before provider call.
        # This prevents a valid-but-unsendable group from being deferred forever.
        runner.reset_mock()
        with unittest.mock.patch("src.methods.tag_graph.ingestion.group_resolution.format_group_resolution_prompt", return_value="a" * 32769):
            result = resolve_tag_groups(
                groups=groups,
                proposed_mappings=proposed,
                current_tags=["activity/pottery_relaxing"],
                stage_runner=runner,
                model_context_limit=100000,
                model_output_limit=32768,
            )
        runner.run.assert_not_called()
        self.assertTrue(result.cached)
        self.assertEqual(
            [mapping["tag"] for mapping in result.mappings],
            ["activity/pottery_calming", "activity/pottery_relaxing"],
        )
        self.assertTrue(all(
            decision["outcome"] == "capacity_retained_proposed"
            for mapping in result.mappings
            for decision in mapping["resolution_audit"]
        ))

    def test_13_output_allowance_boundary(self):
        proposed = [
            {"candidate_id": "u1", "candidate_content": "pottery calming", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming"},
            {"candidate_id": "u2", "candidate_content": "pottery relaxing", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_relaxing"},
        ]
        groups = build_tag_resolution_groups(proposed_mappings=proposed, current_tags=["activity/pottery_relaxing"])
        budget = calculate_group_output_budget(group=groups[0], proposed_mappings=proposed)
        runner = MagicMock(spec=IngestionStageRunner)

        res_dict = {
            "resolutions": [{"candidate_ids": ["u1", "u2"], "decision": "reuse_existing", "reason": "both describe pottery", "tag": "activity/pottery_relaxing"}]
        }
        runner.run.return_value = StageRunResult(text=json.dumps(res_dict), parsed=res_dict, cached=False)

        # model_output_limit == budget -> preflight passes
        resolve_tag_groups(
            groups=groups,
            proposed_mappings=proposed,
            current_tags=["activity/pottery_relaxing"],
            stage_runner=runner,
            model_context_limit=65536,
            model_output_limit=budget,
        )

        # model_output_limit == budget - 1 -> lossless fallback before provider call.
        runner.reset_mock()
        result = resolve_tag_groups(
            groups=groups,
            proposed_mappings=proposed,
            current_tags=["activity/pottery_relaxing"],
            stage_runner=runner,
            model_context_limit=65536,
            model_output_limit=budget - 1,
        )
        runner.run.assert_not_called()
        self.assertTrue(result.cached)

    def test_14_mixed_live_cache_truth_table(self):
        proposed = [
            {"candidate_id": "u1", "candidate_content": "pottery class is calming", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming"},
            {"candidate_id": "u2", "candidate_content": "pottery class is relaxing", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_relaxing"},
            {"candidate_id": "u3", "candidate_content": "swimming pool visit", "candidate_type": "fact", "category": "what", "tag": "activity/swimming_pool_visit"},
            {"candidate_id": "u4", "candidate_content": "swimming pool outing", "candidate_type": "fact", "category": "what", "tag": "activity/swimming_pool"},
        ]
        groups = build_tag_resolution_groups(proposed_mappings=proposed, current_tags=["activity/pottery_relaxing", "activity/swimming_pool"])
        self.assertEqual(len(groups), 2)

        runner = MagicMock(spec=IngestionStageRunner)
        res1 = {"resolutions": [{"candidate_ids": ["u1", "u2"], "decision": "reuse_existing", "reason": "both describe pottery", "tag": "activity/pottery_relaxing"}]}
        res2 = {"resolutions": [{"candidate_ids": ["u3", "u4"], "decision": "reuse_existing", "reason": "both describe swimming pool", "tag": "activity/swimming_pool"}]}

        # Group 1 cached=True, Group 2 cached=False -> mixed overall_cached is False
        runner.run.side_effect = [
            StageRunResult(text=json.dumps(res1), parsed=res1, cached=True),
            StageRunResult(text=json.dumps(res2), parsed=res2, cached=False),
        ]
        res_mixed = resolve_tag_groups(
            groups=groups,
            proposed_mappings=proposed,
            current_tags=["activity/pottery_relaxing", "activity/swimming_pool"],
            stage_runner=runner,
            model_context_limit=65536,
            model_output_limit=32768,
        )
        self.assertFalse(res_mixed.cached)

        # Both cached -> overall_cached is True
        runner.run.side_effect = [
            StageRunResult(text=json.dumps(res1), parsed=res1, cached=True),
            StageRunResult(text=json.dumps(res2), parsed=res2, cached=True),
        ]
        res_all_cached = resolve_tag_groups(
            groups=groups,
            proposed_mappings=proposed,
            current_tags=["activity/pottery_relaxing", "activity/swimming_pool"],
            stage_runner=runner,
            model_context_limit=65536,
            model_output_limit=32768,
        )
        self.assertTrue(res_all_cached.cached)

    def test_15_group_coverage_and_grounded_order_validation(self):
        p1 = {"candidate_id": "u1", "candidate_content": "c1", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming"}
        p2 = {"candidate_id": "u2", "candidate_content": "c2", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_relaxing"}
        proposed = [p1, p2]
        groups = build_tag_resolution_groups(proposed_mappings=proposed, current_tags=[])
        runner = MagicMock(spec=IngestionStageRunner)

        # Both empty -> success
        empty_res = resolve_tag_groups(groups=[], proposed_mappings=[], current_tags=[], stage_runner=runner, model_context_limit=65536, model_output_limit=32768)
        self.assertTrue(empty_res.cached)
        self.assertEqual(empty_res.mappings, [])

        # Empty groups + non-empty proposed -> GroupResolutionError
        with self.assertRaises(GroupResolutionError):
            resolve_tag_groups(groups=[], proposed_mappings=proposed, current_tags=[], stage_runner=runner, model_context_limit=65536, model_output_limit=32768)

        # Non-empty groups + empty proposed -> GroupResolutionError
        with self.assertRaises(GroupResolutionError):
            resolve_tag_groups(groups=groups, proposed_mappings=[], current_tags=[], stage_runner=runner, model_context_limit=65536, model_output_limit=32768)

        # Omitted group (only pass group 1 for candidate u1) -> GroupResolutionError
        g_only_u1 = build_tag_resolution_groups(proposed_mappings=[p1], current_tags=[])
        with self.assertRaises(GroupResolutionError):
            resolve_tag_groups(groups=g_only_u1, proposed_mappings=proposed, current_tags=[], stage_runner=runner, model_context_limit=65536, model_output_limit=32768)

        # Reversed group order -> GroupResolutionError
        p_two_groups = [
            {"candidate_id": "u1", "candidate_content": "c1", "candidate_type": "fact", "category": "what", "tag": "vehicle/bus"},
            {"candidate_id": "u2", "candidate_content": "c2", "candidate_type": "fact", "category": "what", "tag": "activity/swimming"},
        ]
        two_g = build_tag_resolution_groups(proposed_mappings=p_two_groups, current_tags=[])
        reversed_g = [two_g[1], two_g[0]]
        with self.assertRaises(GroupResolutionError):
            resolve_tag_groups(groups=reversed_g, proposed_mappings=p_two_groups, current_tags=[], stage_runner=runner, model_context_limit=65536, model_output_limit=32768)

        # Valid interleaved groups: u1: pottery_calming, u2: bus, u3: pottery_relaxing
        p_interleaved = [
            {"candidate_id": "u1", "candidate_content": "c1", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming"},
            {"candidate_id": "u2", "candidate_content": "c2", "candidate_type": "fact", "category": "what", "tag": "vehicle/bus"},
            {"candidate_id": "u3", "candidate_content": "c3", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_relaxing"},
        ]
        g_interleaved = build_tag_resolution_groups(proposed_mappings=p_interleaved, current_tags=[])
        self.assertEqual(len(g_interleaved), 2)
        self.assertEqual(g_interleaved[0].candidate_ids, ("u1", "u3"))
        self.assertEqual(g_interleaved[1].candidate_ids, ("u2",))
        res_interleaved = resolve_tag_groups(
            groups=g_interleaved,
            proposed_mappings=p_interleaved,
            current_tags=[],
            stage_runner=runner,
            model_context_limit=65536,
            model_output_limit=32768,
        )
        self.assertTrue(res_interleaved.cached)

        # Candidate order inside single group violation -> GroupResolutionError
        g_bad_internal = [
            TagResolutionGroup(
                group_key=g_interleaved[0].group_key,
                candidate_ids=("u3", "u1"),  # u3 before u1 is out of order
                proposed_tags=g_interleaved[0].proposed_tags,
                existing_alternatives=g_interleaved[0].existing_alternatives,
                deterministic_outcome=g_interleaved[0].deterministic_outcome,
            ),
            g_interleaved[1],
        ]
        with self.assertRaises(GroupResolutionError):
            resolve_tag_groups(groups=g_bad_internal, proposed_mappings=p_interleaved, current_tags=[], stage_runner=runner, model_context_limit=65536, model_output_limit=32768)

    def test_16_constructed_64_32_32_group_exact_metrics_and_capacities(self):
        from src.methods.tag_graph.ingestion.canonical_reuse import compare_canonical_tag_pair
        from src.methods.tag_graph.ingestion.tag_grouping import (
            ExistingGroupAlternative,
            ProposedExistingMatch,
            TagResolutionGroup,
            compute_group_key,
        )

        c_ids = tuple(f"u{i}" for i in range(64))
        p_tags = tuple(f"activity/pottery_style_{i}" for i in range(32))
        current_32_existing = [f"activity/pottery_existing_{i}" for i in range(32)]

        e_tags_list = []
        for i in range(32):
            e_tag = f"activity/pottery_existing_{i}"
            p_tag = p_tags[i % 32]
            match_res = compare_canonical_tag_pair(p_tag, e_tag)
            self.assertIsNotNone(match_res)
            e_tags_list.append(
                ExistingGroupAlternative(
                    tag=e_tag,
                    matches=(
                        ProposedExistingMatch(
                            proposed_tag=p_tag,
                            score=match_res.score,
                            reasons=match_res.reasons,
                        ),
                    ),
                )
            )
        e_tags = tuple(e_tags_list)

        for alt in e_tags:
            self.assertGreaterEqual(len(alt.matches), 1)
            self.assertIsInstance(alt.matches[0], ProposedExistingMatch)
            self.assertIn("same_root", alt.matches[0].reasons)
            # Progressive bases intentionally distinguish `existing` through
            # its `exist` token, so these synthetic alternatives remain
            # related but do not cross the high-Jaccard threshold.
            self.assertNotIn("high_jaccard", alt.matches[0].reasons)

        p_64_32_32 = [
            {
                "candidate_id": f"u{i}",
                "candidate_content": f"pottery class content describing style {i % 32}",
                "candidate_type": "fact",
                "category": "what",
                "tag": p_tags[i % 32],
            }
            for i in range(64)
        ]

        g_64 = TagResolutionGroup(
            group_key="",
            candidate_ids=c_ids,
            proposed_tags=p_tags,
            existing_alternatives=e_tags,
            deterministic_outcome=None,
        )
        g_64_key = compute_group_key(g_64, p_64_32_32)
        g_64_valid = TagResolutionGroup(
            group_key=g_64_key,
            candidate_ids=c_ids,
            proposed_tags=p_tags,
            existing_alternatives=e_tags,
            deterministic_outcome=None,
        )

        prompt = format_group_resolution_prompt(group=g_64_valid, proposed_mappings=p_64_32_32)
        prompt_bytes = len(prompt.encode("utf-8"))
        self.assertLessEqual(prompt_bytes, 32768)

        output_budget = calculate_group_output_budget(group=g_64_valid, proposed_mappings=p_64_32_32)
        self.assertLessEqual(output_budget, 32768)
        self.assertLessEqual(prompt_bytes + output_budget, 65536)

        # Construct complete 64-partition maximum valid response (32 retain_proposed + 32 reuse_existing)
        base_retain = "preserve proposed distinction aspect"
        x_pad_retain = 256 - len(json.dumps(base_retain, ensure_ascii=False).encode("utf-8"))
        reason_retain_256 = base_retain + "x" * x_pad_retain
        self.assertEqual(len(json.dumps(reason_retain_256, ensure_ascii=False).encode("utf-8")), 256)

        base_reuse = "reuse existing tag match aspect"
        x_pad_reuse = 256 - len(json.dumps(base_reuse, ensure_ascii=False).encode("utf-8"))
        reason_reuse_256 = base_reuse + "x" * x_pad_reuse
        self.assertEqual(len(json.dumps(reason_reuse_256, ensure_ascii=False).encode("utf-8")), 256)

        max_resolutions = []
        # 32 retain_proposed partitions for u0..u31
        for i in range(32):
            max_resolutions.append({
                "candidate_ids": [f"u{i}"],
                "decision": "retain_proposed",
                "tag": p_tags[i],
                "reason": reason_retain_256,
            })
        # 32 reuse_existing partitions for u32..u63
        for i in range(32):
            max_resolutions.append({
                "candidate_ids": [f"u{i+32}"],
                "decision": "reuse_existing",
                "tag": e_tags[i].tag,
                "reason": reason_reuse_256,
            })

        max_response_data = {"resolutions": max_resolutions}
        # Compact serialization with separators=(",", ":")
        max_response_text = json.dumps(max_response_data, ensure_ascii=False, separators=(",", ":"))
        max_json_bytes = len(max_response_text.encode("utf-8"))

        # Prove validator accepts compact maximum response
        val_res = validate_group_resolution_response(max_response_data, group=g_64_valid, proposed_mappings=p_64_32_32)
        self.assertEqual(len(val_res["resolutions"]), 64)

        # Prove calculation: max_json_bytes + 512 is contained within output_budget
        self.assertLessEqual(max_json_bytes + 512, output_budget)

        # Oversized connected components are partitioned into deterministic
        # per-tag retention groups, avoiding an unchanged oversized retry.
        p_65 = [
            {"candidate_id": f"u{i}", "candidate_content": f"c{i}", "candidate_type": "fact", "category": "what", "tag": p_tags[i % 32]}
            for i in range(65)
        ]
        groups_65 = build_tag_resolution_groups(
            proposed_mappings=p_65, current_tags=[]
        )
        self.assertTrue(all(
            group.deterministic_outcome == "capacity_retained_proposed"
            for group in groups_65
        ))

        p_33_proposed = [
            {"candidate_id": f"u{i}", "candidate_content": f"c{i}", "candidate_type": "fact", "category": "what", "tag": f"activity/pottery_style_{i}"}
            for i in range(33)
        ]
        groups_33_proposed = build_tag_resolution_groups(
            proposed_mappings=p_33_proposed, current_tags=[]
        )
        self.assertEqual(len(groups_33_proposed), 33)

        # 33 qualifying existing alternatives are deterministically bounded to 32
        # (with the overflow recorded), rather than raising.
        p_33_existing = [
            {"candidate_id": "u0", "candidate_content": "c0", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_style_0"}
        ]
        current_33 = [f"activity/pottery_style_0_alt_{i}" for i in range(33)]
        groups_33 = build_tag_resolution_groups(proposed_mappings=p_33_existing, current_tags=current_33)
        self.assertEqual(len(groups_33), 1)
        self.assertEqual(len(groups_33[0].existing_alternatives), 32)
        self.assertEqual(groups_33[0].existing_alternatives_omitted, 1)

        runner = MagicMock(spec=IngestionStageRunner)
        runner.run.side_effect = lambda **kwargs: StageRunResult(
            text=json.dumps(kwargs["validator"](max_response_data), ensure_ascii=False, separators=(",", ":")),
            parsed=kwargs["validator"](max_response_data),
            cached=False,
        )

        # Model output limit exact equality passes preflight, validates maximum response, and successfully finalizes
        res_64 = resolve_tag_groups(
            groups=[g_64_valid],
            proposed_mappings=p_64_32_32,
            current_tags=current_32_existing,
            stage_runner=runner,
            model_context_limit=65536,
            model_output_limit=output_budget,
        )
        self.assertEqual(len(res_64.mappings), 64)
        self.assertEqual(sum(len(m["candidate_ids"]) for m in res_64.mappings), 64)
        self.assertEqual(res_64.metrics["model_resolved_groups"], 1)

        # Model output limit one token below budget retains the exact proposed
        # tags rather than deferring an impossible group forever.
        runner.reset_mock()
        fallback = resolve_tag_groups(
            groups=[g_64_valid],
            proposed_mappings=p_64_32_32,
            current_tags=[],
            stage_runner=runner,
            model_context_limit=65536,
            model_output_limit=output_budget - 1,
        )
        runner.run.assert_not_called()
        self.assertTrue(fallback.cached)
        self.assertEqual(
            sum(len(mapping["candidate_ids"]) for mapping in fallback.mappings),
            64,
        )

    def test_17_reason_validation_exact_256_byte_boundary(self):
        # reuse_existing reason 256 bytes
        base_reuse = "reuse existing tag match because "
        x_count = 256 - len(json.dumps(base_reuse, ensure_ascii=False).encode("utf-8"))
        reason_256 = base_reuse + "x" * x_count
        self.assertEqual(len(json.dumps(reason_256, ensure_ascii=False).encode("utf-8")), 256)
        validate_resolution_reason(reason_256, decision="reuse_existing")

        # 257 bytes -> raises StructuralResponseError
        reason_257 = reason_256 + "x"
        with self.assertRaises(StructuralResponseError):
            validate_resolution_reason(reason_257, decision="reuse_existing")

        # Control character \n -> raises StructuralResponseError
        with self.assertRaises(StructuralResponseError):
            validate_resolution_reason("invalid\nreason string", decision="reuse_existing")

        # Leading whitespace -> raises StructuralResponseError
        with self.assertRaises(StructuralResponseError):
            validate_resolution_reason("  leading space", decision="reuse_existing")

    def test_18_all_group_capacity_preflight_stops_before_first_call(self):
        p = [
            {"candidate_id": "u1", "candidate_content": "c1", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming"},
            {"candidate_id": "u2", "candidate_content": "c2", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_relaxing"},
            {"candidate_id": "u3", "candidate_content": "c3", "candidate_type": "fact", "category": "what", "tag": "activity/swimming_pool_visit"},
            {"candidate_id": "u4", "candidate_content": "c4", "candidate_type": "fact", "category": "what", "tag": "activity/swimming_pool"},
        ]
        groups = build_tag_resolution_groups(proposed_mappings=p, current_tags=["activity/pottery_relaxing", "activity/swimming_pool"])
        self.assertEqual(len(groups), 2)

        runner = MagicMock(spec=IngestionStageRunner)

        # A single oversized group falls back; unrelated sendable groups still
        # run, proving the fallback is group-local.
        real_format = format_group_resolution_prompt
        def mock_format(*, group, proposed_mappings):
            if group.group_key == groups[1].group_key:
                return "a" * 32769
            return real_format(group=group, proposed_mappings=proposed_mappings)

        first_group_response = {
            "resolutions": [
                {
                    "candidate_ids": ["u1"],
                    "decision": "retain_proposed",
                    "reason": "preserve separate pottery facts",
                    "tag": "activity/pottery_calming",
                },
                {
                    "candidate_ids": ["u2"],
                    "decision": "retain_proposed",
                    "reason": "preserve separate pottery facts",
                    "tag": "activity/pottery_relaxing",
                },
            ]
        }
        runner.run.return_value = StageRunResult(
            text=json.dumps(first_group_response),
            parsed=first_group_response,
            cached=False,
        )
        with unittest.mock.patch("src.methods.tag_graph.ingestion.group_resolution.format_group_resolution_prompt", side_effect=mock_format):
            result = resolve_tag_groups(
                groups=groups,
                proposed_mappings=p,
                current_tags=["activity/pottery_relaxing", "activity/swimming_pool"],
                stage_runner=runner,
                model_context_limit=65536,
                model_output_limit=32768,
            )

        runner.run.assert_called_once()
        self.assertFalse(result.cached)

    def test_19_protected_distinctions_model_partition_resolution(self):
        p = [
            {"candidate_id": "u1", "candidate_content": "calming studio pottery class", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming_studio"},
            {"candidate_id": "u2", "candidate_content": "calming group pottery class", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming_class"},
        ]
        groups = build_tag_resolution_groups(proposed_mappings=p, current_tags=[])
        self.assertEqual(len(groups), 1)
        self.assertIsNone(groups[0].deterministic_outcome)

        runner = MagicMock(spec=IngestionStageRunner)
        model_res = {
            "resolutions": [
                {
                    "candidate_ids": ["u1"],
                    "decision": "retain_proposed",
                    "reason": "preserve studio pottery distinction",
                    "tag": "activity/pottery_calming_studio",
                },
                {
                    "candidate_ids": ["u2"],
                    "decision": "retain_proposed",
                    "reason": "preserve group pottery distinction",
                    "tag": "activity/pottery_calming_class",
                },
            ]
        }
        runner.run.return_value = StageRunResult(text=json.dumps(model_res), parsed=model_res, cached=False)

        res = resolve_tag_groups(
            groups=groups,
            proposed_mappings=p,
            current_tags=[],
            stage_runner=runner,
            model_context_limit=65536,
            model_output_limit=32768,
        )

        self.assertEqual(len(res.mappings), 2)
        tags = [m["tag"] for m in res.mappings]
        self.assertEqual(tags, ["activity/pottery_calming_studio", "activity/pottery_calming_class"])
        self.assertEqual(res.mappings[0]["candidate_ids"], ["u1"])
        self.assertEqual(res.mappings[1]["candidate_ids"], ["u2"])

    def test_20_real_formatter_prompt_utf8_boundary(self):
        p1 = {"candidate_id": "u1", "candidate_content": "short content", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming"}
        p2 = {"candidate_id": "u2", "candidate_content": "short content", "category": "what", "candidate_type": "fact", "tag": "activity/pottery_relaxing"}
        proposed = [p1, p2]
        groups = build_tag_resolution_groups(proposed_mappings=proposed, current_tags=[])
        g = groups[0]

        base_prompt = format_group_resolution_prompt(group=g, proposed_mappings=proposed)
        base_bytes = len(base_prompt.encode("utf-8"))
        needed_bytes = 32768 - base_bytes
        filler = "x" * needed_bytes

        p1_exact = dict(p1, candidate_content=p1["candidate_content"] + filler)
        proposed_exact = [p1_exact, p2]
        g_exact = build_tag_resolution_groups(proposed_mappings=proposed_exact, current_tags=[])[0]

        rendered_exact = format_group_resolution_prompt(group=g_exact, proposed_mappings=proposed_exact)
        self.assertEqual(len(rendered_exact.encode("utf-8")), 32768)

        runner = MagicMock(spec=IngestionStageRunner)
        model_res = {
            "resolutions": [
                {"candidate_ids": ["u1"], "decision": "retain_proposed", "reason": "preserve calming pottery aspect", "tag": "activity/pottery_calming"},
                {"candidate_ids": ["u2"], "decision": "retain_proposed", "reason": "preserve relaxing pottery aspect", "tag": "activity/pottery_relaxing"},
            ]
        }
        runner.run.return_value = StageRunResult(text=json.dumps(model_res), parsed=model_res, cached=False)

        resolve_tag_groups(
            groups=[g_exact],
            proposed_mappings=proposed_exact,
            current_tags=[],
            stage_runner=runner,
            model_context_limit=65536,
            model_output_limit=32768,
        )

        # Real 32,769-byte prompt failure test
        p1_over = dict(p1, candidate_content=p1["candidate_content"] + filler + "x")
        proposed_over = [p1_over, p2]
        g_over = build_tag_resolution_groups(proposed_mappings=proposed_over, current_tags=[])[0]

        # 1. Formatter itself rejects 32,769-byte prompt
        with self.assertRaises(GroupResolutionError):
            format_group_resolution_prompt(group=g_over, proposed_mappings=proposed_over)

        # 2. The resolver retains exact proposed tags instead of emitting an
        # impossible request.
        runner.reset_mock()
        fallback = resolve_tag_groups(
            groups=[g_over],
            proposed_mappings=proposed_over,
            current_tags=[],
            stage_runner=runner,
            model_context_limit=65536,
            model_output_limit=32768,
        )
        runner.run.assert_not_called()
        self.assertTrue(fallback.cached)

    def test_21_comprehensive_reason_validation_boundary(self):
        # 4/1 reuse_existing boundary - exact valid 4-char string "abcd"
        validate_resolution_reason("abcd", decision="reuse_existing")
        validate_resolution_reason("reuse tag match x", decision="reuse_existing")
        with self.assertRaises(StructuralResponseError):
            validate_resolution_reason("abc", decision="reuse_existing")
        with self.assertRaises(StructuralResponseError):
            validate_resolution_reason("____", decision="reuse_existing")

        # 12/3 retain_proposed boundary
        validate_resolution_reason("retain tg a b", decision="retain_proposed")  # 13 chars, 4 tokens
        validate_resolution_reason("retain tag a", decision="retain_proposed")   # 12 chars, 3 tokens
        with self.assertRaises(StructuralResponseError):
            validate_resolution_reason("retain tg a", decision="retain_proposed") # 11 chars
        with self.assertRaises(StructuralResponseError):
            validate_resolution_reason("retain longg", decision="retain_proposed") # 12 chars, 2 tokens

        # Exact JSON-encoded 256-byte equality & 257-byte failure for BOTH decisions
        base_reuse = "reuse existing tag match because "
        x_reuse = 256 - len(json.dumps(base_reuse, ensure_ascii=False).encode("utf-8"))
        reason_reuse_256 = base_reuse + "x" * x_reuse
        self.assertEqual(len(json.dumps(reason_reuse_256, ensure_ascii=False).encode("utf-8")), 256)
        validate_resolution_reason(reason_reuse_256, decision="reuse_existing")

        with self.assertRaises(StructuralResponseError):
            validate_resolution_reason(reason_reuse_256 + "x", decision="reuse_existing")

        base_retain = "preserve proposed distinction aspect "
        x_retain = 256 - len(json.dumps(base_retain, ensure_ascii=False).encode("utf-8"))
        reason_retain_256 = base_retain + "x" * x_retain
        self.assertEqual(len(json.dumps(reason_retain_256, ensure_ascii=False).encode("utf-8")), 256)
        validate_resolution_reason(reason_retain_256, decision="retain_proposed")

        with self.assertRaises(StructuralResponseError):
            validate_resolution_reason(reason_retain_256 + "x", decision="retain_proposed")

        # Exact 6 approved denylist values raise StructuralResponseError
        for bad in ["different", "more_specific", "new_concept", "no_equivalent", "not_equivalent", "none"]:
            with self.assertRaises(StructuralResponseError):
                validate_resolution_reason(bad, decision="retain_proposed")

        # All ASCII C0/DEL and C1 control characters (0x00..0x1F, 0x7F, 0x80..0x9F) raise StructuralResponseError
        for code in list(range(0x00, 0x20)) + list(range(0x7F, 0xA0)):
            bad_ctrl = f"valid retain distinction {chr(code)}"
            with self.assertRaises(StructuralResponseError):
                validate_resolution_reason(bad_ctrl, decision="retain_proposed")

    def test_22_complete_protected_distinctions_model_partition_matrix(self):
        pairs = [
            ("constraint/no_dogs", "constraint/allows_dogs", "why", "no dogs allowed", "allows dogs on leash"), # negation
            ("quantity/two_dogs", "quantity/three_dogs", "extra", "owner has two dogs", "owner has three dogs"), # quantity
            ("activity/outdoor_hiking", "activity/indoor_hiking", "what", "hiking outdoors", "hiking indoors"), # condition
            ("entity/user_dog", "entity/friend_dog", "who", "dog belonging to user", "dog belonging to friend"), # owner
            ("person/parent", "person/child", "who", "parent relationship", "child relationship"), # relationship
            ("activity/mountain_hiking", "activity/trail_hiking", "what", "hiking on mountain trails", "hiking on flat trails"), # subtype
            ("activity/morning_run", "activity/evening_run", "when", "running in the morning", "running in the evening"), # time
            ("activity/exercise_run", "activity/commute_run", "why", "running for exercise", "running for commute"), # reason/purpose
            ("route/northbound_flight", "route/southbound_flight", "where", "flight heading north", "flight heading south"), # direction/order
            ("location/boston_office", "location/seattle_office", "where", "office in Boston", "office in Seattle"), # location
            ("result/success_build", "result/failure_build", "what", "successful build outcome", "failed build outcome"), # outcome
        ]

        from src.methods.tag_graph.ingestion.tag_grouping import TagResolutionGroup, compute_group_key

        for tag1, tag2, cat, content1, content2 in pairs:
            p = [
                {"candidate_id": "u1", "candidate_content": content1, "candidate_type": "fact", "category": cat, "tag": tag1},
                {"candidate_id": "u2", "candidate_content": content2, "candidate_type": "fact", "category": cat, "tag": tag2},
            ]
            g_proto = TagResolutionGroup(
                group_key="",
                candidate_ids=("u1", "u2"),
                proposed_tags=(tag1, tag2),
                existing_alternatives=(),
                deterministic_outcome=None,
            )
            g_key = compute_group_key(g_proto, p)
            g_valid = TagResolutionGroup(
                group_key=g_key,
                candidate_ids=("u1", "u2"),
                proposed_tags=(tag1, tag2),
                existing_alternatives=(),
                deterministic_outcome=None,
            )

            runner = MagicMock(spec=IngestionStageRunner)
            model_res = {
                "resolutions": [
                    {"candidate_ids": ["u1"], "decision": "retain_proposed", "reason": f"preserve distinction for {tag1}", "tag": tag1},
                    {"candidate_ids": ["u2"], "decision": "retain_proposed", "reason": f"preserve distinction for {tag2}", "tag": tag2},
                ]
            }
            runner.run.return_value = StageRunResult(text=json.dumps(model_res), parsed=model_res, cached=False)

            res = resolve_tag_groups(
                groups=[g_valid],
                proposed_mappings=p,
                current_tags=[],
                stage_runner=runner,
                model_context_limit=65536,
                model_output_limit=32768,
            )

            self.assertEqual(len(res.mappings), 2)
            self.assertEqual(res.mappings[0]["tag"], tag1)
            self.assertEqual(res.mappings[1]["tag"], tag2)

    def test_23_validator_rejection_no_partial_mutation(self):
        from src.methods.tag_graph.ingestion.errors import IngestionResponseError

        p = [
            {"candidate_id": "u1", "candidate_content": "calming studio pottery", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming_studio"},
            {"candidate_id": "u2", "candidate_content": "calming group pottery", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming_class"},
        ]
        groups = build_tag_resolution_groups(proposed_mappings=p, current_tags=[])
        orig_p_str = json.dumps(p)
        current_tags = ["activity/swimming"]
        orig_tags_str = json.dumps(current_tags)

        runner = MagicMock(spec=IngestionStageRunner)
        bad_model_res = {
            "resolutions": [
                {"candidate_ids": ["u1", "u2"], "decision": "invalid_decision", "reason": "some reason string", "tag": "activity/pottery_calming_studio"}
            ]
        }
        orig_bad_res_str = json.dumps(bad_model_res)

        def mock_run(**kwargs):
            validator = kwargs["validator"]
            validator(bad_model_res)
        runner.run.side_effect = mock_run

        with self.assertRaises((StructuralResponseError, IngestionResponseError, GroupResolutionError)):
            resolve_tag_groups(
                groups=groups,
                proposed_mappings=p,
                current_tags=current_tags,
                stage_runner=runner,
                model_context_limit=65536,
                model_output_limit=32768,
            )

        # Assert bad_model_res itself remains completely unchanged (unmutated)
        self.assertEqual(json.dumps(bad_model_res), orig_bad_res_str)
        # Assert caller inputs remain completely unchanged
        self.assertEqual(json.dumps(p), orig_p_str)
        self.assertEqual(json.dumps(current_tags), orig_tags_str)

        # Directly test that retired broad response {"mappings": [...]} is rejected without partial mutation
        broad_model_res = {
            "mappings": [
                {"candidate_ids": ["u1", "u2"], "tag": "activity/pottery_calming_studio"}
            ]
        }
        runner.run.side_effect = lambda **kwargs: kwargs["validator"](broad_model_res)
        with self.assertRaises((StructuralResponseError, IngestionResponseError, GroupResolutionError)):
            resolve_tag_groups(
                groups=groups,
                proposed_mappings=p,
                current_tags=current_tags,
                stage_runner=runner,
                model_context_limit=65536,
                model_output_limit=32768,
            )

        self.assertEqual(json.dumps(p), orig_p_str)
        self.assertEqual(json.dumps(current_tags), orig_tags_str)

    def test_24_exact_stage_runner_invocation_contract(self):
        from src.methods.tag_graph.ingestion.errors import IngestionInvariantError
        # Local group-construction failures are not retryable model responses.
        self.assertTrue(issubclass(GroupResolutionError, IngestionInvariantError))

        p = [
            {"candidate_id": "u1", "candidate_content": "calming studio pottery", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming_studio"},
            {"candidate_id": "u2", "candidate_content": "calming group pottery", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming_class"},
        ]
        groups = build_tag_resolution_groups(proposed_mappings=p, current_tags=[])
        runner = MagicMock(spec=IngestionStageRunner)

        # Type validation checks for limits
        with self.assertRaises(GroupResolutionError):
            resolve_tag_groups(
                groups=groups, proposed_mappings=p, current_tags=[], stage_runner=runner,
                model_context_limit=True, model_output_limit=32768
            )
        with self.assertRaises(GroupResolutionError):
            resolve_tag_groups(
                groups=groups, proposed_mappings=p, current_tags=[], stage_runner=runner,
                model_context_limit=65536, model_output_limit="32768"
            )
        with self.assertRaises(GroupResolutionError):
            resolve_tag_groups(
                groups=groups, proposed_mappings=p, current_tags=[], stage_runner=runner,
                model_context_limit=0, model_output_limit=32768
            )

        model_res = {
            "resolutions": [
                {"candidate_ids": ["u1"], "decision": "retain_proposed", "reason": "preserve studio pottery distinction", "tag": "activity/pottery_calming_studio"},
                {"candidate_ids": ["u2"], "decision": "retain_proposed", "reason": "preserve group pottery distinction", "tag": "activity/pottery_calming_class"},
            ]
        }
        runner.run.return_value = StageRunResult(text=json.dumps(model_res), parsed=model_res, cached=False)

        resolve_tag_groups(
            groups=groups,
            proposed_mappings=p,
            current_tags=[],
            stage_runner=runner,
            model_context_limit=65536,
            model_output_limit=32768,
        )

        runner.run.assert_called_once()
        kwargs = runner.run.call_args.kwargs
        self.assertEqual(kwargs["stage"], "pruning")
        self.assertEqual(kwargs["cache_stage"], "pruning_group")
        self.assertEqual(kwargs["request_label"], "pass_4_group_resolution_g1_of_1")
        self.assertEqual(kwargs["initial_temperature"], 0.0)
        expected_budget = calculate_group_output_budget(group=groups[0], proposed_mappings=p)
        self.assertEqual(kwargs["max_tokens"], expected_budget)
        self.assertEqual(kwargs["soft_final_validation"], False)
        self.assertIn("resolutions", kwargs["prompt"])
        self.assertEqual(kwargs["expected_keys"], "resolutions")
        self.assertTrue(kwargs["use_cache"])

    def test_25_ordinal_independent_group_identity(self):
        from src.methods.tag_graph.ingestion.tag_grouping import compute_group_key

        p_target = [
            {"candidate_id": "u2", "candidate_content": "pottery relaxing", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_relaxing"},
            {"candidate_id": "u3", "candidate_content": "pottery calming", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming"},
        ]

        p_batch1 = list(p_target)
        g1 = build_tag_resolution_groups(proposed_mappings=p_batch1, current_tags=[])[0]

        p_batch2 = [
            {"candidate_id": "u1", "candidate_content": "bus ride", "candidate_type": "fact", "category": "what", "tag": "vehicle/bus"},
        ] + list(p_target)
        g2 = build_tag_resolution_groups(proposed_mappings=p_batch2, current_tags=[])[1]

        # Key and prompt remain identical despite telemetry ordinal change (g1 of 1 vs g2 of 2)
        key1 = compute_group_key(g1, p_batch1)
        key2 = compute_group_key(g2, p_batch2)
        self.assertEqual(key1, key2)

        prompt1 = format_group_resolution_prompt(group=g1, proposed_mappings=p_batch1)
        prompt2 = format_group_resolution_prompt(group=g2, proposed_mappings=p_batch2)
        self.assertEqual(prompt1, prompt2)

        # Reversing candidate order changes semantic order and yields a DIFFERENT group key and prompt
        p_reversed = [
            {"candidate_id": "u3", "candidate_content": "pottery calming", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming"},
            {"candidate_id": "u2", "candidate_content": "pottery relaxing", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_relaxing"},
        ]
        g_rev = build_tag_resolution_groups(proposed_mappings=p_reversed, current_tags=[])[0]
        key_rev = compute_group_key(g_rev, p_reversed)
        prompt_rev = format_group_resolution_prompt(group=g_rev, proposed_mappings=p_reversed)

        self.assertNotEqual(key_rev, key1)
        self.assertNotEqual(prompt_rev, prompt1)

    def test_26_global_regrouping_and_current_tags_integration(self):
        from src.methods.tag_graph.ingestion.tag_grouping import (
            ExistingGroupAlternative,
            ProposedExistingMatch,
            TagResolutionGroup,
            compute_group_key,
        )
        p = [
            {"candidate_id": "u1", "candidate_content": "calming studio pottery", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming"},
            {"candidate_id": "u2", "candidate_content": "calming class pottery", "candidate_type": "fact", "category": "why", "tag": "activity/pottery_relaxing"},
            {"candidate_id": "u3", "candidate_content": "calming workshop pottery", "candidate_type": "fact", "category": "where", "tag": "activity/pottery_calming"},
        ]
        current_tags = ["activity/pottery_calming"]

        # Create two independent TagResolutionGroup objects:
        # g1 (ambiguous model group for u1 and u2)
        match1 = ProposedExistingMatch(proposed_tag="activity/pottery_calming", score=10000, reasons=("exact_match",))
        match2 = ProposedExistingMatch(proposed_tag="activity/pottery_relaxing", score=7500, reasons=("same_root", "family:relax", "token:pottery"))
        alt = ExistingGroupAlternative(tag="activity/pottery_calming", matches=(match1, match2))

        g1_raw = TagResolutionGroup(
            candidate_ids=("u1", "u2"),
            proposed_tags=("activity/pottery_calming", "activity/pottery_relaxing"),
            existing_alternatives=(alt,),
            deterministic_outcome=None,
            group_key="",
        )
        g1_key = compute_group_key(g1_raw, p)
        g1 = TagResolutionGroup(
            candidate_ids=("u1", "u2"),
            proposed_tags=("activity/pottery_calming", "activity/pottery_relaxing"),
            existing_alternatives=(alt,),
            deterministic_outcome=None,
            group_key=g1_key,
        )

        # g2 (deterministic exact_existing group for u3)
        match3 = ProposedExistingMatch(proposed_tag="activity/pottery_calming", score=10000, reasons=("exact_match",))
        alt3 = ExistingGroupAlternative(tag="activity/pottery_calming", matches=(match3,))
        g2_raw = TagResolutionGroup(
            candidate_ids=("u3",),
            proposed_tags=("activity/pottery_calming",),
            existing_alternatives=(alt3,),
            deterministic_outcome="exact_existing",
            group_key="",
        )
        g2_key = compute_group_key(g2_raw, p)
        g2 = TagResolutionGroup(
            candidate_ids=("u3",),
            proposed_tags=("activity/pottery_calming",),
            existing_alternatives=(alt3,),
            deterministic_outcome="exact_existing",
            group_key=g2_key,
        )
        groups = (g1, g2)

        runner = MagicMock(spec=IngestionStageRunner)
        # g1 model call returns Resolution Record selecting existing alternative activity/pottery_calming for u1 and u2
        model_res = {
            "resolutions": [
                {"candidate_ids": ["u1", "u2"], "decision": "reuse_existing", "reason": "both denote pottery calming aspect", "tag": "activity/pottery_calming"},
            ]
        }

        def mock_run(**kwargs):
            validator = kwargs["validator"]
            validated_res = validator(model_res)
            return StageRunResult(text=json.dumps(validated_res), parsed=validated_res, cached=False)

        runner.run.side_effect = mock_run

        res = resolve_tag_groups(
            groups=groups,
            proposed_mappings=p,
            current_tags=current_tags,
            stage_runner=runner,
            model_context_limit=65536,
            model_output_limit=32768,
        )

        # Global regrouping combines Resolution Record 1 (from g1 model call) and Resolution Record 2 (from g2 deterministic exact_existing)
        # into 1 final mapping for activity/pottery_calming with merged candidate IDs [u1, u2, u3], categories [what, why, where], and BOTH audit records!
        self.assertEqual(len(res.mappings), 1)
        self.assertEqual(res.mappings[0]["candidate_ids"], ["u1", "u2", "u3"])
        self.assertEqual(res.mappings[0]["categories"], ["what", "why", "where"])
        self.assertEqual(res.mappings[0]["tag"], "activity/pottery_calming")
        self.assertEqual(res.mappings[0]["decision"], "reuse")

        # Verify resolution_audit contains BOTH independent audit records
        audit_list = res.mappings[0]["resolution_audit"]
        self.assertEqual(len(audit_list), 2)
        self.assertEqual(audit_list[0]["candidate_ids"], ["u1", "u2"])
        self.assertTrue(audit_list[0]["model_checked"])
        self.assertEqual(audit_list[1]["candidate_ids"], ["u3"])
        self.assertFalse(audit_list[1]["model_checked"])

        # Metrics check with exact equations & invariants
        self.assertEqual(res.metrics["proposed"], 3)
        self.assertEqual(res.metrics["retained"], 3)
        self.assertEqual(res.metrics["discarded"], 0)
        self.assertEqual(res.metrics["resolution_groups"], 2)
        self.assertEqual(res.metrics["deterministic_groups"], 1)
        self.assertEqual(res.metrics["model_resolved_groups"], 1)
        self.assertEqual(res.metrics["final_tags"], 1)
        self.assertEqual(res.metrics["merged"], 2) # retained - final_tags = 3 - 1 = 2 > 0
        self.assertGreater(res.metrics["merged"], 0)

    def test_14_canonical_prompt_formatting(self):
        p = [
            {"candidate_id": "u1", "candidate_content": "calming studio pottery", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming"},
            {"candidate_id": "u2", "candidate_content": "calming class pottery", "candidate_type": "fact", "category": "why", "tag": "activity/pottery_relaxing"},
        ]
        group = build_tag_resolution_groups(proposed_mappings=p, current_tags=["activity/pottery_relaxing"])[0]
        prompt = format_group_resolution_prompt(group=group, proposed_mappings=p)

        expected_exact = (
            "You are a memory ontology reviewer resolving a group of semantically related proposed tags and candidate existing ontology paths.\n"
            "Your task is to partition the candidate IDs into one or more distinct semantic concepts.\n\n"
            f"### Group Key\n{group.group_key}\n\n"
            "### Grounded Candidates\n[\n  {\n"
            '    "candidate_content": "calming studio pottery",\n'
            '    "candidate_id": "u1",\n'
            '    "candidate_type": "fact",\n'
            '    "category": "what",\n'
            '    "tag": "activity/pottery_calming"\n  },\n  {\n'
            '    "candidate_content": "calming class pottery",\n'
            '    "candidate_id": "u2",\n'
            '    "candidate_type": "fact",\n'
            '    "category": "why",\n'
            '    "tag": "activity/pottery_relaxing"\n  }\n]\n\n'
            "### Proposed Tags\n[\n"
            '  "activity/pottery_calming",\n'
            '  "activity/pottery_relaxing"\n]\n\n'
            "### Existing Ontology Alternatives\n[\n  {\n"
            '    "matches": [\n      {\n'
            '        "proposed_tag": "activity/pottery_calming",\n'
            '        "reasons": [\n'
            '          "same_root",\n'
            '          "family:relax",\n'
            '          "token:pottery"\n        ],\n'
            '        "score": 7500\n      },\n      {\n'
            '        "proposed_tag": "activity/pottery_relaxing",\n'
            '        "reasons": [\n'
            '          "exact_match"\n        ],\n'
            '        "score": 10000\n      }\n    ],\n'
            '    "tag": "activity/pottery_relaxing"\n  }\n]\n\n'
            "### Rules\n"
            "1. Every candidate ID listed in Grounded Candidates MUST be assigned to EXACTLY ONE resolution object in the `resolutions` list.\n"
            "2. For each resolution object, choose the decision:\n"
            "   - `reuse_existing`: Use when the candidates match a supplied existing alternative path in Existing Ontology Alternatives that preserves their semantic meaning. `tag` MUST be set to one of the exact path strings in Existing Ontology Alternatives.\n"
            "   - `retain_proposed`: Use when the candidates represent a distinct semantic concept not covered by any supplied existing alternative. `tag` MUST be set to one of the proposed tags originating from a candidate inside THIS resolution object's candidate_ids partition.\n"
            "3. You MUST NOT invent, broaden, alter, or rename any tag path. Use ONLY supplied exact tag strings. A merged final tag must faithfully represent every candidate assigned to that resolution; a tag that is faithful for only some assigned candidates is not a valid merge. If no shared path is faithful, keep candidates separate whenever distinct supplied paths permit a valid separation. Never invent a replacement or perform a lossy merge. Pass 4 cannot repair an unresolvable closed set produced by Pass 3. When uncertain whether two candidates are equivalent, prefer separate partitions.\n"
            "4. You MUST NOT produce duplicate final `tag` paths across different resolution objects in the response.\n"
            "5. PRESERVE essential retrieval-relevant distinctions: negation, numeric quantity, condition/constraint, actor/recipient/relationship, direction/order, subtype/modifier, time/location, reason/purpose/outcome. Sharing the same subject or the same broad topic is not sufficient for equivalence -- e.g. \"The Name of the Wind\" and \"Tim thinks The Name of the Wind is great\" are related but not equivalent and must remain in separate partitions. Do not use this stage to repair a proposed tag's stylistic normalization; you can only select among the exact supplied paths, not improve one.\n"
            "6. Provide a specific, non-generic `reason` for each decision:\n"
            "   - `reuse_existing`: at least 4 characters and at least 1 word/token explaining why the existing path is an equivalent match.\n"
            "   - `retain_proposed`: at least 12 characters and at least 3 words/tokens explaining the specific distinction. Do NOT use generic terms like \"different\", \"more_specific\", \"new_concept\", \"no_equivalent\", \"not_equivalent\", or \"none\".\n\n"
            "### Response Format\n"
            "Respond ONLY with a single valid JSON object:\n"
            "{\n  \"resolutions\": [\n    {\n"
            '      "candidate_ids": ["u1", "u2"],\n'
            '      "decision": "reuse_existing",\n'
            '      "tag": "activity/pottery_relaxing",\n'
            '      "reason": "Both candidates describe pottery as calming or relaxing."\n'
            "    }\n  ]\n}\n"
        )
        self.assertEqual(prompt, expected_exact)

    def test_17_distinct_supplied_tag_partition(self):
        from src.methods.tag_graph.ingestion.group_resolution import calculate_group_output_budget
        p = [
            {"candidate_id": "u1", "candidate_content": "c1", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming"},
            {"candidate_id": "u2", "candidate_content": "c2", "candidate_type": "fact", "category": "why", "tag": "activity/pottery_relaxing"},
            {"candidate_id": "u3", "candidate_content": "c3", "candidate_type": "fact", "category": "where", "tag": "activity/pottery_calming"},
        ]
        current = ["activity/pottery_relaxing"]
        group = build_tag_resolution_groups(proposed_mappings=p, current_tags=current)[0]

        # 1. Independent union/overlap calculation check
        c_tags = set(group.proposed_tags)
        alt_tags = set(alt.tag for alt in group.existing_alternatives)
        distinct_supplied_tags = c_tags | alt_tags
        self.assertEqual(c_tags, {"activity/pottery_calming", "activity/pottery_relaxing"})
        self.assertEqual(alt_tags, {"activity/pottery_relaxing"})
        self.assertEqual(distinct_supplied_tags, {"activity/pottery_calming", "activity/pottery_relaxing"})

        # 2. Exact max_partitions calculation check: min(len(candidate_ids), len(distinct_supplied_tags))
        max_partitions = min(len(group.candidate_ids), len(distinct_supplied_tags))
        self.assertEqual(max_partitions, 2)

        # 3. Prove small-group output budget contains constructed maximum valid response with exact 256-byte JSON reasons
        calc_budget = calculate_group_output_budget(group=group, proposed_mappings=p)

        base_r1 = "preserve calming pottery aspect because "
        x1 = 256 - len(json.dumps(base_r1, ensure_ascii=False).encode("utf-8"))
        max_reason_1 = base_r1 + "x" * x1
        self.assertEqual(len(json.dumps(max_reason_1, ensure_ascii=False).encode("utf-8")), 256)

        base_r2 = "reuse relaxing pottery aspect because "
        x2 = 256 - len(json.dumps(base_r2, ensure_ascii=False).encode("utf-8"))
        max_reason_2 = base_r2 + "x" * x2
        self.assertEqual(len(json.dumps(max_reason_2, ensure_ascii=False).encode("utf-8")), 256)

        max_valid_response = {
            "resolutions": [
                {"candidate_ids": ["u1", "u3"], "decision": "retain_proposed", "reason": max_reason_1, "tag": "activity/pottery_calming"},
                {"candidate_ids": ["u2"], "decision": "reuse_existing", "reason": max_reason_2, "tag": "activity/pottery_relaxing"},
            ]
        }
        max_json_bytes = len(json.dumps(max_valid_response, ensure_ascii=False).encode("utf-8"))
        self.assertLessEqual(max_json_bytes + 512, calc_budget)

        val_res = validate_group_resolution_response(max_valid_response, group=group, proposed_mappings=p)
        self.assertEqual(len(val_res["resolutions"]), 2)

    def test_27_full_validator_rejection_boundaries(self):
        p = [
            {"candidate_id": "u1", "candidate_content": "c1", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming"},
            {"candidate_id": "u2", "candidate_content": "c2", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_relaxing"},
        ]
        group = build_tag_resolution_groups(proposed_mappings=p, current_tags=[])[0]

        # Missing 'resolutions' key
        with self.assertRaises(StructuralResponseError):
            validate_group_resolution_response({}, group=group, proposed_mappings=p)

        # Extra top-level key
        with self.assertRaises(StructuralResponseError):
            validate_group_resolution_response({"resolutions": [], "extra_key": 123}, group=group, proposed_mappings=p)

        # Extra item key inside resolution object
        with self.assertRaises(StructuralResponseError):
            validate_group_resolution_response(
                {
                    "resolutions": [
                        {
                            "candidate_ids": ["u1", "u2"],
                            "decision": "retain_proposed",
                            "reason": "valid reason string",
                            "tag": "activity/pottery_calming",
                            "extra_item_key": True,
                        }
                    ]
                },
                group=group,
                proposed_mappings=p,
            )

        # Resolutions not a list
        with self.assertRaises(StructuralResponseError):
            validate_group_resolution_response({"resolutions": "not_a_list"}, group=group, proposed_mappings=p)

        # Non-string ID inside candidate_ids list
        with self.assertRaises(StructuralResponseError):
            validate_group_resolution_response(
                {"resolutions": [{"candidate_ids": ["u1", 123], "decision": "retain_proposed", "reason": "valid reason string", "tag": "activity/pottery_calming"}]},
                group=group,
                proposed_mappings=p,
            )

        # Candidate ID not in group
        with self.assertRaises(StructuralResponseError):
            validate_group_resolution_response(
                {"resolutions": [{"candidate_ids": ["unknown_u99"], "decision": "retain_proposed", "reason": "valid reason string", "tag": "activity/pottery_calming"}]},
                group=group,
                proposed_mappings=p,
            )

        # Duplicate candidate ID within partition
        with self.assertRaises(StructuralResponseError):
            validate_group_resolution_response(
                {"resolutions": [{"candidate_ids": ["u1", "u1"], "decision": "retain_proposed", "reason": "valid reason string", "tag": "activity/pottery_calming"}]},
                group=group,
                proposed_mappings=p,
            )

        # Scalar candidate_ids
        with self.assertRaises(StructuralResponseError):
            validate_group_resolution_response(
                {"resolutions": [{"candidate_ids": "u1", "decision": "retain_proposed", "reason": "valid reason string", "tag": "activity/pottery_calming"}]},
                group=group,
                proposed_mappings=p,
            )

        # Empty candidate_ids
        with self.assertRaises(StructuralResponseError):
            validate_group_resolution_response(
                {"resolutions": [{"candidate_ids": [], "decision": "retain_proposed", "reason": "valid reason string", "tag": "activity/pottery_calming"}]},
                group=group,
                proposed_mappings=p,
            )

        # Item key error (missing 'reason')
        with self.assertRaises(StructuralResponseError):
            validate_group_resolution_response(
                {"resolutions": [{"candidate_ids": ["u1"], "decision": "retain_proposed", "tag": "activity/pottery_calming"}]},
                group=group,
                proposed_mappings=p,
            )

        # Grounded candidate ordering mismatch
        with self.assertRaises(StructuralResponseError):
            validate_group_resolution_response(
                {"resolutions": [{"candidate_ids": ["u2", "u1"], "decision": "retain_proposed", "reason": "valid reason string", "tag": "activity/pottery_calming"}]},
                group=group,
                proposed_mappings=p,
            )

        # Incomplete candidate coverage (omits u2)
        with self.assertRaises(StructuralResponseError):
            validate_group_resolution_response(
                {"resolutions": [{"candidate_ids": ["u1"], "decision": "retain_proposed", "reason": "valid reason string", "tag": "activity/pottery_calming"}]},
                group=group,
                proposed_mappings=p,
            )

        # reuse_existing selecting a proposed/non-existing path (not in existing_alternatives)
        with self.assertRaises(StructuralResponseError):
            validate_group_resolution_response(
                {"resolutions": [{"candidate_ids": ["u1", "u2"], "decision": "reuse_existing", "reason": "valid reason string", "tag": "activity/pottery_calming"}]},
                group=group,
                proposed_mappings=p,
            )

        # Retain-proposed tag originating outside partition: u1 partition retaining u2's proposed tag
        with self.assertRaises(StructuralResponseError):
            validate_group_resolution_response(
                {
                    "resolutions": [
                        {"candidate_ids": ["u1"], "decision": "retain_proposed", "reason": "valid reason string 1", "tag": "activity/pottery_relaxing"}, # u2's tag!
                        {"candidate_ids": ["u2"], "decision": "retain_proposed", "reason": "valid reason string 2", "tag": "activity/pottery_calming"},
                    ]
                },
                group=group,
                proposed_mappings=p,
            )

        # Retain-proposed tag unproposed anywhere
        with self.assertRaises(StructuralResponseError):
            validate_group_resolution_response(
                {"resolutions": [{"candidate_ids": ["u1", "u2"], "decision": "retain_proposed", "reason": "valid reason string", "tag": "activity/pottery_unproposed"}]},
                group=group,
                proposed_mappings=p,
            )

        # Duplicate final tag across partitions (where earlier provenance checks pass)
        group_with_alt = build_tag_resolution_groups(proposed_mappings=p, current_tags=["activity/pottery_calming"])[0]
        with self.assertRaises(StructuralResponseError):
            validate_group_resolution_response(
                {
                    "resolutions": [
                        {"candidate_ids": ["u1"], "decision": "retain_proposed", "reason": "valid reason string 1", "tag": "activity/pottery_calming"}, # retains proposed
                        {"candidate_ids": ["u2"], "decision": "reuse_existing", "reason": "valid reason string 2", "tag": "activity/pottery_calming"}, # reuses existing
                    ]
                },
                group=group_with_alt,
                proposed_mappings=p,
            )

    def test_28_capability_limit_type_and_value_boundaries(self):
        p = [{"candidate_id": "u1", "candidate_content": "c1", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming"}]
        groups = build_tag_resolution_groups(proposed_mappings=p, current_tags=[])
        runner = MagicMock(spec=IngestionStageRunner)

        invalid_limits = [0, -1, True, False, "65536", 65536.0]
        for inv in invalid_limits:
            with self.assertRaises(GroupResolutionError):
                resolve_tag_groups(groups=groups, proposed_mappings=p, current_tags=[], stage_runner=runner, model_context_limit=inv, model_output_limit=32768)
            with self.assertRaises(GroupResolutionError):
                resolve_tag_groups(groups=groups, proposed_mappings=p, current_tags=[], stage_runner=runner, model_context_limit=65536, model_output_limit=inv)

    def test_29_exact_keyword_only_api_and_dataclass_contract(self):
        import inspect
        from dataclasses import fields
        from src.methods.tag_graph.ingestion.group_resolution import GroupResolutionResult, resolve_tag_groups

        sig = inspect.signature(resolve_tag_groups)
        ordered_params = list(sig.parameters.keys())
        expected_params = ["groups", "proposed_mappings", "current_tags", "stage_runner", "model_context_limit", "model_output_limit", "context_log"]
        self.assertEqual(ordered_params, expected_params)

        for p_name in expected_params:
            self.assertEqual(sig.parameters[p_name].kind, inspect.Parameter.KEYWORD_ONLY)

        self.assertEqual(sig.parameters["model_context_limit"].default, inspect.Parameter.empty)
        self.assertEqual(sig.parameters["model_output_limit"].default, inspect.Parameter.empty)
        self.assertEqual(sig.parameters["context_log"].default, "")
        self.assertEqual(sig.return_annotation, "GroupResolutionResult")

        # Dataclass fields inspect
        field_names = [f.name for f in fields(GroupResolutionResult)]
        self.assertEqual(field_names, ["mappings", "metrics", "cached"])

        # Prove frozen behavior by assigning an existing field
        res = GroupResolutionResult(mappings=[], metrics={}, cached=True)
        with self.assertRaises(Exception):
            res.cached = False

        p = [{"candidate_id": "u1", "candidate_content": "c1", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming"}]
        groups = build_tag_resolution_groups(proposed_mappings=p, current_tags=[])
        runner = MagicMock(spec=IngestionStageRunner)
        with self.assertRaises(TypeError):
            resolve_tag_groups(groups, p, [], runner, 65536, 32768)

    def test_30_retry_and_cache_semantic_count_once(self):
        from src.methods.tag_graph.ingestion.tag_grouping import ExistingGroupAlternative, ProposedExistingMatch, TagResolutionGroup, compute_group_key
        p = [
            {"candidate_id": "u1", "candidate_content": "c1", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming"},
            {"candidate_id": "u2", "candidate_content": "c2", "candidate_type": "fact", "category": "why", "tag": "activity/pottery_relaxing"},
            {"candidate_id": "u3", "candidate_content": "c3", "candidate_type": "fact", "category": "where", "tag": "activity/swimming_pool_lap"},
            {"candidate_id": "u4", "candidate_content": "c4", "candidate_type": "fact", "category": "when", "tag": "activity/swimming_pool_open"},
        ]
        # Construct 2 ambiguous model groups g1 (u1, u2) and g2 (u3, u4)
        m1 = ProposedExistingMatch(proposed_tag="activity/pottery_calming", score=10000, reasons=("exact_match",))
        alt1 = ExistingGroupAlternative(tag="activity/pottery_calming", matches=(m1,))
        g1_raw = TagResolutionGroup(candidate_ids=("u1", "u2"), proposed_tags=("activity/pottery_calming", "activity/pottery_relaxing"), existing_alternatives=(alt1,), deterministic_outcome=None, group_key="")
        g1 = TagResolutionGroup(candidate_ids=("u1", "u2"), proposed_tags=("activity/pottery_calming", "activity/pottery_relaxing"), existing_alternatives=(alt1,), deterministic_outcome=None, group_key=compute_group_key(g1_raw, p))

        m2 = ProposedExistingMatch(proposed_tag="activity/swimming_pool_lap", score=10000, reasons=("exact_match",))
        alt2 = ExistingGroupAlternative(tag="activity/swimming_pool_lap", matches=(m2,))
        g2_raw = TagResolutionGroup(candidate_ids=("u3", "u4"), proposed_tags=("activity/swimming_pool_lap", "activity/swimming_pool_open"), existing_alternatives=(alt2,), deterministic_outcome=None, group_key="")
        g2 = TagResolutionGroup(candidate_ids=("u3", "u4"), proposed_tags=("activity/swimming_pool_lap", "activity/swimming_pool_open"), existing_alternatives=(alt2,), deterministic_outcome=None, group_key=compute_group_key(g2_raw, p))

        groups = (g1, g2)
        model_res1 = {"resolutions": [{"candidate_ids": ["u1", "u2"], "decision": "retain_proposed", "reason": "valid reason string 1", "tag": "activity/pottery_calming"}]}
        model_res2 = {"resolutions": [{"candidate_ids": ["u3", "u4"], "decision": "retain_proposed", "reason": "valid reason string 2", "tag": "activity/swimming_pool_lap"}]}

        # Complete Cache Truth Table for 2 groups:
        # 1. cached / cached -> res.cached == True
        r1 = MagicMock(spec=IngestionStageRunner)
        r1.run.side_effect = [
            StageRunResult(text=json.dumps(model_res1), parsed=model_res1, cached=True),
            StageRunResult(text=json.dumps(model_res2), parsed=model_res2, cached=True),
        ]
        res1 = resolve_tag_groups(groups=groups, proposed_mappings=p, current_tags=[], stage_runner=r1, model_context_limit=65536, model_output_limit=32768)
        self.assertTrue(res1.cached)
        self.assertEqual(res1.metrics["proposed"], 4)

        # 2. cached / live -> res.cached == False
        r2 = MagicMock(spec=IngestionStageRunner)
        r2.run.side_effect = [
            StageRunResult(text=json.dumps(model_res1), parsed=model_res1, cached=True),
            StageRunResult(text=json.dumps(model_res2), parsed=model_res2, cached=False),
        ]
        res2 = resolve_tag_groups(groups=groups, proposed_mappings=p, current_tags=[], stage_runner=r2, model_context_limit=65536, model_output_limit=32768)
        self.assertFalse(res2.cached)
        self.assertEqual(res2.metrics["proposed"], 4)

        # 3. live / cached -> res.cached == False
        r3 = MagicMock(spec=IngestionStageRunner)
        r3.run.side_effect = [
            StageRunResult(text=json.dumps(model_res1), parsed=model_res1, cached=False),
            StageRunResult(text=json.dumps(model_res2), parsed=model_res2, cached=True),
        ]
        res3 = resolve_tag_groups(groups=groups, proposed_mappings=p, current_tags=[], stage_runner=r3, model_context_limit=65536, model_output_limit=32768)
        self.assertFalse(res3.cached)
        self.assertEqual(res3.metrics["proposed"], 4)

        # 4. live / live -> res.cached == False, metrics counted ONCE across retries
        r4_live = MagicMock(spec=IngestionStageRunner)
        r4_live.run.side_effect = [
            Exception("Transient provider network error"),
            StageRunResult(text=json.dumps(model_res1), parsed=model_res1, cached=False),
            StageRunResult(text=json.dumps(model_res2), parsed=model_res2, cached=False),
        ]

        def retry_runner(**kwargs):
            try:
                return r4_live.run(**kwargs)
            except Exception:
                return r4_live.run(**kwargs)

        r4 = MagicMock(spec=IngestionStageRunner)
        r4.run.side_effect = retry_runner

        res4 = resolve_tag_groups(groups=groups, proposed_mappings=p, current_tags=[], stage_runner=r4, model_context_limit=65536, model_output_limit=32768)
        self.assertFalse(res4.cached)
        self.assertEqual(r4_live.run.call_count, 3) # 1 retry + 2 group calls
        self.assertEqual(res4.metrics["proposed"], 4)
        self.assertEqual(res4.metrics["retained"], 4)
        self.assertEqual(res4.metrics["model_resolved_groups"], 2)

    def test_31_protected_distinctions_matrix(self):
        from src.methods.tag_graph.ingestion.group_resolution import validate_group_resolution_response
        normative_distinctions = [
            ("Negation", "constraint/no_dogs", "constraint/allows_dogs"),
            ("Numeric Quantity", "quantity/two_dogs", "quantity/three_dogs"),
            ("Condition/Constraint", "activity/summer_hiking", "activity/winter_hiking"),
            ("Participant (Actor/Recipient)", "person/parent", "person/child"),
            ("Relationship", "entity/user_dog", "entity/friend_dog"),
            ("Direction/Order", "direction/inbound_flight", "direction/outbound_flight"),
            ("Subtype/Modifier", "activity/mountain_hiking", "activity/trail_hiking"),
            ("Time", "temporal/morning_run", "temporal/evening_run"),
            ("Location", "location/park_run", "location/gym_run"),
            ("Reason", "reason/exercise_run", "reason/recreation_run"),
            ("Purpose", "purpose/commute_run", "purpose/racing_run"),
            ("Outcome", "outcome/successful_project", "outcome/failed_project"),
        ]
        self.assertEqual(len(normative_distinctions), 12)

        for category_label, tag1, tag2 in normative_distinctions:
            p = [
                {"candidate_id": "u1", "candidate_content": f"Content for {tag1}", "candidate_type": "fact", "category": "what", "tag": tag1},
                {"candidate_id": "u2", "candidate_content": f"Content for {tag2}", "candidate_type": "fact", "category": "what", "tag": tag2},
            ]
            groups = build_tag_resolution_groups(proposed_mappings=p, current_tags=[])
            if len(groups) == 1:
                self.assertIsNone(groups[0].deterministic_outcome, f"Group for {category_label} should be ambiguous")
                model_res = {
                    "resolutions": [
                        {"candidate_ids": ["u1"], "decision": "retain_proposed", "reason": f"preserve distinct {category_label} concept 1", "tag": tag1},
                        {"candidate_ids": ["u2"], "decision": "retain_proposed", "reason": f"preserve distinct {category_label} concept 2", "tag": tag2},
                    ]
                }
                val = validate_group_resolution_response(model_res, group=groups[0], proposed_mappings=p)
                self.assertEqual(len(val["resolutions"]), 2, f"Failed for {category_label}")
            else:
                self.assertEqual(len(groups), 2, f"Failed for {category_label}")

    def test_32_broad_response_object_immutability(self):
        import copy
        broad_res = {"mappings": [{"candidate_ids": ["u1"], "tag": "activity/pottery"}]}
        broad_copy = copy.deepcopy(broad_res)

        p = [
            {"candidate_id": "u1", "candidate_content": "c1", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming"},
            {"candidate_id": "u2", "candidate_content": "c2", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_relaxing"},
        ]
        groups = build_tag_resolution_groups(proposed_mappings=p, current_tags=[])
        self.assertIsNone(groups[0].deterministic_outcome)

        runner = MagicMock(spec=IngestionStageRunner)
        runner.run.side_effect = lambda **kwargs: StageRunResult(
            text=json.dumps(kwargs["validator"](broad_res)),
            parsed=kwargs["validator"](broad_res),
            cached=False,
        )

        with self.assertRaises(StructuralResponseError):
            resolve_tag_groups(groups=groups, proposed_mappings=p, current_tags=[], stage_runner=runner, model_context_limit=65536, model_output_limit=32768)

        self.assertEqual(broad_res, broad_copy)

    def test_33_empty_result_metrics(self):
        runner = MagicMock(spec=IngestionStageRunner)
        res = resolve_tag_groups(groups=[], proposed_mappings=[], current_tags=[], stage_runner=runner, model_context_limit=65536, model_output_limit=32768)
        self.assertTrue(res.cached)
        self.assertEqual(res.mappings, [])
        self.assertEqual(res.metrics, {})

    def test_34_broad_pass4_retirement_search(self):
        import os, re
        # Dynamically assembled retired symbol terms so that this test file does not match itself
        retired_symbols = [
            "".join(["PRU", "NING_", "PROMPT"]),
            "".join(["PRU", "NING_", "ONTOLOGY_", "CANDIDATE_", "LIMIT"]),
            "".join(["PRU", "NING_", "CHILDREN_", "PER_", "PARENT"]),
            "".join(["sel", "ect_", "pruning_", "ontology"]),
            "".join(["fil", "ter_", "ontology_", "for_", "pruning"]),
            "".join(["for", "mat_", "pruning_", "prompt"]),
            "".join(["val", "idate_", "pruning_", "response_", "generator"]),
            "".join(["pas", "s4_", "decisions"]),
            "".join(["pas", "s_4_", "pruning"]),
            "".join(["FOUR_", "PASS_", "PROMPT_", "HASHES_", "BEFORE_", "SHORT_", "PRUNING_", "PROMPT"]),
            "".join(["COL", "LISION_", "PROMPT"]),
            "".join(["col", "lision_", "guard"]),
            "".join(["pru", "ning_", "collision"]),
            "".join(["pru", "ning_", "max_", "tokens"]),
            "".join(["com", "pared_", "existing_", "tags"]),
        ]
        self.assertEqual(len(retired_symbols), 15)

        matches = []
        for symbol in retired_symbols:
            pattern = re.compile(r"\b" + re.escape(symbol) + r"\b")
            for root_dir in ["src", "tests"]:
                for dirpath, _, filenames in os.walk(root_dir):
                    for fname in filenames:
                        if fname.endswith(".py") or fname.endswith(".json"):
                            filepath = os.path.join(dirpath, fname)
                            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                                content = f.read()
                                if pattern.search(content):
                                    matches.append((symbol, filepath))

        self.assertEqual(matches, [])

    def test_35_migrated_safety_assertions(self):
        from src.methods.tag_graph.ingestion.group_resolution import (
            GENERIC_RESOLUTION_REASON_DENYLIST,
            validate_group_resolution_response,
        )
        self.assertEqual(len(GENERIC_RESOLUTION_REASON_DENYLIST), 6)
        self.assertEqual(GENERIC_RESOLUTION_REASON_DENYLIST, {"different", "more_specific", "new_concept", "no_equivalent", "not_equivalent", "none"})

        p = [{"candidate_id": "u1", "candidate_content": "c1", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming"}]
        g = build_tag_resolution_groups(proposed_mappings=p, current_tags=[])[0]
        with self.assertRaises(StructuralResponseError):
            validate_group_resolution_response({"resolutions": []}, group=g, proposed_mappings=p)

        from src.methods.tag_graph.ingestion.canonical_reuse import compare_canonical_tag_pair
        m1 = compare_canonical_tag_pair("activity/pottery_calming", "activity/pottery_relaxing")
        m2 = compare_canonical_tag_pair("activity/pottery_relaxing", "activity/pottery_calming")
        self.assertIsNotNone(m1)
        self.assertIsNotNone(m2)
        self.assertEqual(m1.score, m2.score)

        from src.methods.tag_graph.preference import is_preference_tag
        self.assertTrue(is_preference_tag("preference/likes_pottery"))

        m_neg = compare_canonical_tag_pair("constraint/no_dogs", "constraint/allows_dogs")
        self.assertTrue(m_neg is None or m_neg.score < 6000)

        runner = MagicMock(spec=IngestionStageRunner)
        res = resolve_tag_groups(groups=[], proposed_mappings=[], current_tags=[], stage_runner=runner, model_context_limit=65536, model_output_limit=32768)
        self.assertTrue(res.cached)

        from src.llm.dummy import DummyLLMClient
        dummy = DummyLLMClient()
        self.assertIsNotNone(dummy)

    def test_36_cache_idempotent_response_validation(self):
        import copy
        from src.methods.tag_graph.ingestion.group_resolution import validate_group_resolution_response

        p = [
            {"candidate_id": "u1", "candidate_content": "c1", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming"},
            {"candidate_id": "u2", "candidate_content": "c2", "candidate_type": "fact", "category": "why", "tag": "activity/pottery_relaxing"},
        ]
        current = ["activity/pottery_relaxing"]
        group = build_tag_resolution_groups(proposed_mappings=p, current_tags=current)[0]

        raw_response = {
            "resolutions": [
                {"candidate_ids": ["u1"], "decision": "retain_proposed", "reason": "preserve calming pottery aspect", "tag": "activity/pottery_calming"},
                {"candidate_ids": ["u2"], "decision": "reuse_existing", "reason": "reuse relaxing pottery aspect", "tag": "activity/pottery_relaxing"},
            ]
        }

        # 1. Validate a successful group-resolution response
        val1 = validate_group_resolution_response(raw_response, group=group, proposed_mappings=p)
        val1_copy = copy.deepcopy(val1)

        # 2. Validate that normalized response again
        val2 = validate_group_resolution_response(val1, group=group, proposed_mappings=p)

        # 3. Assert identical structure and values after both validations
        self.assertEqual(val1, val1_copy)
        self.assertEqual(val1, val2)


if __name__ == "__main__":
    unittest.main()
