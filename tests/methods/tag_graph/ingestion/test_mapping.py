import unittest
import json
from pathlib import Path
from typing import Dict, Any, List
from unittest.mock import patch, MagicMock

from src.methods.tag_graph.ingestion.mapping import (
    map_concepts,
    enrich_mappings,
    MappingStageResult,
    MAPPING_BATCH_MAX_TOKENS,
    MAPPING_BATCH_SIZE,
)
from src.methods.tag_graph.ingestion.stage_runner import IngestionStageRunner, StageRunResult
from src.methods.tag_graph.ingestion.circuit_breaker import StructuralFailureTracker
from src.methods.tag_graph.ingestion.errors import IngestionResponseError
from tests.methods.tag_graph.ingestion.test_helpers import ScriptedLLMClient
from tests.methods.tag_graph.ingestion.test_stage_runner import FakeCache, FakeArtifactWriter

class FakeRunner:
    def __init__(self, text: str, cached: bool = False, is_fatal: bool = False):
        self.text = text
        self.cached = cached
        self.is_fatal = is_fatal
        self.calls = []

    def run(self, **kwargs) -> StageRunResult:
        self.calls.append(kwargs)
        return StageRunResult(text=self.text, parsed={}, cached=self.cached)


class SequencedFakeRunner:
    def __init__(self, responses, cached):
        self.responses = responses
        self.cached = cached
        self.calls = []

    def run(self, **kwargs) -> StageRunResult:
        index = len(self.calls)
        self.calls.append(kwargs)
        return StageRunResult(
            text=self.responses[index],
            parsed={},
            cached=self.cached[index],
        )


class TestMapping(unittest.TestCase):
    def test_successful_mapping(self):
        candidates = [{"id": "u1", "type": "fact", "category": "what", "content": "swimming", "evidence": "I like swimming"}]
        runner = FakeRunner('{"mappings": [{"candidate_id": "u1", "category": "what", "tag": "activity/swimming"}]}')

        res = map_concepts(
            runner=runner,
            candidates=candidates,
            current_tags=["activity/swimming"],
            user_text="I like swimming",
            assistant_text=""
        )

        self.assertEqual(len(res.mappings), 1)
        self.assertEqual(res.mappings[0]["candidate_id"], "u1")
        self.assertEqual(res.mappings[0]["category"], "what")
        self.assertEqual(res.mappings[0]["tag"], "activity/swimming")
        self.assertFalse(res.cached)
        self.assertEqual(runner.calls[0]["stage"], "mappings")
        self.assertEqual(
            runner.calls[0]["request_label"],
            "pass_3_mapping_batch_1_of_1",
        )
        self.assertEqual(runner.calls[0]["expected_keys"], "mappings")

    def test_category_normalization(self):
        candidates = [{"id": "u1", "type": "fact", "category": "what", "content": "swimming", "evidence": "I like swimming"}]
        runner = FakeRunner('{"mappings": [{"candidate_id": "u1", "category": " WHAT  ", "tag": "activity/swimming"}]}')

        res = map_concepts(
            runner=runner,
            candidates=candidates,
            current_tags=["activity/swimming"],
            user_text="I like swimming",
            assistant_text=""
        )
        self.assertEqual(res.mappings[0]["category"], "what")

    def test_category_fallback_to_extra(self):
        candidates = [{"id": "u1", "type": "fact", "category": "what", "content": "swimming", "evidence": "I like swimming"}]
        runner = FakeRunner('{"mappings": [{"candidate_id": "u1", "category": "unknown_category", "tag": "activity/swimming"}]}')

        from src.methods.tag_graph.ingestion.errors import StructuralResponseError
        with self.assertRaises(StructuralResponseError):
            map_concepts(
                runner=runner,
                candidates=candidates,
                current_tags=["activity/swimming"],
                user_text="I like swimming",
                assistant_text=""
            )

    def test_enrich_mappings(self):
        candidates = [
            {"id": "u1", "type": "fact", "category": "what", "content": "swimming", "evidence": "I like swimming"},
            {"id": "a1", "type": "preference", "category": "what", "content": "running", "evidence": "He likes running"}
        ]
        mappings = [
            {"candidate_id": "u1", "category": "what", "tag": "activity/swimming"},
            {"candidate_id": "a1", "category": "what", "tag": "activity/running"},
            {"candidate_id": "nonexistent", "category": "what", "tag": "activity/flying"}
        ]

        enriched = enrich_mappings(mappings, candidates)
        self.assertEqual(len(enriched), 2)

        self.assertEqual(enriched[0]["candidate_id"], "u1")
        self.assertEqual(enriched[0]["candidate_content"], "swimming")
        self.assertEqual(enriched[0]["candidate_type"], "fact")
        self.assertEqual(enriched[0]["category"], "what")
        self.assertEqual(enriched[0]["tag"], "activity/swimming")

        self.assertEqual(enriched[1]["candidate_id"], "a1")
        self.assertEqual(enriched[1]["candidate_content"], "running")
        self.assertEqual(enriched[1]["candidate_type"], "preference")
        self.assertEqual(enriched[1]["category"], "what")
        self.assertEqual(enriched[1]["tag"], "activity/running")

    def test_enrich_mappings_does_not_mutate_candidate_type(self):
        candidates = [
            {
                "id": "u1",
                "type": "fact",
                "category": "what",
                "content": "likes running",
                "evidence": "I like running",
            }
        ]
        mappings = [
            {
                "candidate_id": "u1",
                "category": "what",
                "tag": "running",
                "is_preference": True,
            }
        ]

        enriched = enrich_mappings(mappings, candidates)

        self.assertEqual(enriched[0]["candidate_type"], "fact")
        self.assertNotIn("is_preference", enriched[0])
        self.assertEqual(enriched[0]["tag"], "running")


    def test_empty_candidates_skip(self):
        runner = FakeRunner('{"mappings": []}')
        res = map_concepts(
            runner=runner,
            candidates=[],
            current_tags=[],
            user_text="",
            assistant_text=""
        )
        self.assertEqual(res.mappings, [])
        self.assertTrue(res.cached)
        self.assertEqual(len(runner.calls), 0)

    def test_large_candidate_set_is_mapped_in_ordered_batches(self):
        candidates = [
            {
                "id": f"u{index}",
                "type": "fact",
                "category": "what",
                "content": f"concept {index}",
                "evidence": f"concept {index}",
            }
            for index in range(1, 18)
        ]
        batches = [
            candidates[:MAPPING_BATCH_SIZE],
            candidates[MAPPING_BATCH_SIZE:2 * MAPPING_BATCH_SIZE],
            candidates[2 * MAPPING_BATCH_SIZE:],
        ]
        responses = []
        for batch in batches:
            mappings = [
                {
                    "candidate_id": candidate["id"],
                    "category": "what",
                    "tag": f"concept/{candidate['id']}",
                }
                for candidate in batch
            ]
            responses.append(json.dumps({
                "mappings": mappings,
                "_metrics": {
                    "proposed": len(batch),
                    "retained": len(batch),
                    "discarded": 0,
                    "expected_candidates": len(batch),
                    "lost_candidates": 0,
                    "lost_candidate_ids": [],
                },
            }))

        runner = SequencedFakeRunner(
            responses,
            cached=[True, False, True],
        )
        result = map_concepts(
            runner=runner,
            candidates=candidates,
            current_tags=[],
            user_text="",
            assistant_text="",
        )

        self.assertEqual(len(runner.calls), 3)
        self.assertEqual(
            [mapping["candidate_id"] for mapping in result.mappings],
            [candidate["id"] for candidate in candidates],
        )
        self.assertFalse(result.cached)
        self.assertEqual(result.metrics["proposed"], 17)
        self.assertEqual(result.metrics["retained"], 17)
        self.assertEqual(result.metrics["expected_candidates"], 17)
        for call in runner.calls:
            self.assertEqual(
                call["max_tokens"],
                MAPPING_BATCH_MAX_TOKENS,
            )

        self.assertEqual(
            [call["request_label"] for call in runner.calls],
            [
                "pass_3_mapping_batch_1_of_3",
                "pass_3_mapping_batch_2_of_3",
                "pass_3_mapping_batch_3_of_3",
            ],
        )

        self.assertIn('"id": "u8"', runner.calls[0]["prompt"])
        self.assertNotIn('"id": "u9"', runner.calls[0]["prompt"])
        self.assertIn('"id": "u9"', runner.calls[1]["prompt"])
        self.assertNotIn('"id": "u17"', runner.calls[1]["prompt"])
        self.assertIn('"id": "u17"', runner.calls[2]["prompt"])

    def test_phase3_root_normalization_metric_aggregation_across_batches(self):
        class ValidatorFakeRunner:
            def __init__(self, responses, cached):
                self.responses = responses
                self.cached = cached
                self.calls = []

            def run(self, **kwargs) -> StageRunResult:
                index = len(self.calls)
                self.calls.append(kwargs)
                data = json.loads(self.responses[index])
                validator = kwargs.get("validator")
                if validator:
                    validator(data, soft=False)
                text = json.dumps(data, ensure_ascii=False)
                return StageRunResult(text=text, parsed=data, cached=self.cached[index])

        candidates = [
            {
                "id": f"u{i}",
                "type": "fact",
                "category": "when",
                "content": f"time item {i}",
                "evidence": f"time item {i}",
            }
            for i in range(1, 10)  # 9 candidates -> 2 batches (8 + 1)
        ]

        responses = [
            json.dumps({
                "mappings": [
                    {"candidate_id": f"u{i}", "tag": "time/yesterday"}
                    for i in range(1, 9)
                ]
            }),
            json.dumps({
                "mappings": [
                    {"candidate_id": "u9", "tag": "time/tomorrow"}
                ]
            }),
        ]

        runner = ValidatorFakeRunner(responses, cached=[False, False])
        res = map_concepts(
            runner=runner,
            candidates=candidates,
            current_tags=[],
            user_text="",
            assistant_text="",
        )

        self.assertEqual(len(res.mappings), 9)
        self.assertEqual(res.metrics["canonical_root_rewrites"], 9)
        self.assertEqual(res.mappings[0]["tag"], "temporal/yesterday")
        self.assertEqual(res.mappings[0]["normalization"]["canonical_root_rewritten"], True)
        self.assertEqual(res.mappings[8]["tag"], "temporal/tomorrow")

    def test_phase3_add_mapping_metrics_aggregates_rewrites_and_preserves_order(self):
        from src.methods.tag_graph.ingestion.mapping import _add_mapping_metrics

        target = {"proposed": 5, "lost_candidate_ids": ["u1", "u2"]}
        batch = {
            "proposed": 3,
            "lost_candidate_ids": ["u3", "u4"],
            "canonical_root_rewrites": 2,
            "recovered_reserved_preference_prefixes": 1,
            "clock_separator_normalizations": 3,
        }

        _add_mapping_metrics(target, batch)

        self.assertEqual(target["proposed"], 8)
        self.assertEqual(target["lost_candidate_ids"], ["u1", "u2", "u3", "u4"])
        self.assertEqual(target["canonical_root_rewrites"], 2)
        self.assertEqual(target["recovered_reserved_preference_prefixes"], 1)
        self.assertEqual(target["clock_separator_normalizations"], 3)

    def test_phase3_batch_failure_commits_no_data_or_mutation(self):
        from src.methods.tag_graph.ingestion.errors import StructuralResponseError

        candidates = [
            {
                "id": f"u{i}",
                "type": "fact",
                "category": "when",
                "content": f"concept {i}",
                "evidence": f"concept {i}",
            }
            for i in range(1, 10)  # 9 candidates -> 2 batches (8 + 1)
        ]

        class Batch2FailingRunner:
            def __init__(self):
                self.calls = []

            def run(self, **kwargs):
                index = len(self.calls)
                self.calls.append(kwargs)
                if index == 0:
                    data = {
                        "mappings": [
                            {"candidate_id": f"u{i}", "tag": "time/yesterday"}
                            for i in range(1, 9)
                        ]
                    }
                    validator = kwargs.get("validator")
                    if validator:
                        validator(data)
                    return StageRunResult(text=json.dumps(data), parsed=data, cached=False)
                raise StructuralResponseError("Batch 2 LLM structural failure")

        runner = Batch2FailingRunner()
        import copy
        cands_copy = copy.deepcopy(candidates)

        with self.assertRaises(StructuralResponseError) as cm:
            map_concepts(
                runner=runner,
                candidates=candidates,
                current_tags=[],
                user_text="",
                assistant_text="",
            )

        self.assertEqual(str(cm.exception), "Batch 2 LLM structural failure")
        self.assertEqual(len(runner.calls), 2)
        self.assertEqual(candidates, cands_copy)

    def test_phase3_mapping_formatting_receives_one_selection_per_batch_and_never_reselects(self):
        candidates = [
            {
                "id": f"u{i}",
                "type": "fact",
                "category": "when",
                "content": f"concept {i}",
                "evidence": f"concept {i}",
            }
            for i in range(1, 10)  # 9 candidates -> 2 batches (8 + 1)
        ]

        responses = [
            json.dumps({
                "mappings": [
                    {"candidate_id": f"u{i}", "tag": "time/yesterday"}
                    for i in range(1, 9)
                ]
            }),
            json.dumps({
                "mappings": [
                    {"candidate_id": "u9", "tag": "time/tomorrow"}
                ]
            }),
        ]

        class ValidatorFakeRunner:
            def __init__(self, responses):
                self.responses = responses
                self.calls = []

            def run(self, **kwargs):
                index = len(self.calls)
                self.calls.append(kwargs)
                data = json.loads(self.responses[index])
                validator = kwargs.get("validator")
                if validator:
                    validator(data)
                return StageRunResult(text=json.dumps(data), parsed=data, cached=False)

        with patch("src.methods.tag_graph.ingestion.mapping.select_mapping_ontology") as mock_select, \
             patch("src.methods.tag_graph.ingestion.mapping.format_concept_mapping_prompt") as mock_format:

            from src.methods.tag_graph.ingestion.prompts import OntologyPromptSelection
            mock_select.side_effect = [
                OntologyPromptSelection(paths=("time/yesterday",), likely_matches=()),
                OntologyPromptSelection(paths=("time/tomorrow",), likely_matches=()),
            ]
            mock_format.side_effect = ["prompt 1", "prompt 2"]

            map_concepts(
                runner=ValidatorFakeRunner(responses),
                candidates=candidates,
                current_tags=["time/yesterday"],
                user_text="u",
                assistant_text="",
            )

            self.assertEqual(mock_select.call_count, 2)
            self.assertEqual(mock_format.call_count, 2)

            # Verify exact selection passed to formatter as keyword argument
            self.assertEqual(mock_format.call_args_list[0].kwargs["selection"].paths, ("time/yesterday",))
            self.assertEqual(mock_format.call_args_list[1].kwargs["selection"].paths, ("time/tomorrow",))

    def test_phase3_live_output_stored_json_and_cache_replay_byte_equivalent(self):
        from tests.methods.tag_graph.ingestion.test_helpers import ScriptedLLMClient
        from src.methods.tag_graph.ingestion.cache import CasePromptCache
        from src.methods.tag_graph.ingestion.circuit_breaker import StructuralFailureTracker
        import tempfile
        import shutil

        temp_dir = tempfile.mkdtemp()
        try:
            candidates = [{"id": "u1", "type": "fact", "category": "when", "content": "yesterday", "evidence": "yesterday"}]
            # Raw model response string
            llm = ScriptedLLMClient(['{"mappings": [{"candidate_id": "u1", "tag": "time/yesterday"}]}'])
            cache = CasePromptCache(Path(temp_dir))
            tracker = StructuralFailureTracker(failure_limit=3)

            runner = IngestionStageRunner(
                llm=llm,
                cache=cache,
                artifact_writer=MagicMock(),
                structural_failure_tracker=tracker,
            )

            # Run 1: Live execution
            res_live = map_concepts(
                runner=runner,
                candidates=candidates,
                current_tags=["time/yesterday"],
                user_text="yesterday",
                assistant_text="",
            )

            cache_file = list(Path(temp_dir).glob("*.json"))[0]
            stored_text_1 = cache_file.read_text(encoding="utf-8")

            # Run 2: Cache replay
            res_replay = map_concepts(
                runner=runner,
                candidates=candidates,
                current_tags=["time/yesterday"],
                user_text="yesterday",
                assistant_text="",
            )

            stored_text_2 = cache_file.read_text(encoding="utf-8")

            self.assertFalse(res_live.cached)
            self.assertTrue(res_replay.cached)
            self.assertEqual(llm.call_count, 1)  # LLM called exactly once on live run and 0 times on cache replay
            self.assertEqual(res_live.mappings, res_replay.mappings)
            self.assertEqual(res_live.metrics, res_replay.metrics)

            # Assert exact string equality between live run stored file and replay stored file
            self.assertEqual(stored_text_1, stored_text_2)

            # Verify JSON stored on disk in cache match normalized mappings exactly
            stored_envelope = json.loads(stored_text_1)
            stored_payload = json.loads(stored_envelope["text"])
            self.assertEqual(stored_payload["mappings"], res_live.mappings)
            self.assertEqual(stored_payload["_metrics"], res_live.metrics)
        finally:
            shutil.rmtree(temp_dir)

    def test_map_concepts_wires_the_production_repair_prompt_builder(self):
        # This does not supply repair_prompt_builder itself -- it proves
        # map_concepts()'s OWN call to runner.run() wires the real
        # format_mapping_repair_prompt, by exercising a real
        # IngestionStageRunner (not a fake runner) against a candidate whose
        # first response uses the reserved preference/ prefix ambiguously.
        candidates = [
            {"id": "u1", "type": "preference", "category": "what", "content": "likes running", "evidence": "I like running"}
        ]
        client = ScriptedLLMClient([
            '{"mappings": [{"candidate_id": "u1", "category": "what", "tag": "preference/running"}]}',
            '{"mappings": [{"candidate_id": "u1", "category": "what", "tag": "activity/running"}]}',
        ])
        runner = IngestionStageRunner(
            llm=client,
            cache=FakeCache(),
            artifact_writer=FakeArtifactWriter(),
            structural_failure_tracker=StructuralFailureTracker(failure_limit=3),
            log_fn=lambda msg: None,
            sleep_fn=lambda _seconds: None,
        )

        result = map_concepts(
            runner,
            candidates=candidates,
            current_tags=[],
            user_text="I like running",
            assistant_text="",
        )

        self.assertEqual(result.mappings[0]["tag"], "activity/running")
        self.assertEqual(client.call_count, 2)
        # The retry prompt was built by the real format_mapping_repair_prompt
        # wired inside map_concepts, not by a test-supplied builder: it must
        # carry the exact candidate-scoped repair guidance as repair feedback
        # appended to the original prompt.
        self.assertNotEqual(client.calls[1]["prompt"], client.calls[0]["prompt"])
        self.assertIn(client.calls[0]["prompt"], client.calls[1]["prompt"])
        self.assertIn("### Repair", client.calls[1]["prompt"])
        self.assertIn(
            "Candidate u1 used the reserved preference/ prefix",
            client.calls[1]["prompt"],
        )

    def test_map_concepts_retries_placeholder_component_with_specific_guidance(self):
        candidates = [{
            "id": "u1",
            "type": "fact",
            "category": "what",
            "content": "Rina is not currently a member of any clubs",
            "evidence": "not currently a member of any clubs",
        }]
        client = ScriptedLLMClient([
            '{"mappings": [{"candidate_id": "u1", "tag": "membership/rina/clubs/none"}]}',
            '{"mappings": [{"candidate_id": "u1", "tag": "membership/rina/no_current_club_membership"}]}',
        ])
        runner = IngestionStageRunner(
            llm=client,
            cache=FakeCache(),
            artifact_writer=FakeArtifactWriter(),
            structural_failure_tracker=StructuralFailureTracker(failure_limit=3),
            log_fn=lambda msg: None,
        )

        result = map_concepts(
            runner,
            candidates=candidates,
            current_tags=[],
            user_text="Rina is not currently a member of any clubs",
            assistant_text="",
        )

        self.assertEqual(
            result.mappings[0]["tag"],
            "membership/rina/no_current_club_membership",
        )
        self.assertEqual(client.call_count, 2)
        self.assertIn("reserved placeholder component", client.calls[1]["prompt"].lower())
        self.assertIn("substantive relationship", client.calls[1]["prompt"].lower())

    def test_map_concepts_retries_bare_placeholder_with_specific_guidance(self):
        candidates = [{
            "id": "u1",
            "type": "fact",
            "category": "what",
            "content": "Rina is not currently a member of any clubs",
            "evidence": "not currently a member of any clubs",
        }]
        client = ScriptedLLMClient([
            '{"mappings": [{"candidate_id": "u1", "tag": "none"}]}',
            '{"mappings": [{"candidate_id": "u1", "tag": "membership/rina/no_current_club_membership"}]}',
        ])
        runner = IngestionStageRunner(
            llm=client,
            cache=FakeCache(),
            artifact_writer=FakeArtifactWriter(),
            structural_failure_tracker=StructuralFailureTracker(failure_limit=3),
            log_fn=lambda msg: None,
        )

        result = map_concepts(
            runner,
            candidates=candidates,
            current_tags=[],
            user_text="Rina is not currently a member of any clubs",
            assistant_text="",
        )

        self.assertEqual(
            result.mappings[0]["tag"],
            "membership/rina/no_current_club_membership",
        )
        self.assertEqual(client.call_count, 2)
        repair_prompt = client.calls[1]["prompt"].casefold()
        self.assertIn("reserved placeholder component", repair_prompt)
        self.assertIn("do not use `none`, `unknown`, or `n_a` as any component", repair_prompt)
        self.assertIn("substantive relationship", repair_prompt)

    def test_map_concepts_does_not_rewrite_exhausted_placeholder_response(self):
        candidates = [{
            "id": "u1",
            "type": "fact",
            "category": "what",
            "content": "Rina is not currently a member of any clubs",
            "evidence": "not currently a member of any clubs",
        }]
        invalid = '{"mappings": [{"candidate_id": "u1", "tag": "membership/rina/clubs/none"}]}'
        client = ScriptedLLMClient([invalid, invalid, invalid])
        runner = IngestionStageRunner(
            llm=client,
            cache=FakeCache(),
            artifact_writer=FakeArtifactWriter(),
            structural_failure_tracker=StructuralFailureTracker(failure_limit=3),
            log_fn=lambda msg: None,
        )

        with self.assertRaises(IngestionResponseError):
            map_concepts(
                runner,
                candidates=candidates,
                current_tags=[],
                user_text="Rina is not currently a member of any clubs",
                assistant_text="",
            )
        self.assertEqual(client.call_count, 3)
