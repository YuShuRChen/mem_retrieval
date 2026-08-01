import shutil
import tempfile
import unittest
from pathlib import Path

from src.evaluations.longmemeval_to_taggraph import (
    prune_and_canonicalize_tags,
)
from src.methods.tag_graph.ingestion.pruning import (
    prune_mappings,
    pruning_max_tokens,
)
from src.methods.tag_graph.ingestion.stage_runner import StageRunResult


class FakeRunner:
    def __init__(self, text: str, cached: bool = False):
        self.text = text
        self.cached = cached
        self.calls = []

    def run(self, **kwargs) -> StageRunResult:
        self.calls.append(kwargs)
        return StageRunResult(
            text=self.text,
            parsed={},
            cached=self.cached,
        )


def proposed_mapping(
    candidate_id: str = "u1",
    *,
    candidate_type: str = "fact",
) -> dict:
    return {
        "candidate_id": candidate_id,
        "candidate_content": "swimming",
        "candidate_type": candidate_type,
        "category": "what",
        "tag": "activity/swimming",
    }


class TestPruning(unittest.TestCase):
    def test_successful_pruning_preserves_candidate_provenance(self):
        proposed = [proposed_mapping()]
        runner = FakeRunner(
            '{"mappings": [{"candidate_ids": ["u1"], '
            '"category": "what", "tag": "activity/swimming"}]}'
        )

        result = prune_mappings(
            runner=runner,
            proposed_mappings=proposed,
            current_tags=["activity/swimming"],
        )

        self.assertEqual(
            result.mappings,
            [
                {
                    "candidate_ids": ["u1"],
                    "category": "what",
                    "tag": "activity/swimming",
                }
            ],
        )
        self.assertEqual(result.tags["what"], ["activity/swimming"])
        self.assertEqual(result.tags["who"], [])
        self.assertFalse(result.cached)
        self.assertEqual(runner.calls[0]["stage"], "pruning")
        self.assertEqual(
            runner.calls[0]["request_label"],
            "pass_4_pruning",
        )
        self.assertEqual(runner.calls[0]["expected_keys"], "mappings")
        self.assertEqual(runner.calls[0]["max_tokens"], 1024)

    def test_output_allowance_scales_with_proposed_mapping_count(self):
        expectations = {
            1: 1024,
            8: 1024,
            9: 2048,
            16: 2048,
            17: 4096,
            100: 4096,
        }

        for proposed_count, expected in expectations.items():
            with self.subTest(proposed_count=proposed_count):
                self.assertEqual(
                    pruning_max_tokens(proposed_count),
                    expected,
                )

    def test_merged_candidates_produce_one_tag(self):
        proposed = [
            proposed_mapping("u1"),
            proposed_mapping("a1"),
        ]
        runner = FakeRunner(
            '{"mappings": [{"candidate_ids": ["u1", "a1"], '
            '"category": "what", "tag": "activity/swimming"}]}'
        )

        result = prune_mappings(
            runner=runner,
            proposed_mappings=proposed,
            current_tags=["activity/swimming"],
        )

        self.assertEqual(result.tags["what"], ["activity/swimming"])
        self.assertEqual(
            result.mappings[0]["candidate_ids"],
            ["u1", "a1"],
        )

    def test_empty_proposed_mappings_skip(self):
        runner = FakeRunner('{"mappings": []}')
        result = prune_mappings(
            runner=runner,
            proposed_mappings=[],
            current_tags=[],
        )

        self.assertEqual(result.mappings, [])
        self.assertEqual(result.tags["what"], [])
        self.assertTrue(result.cached)
        self.assertEqual(len(runner.calls), 0)

    def test_total_pruning_fails_validation(self):
        from src.methods.tag_graph.ingestion.validation import (
            validate_pruning_response_generator,
        )

        validator = validate_pruning_response_generator(
            [proposed_mapping()]
        )
        with self.assertRaises(ValueError):
            validator({"mappings": []}, soft=False)

    def test_compatibility_wrapper(self):
        from tests.methods.tag_graph.ingestion.test_helpers import (
            ScriptedLLMClient,
        )

        temp_dir = tempfile.mkdtemp()
        try:
            proposed = [proposed_mapping()]
            client = ScriptedLLMClient(
                [
                    '{"mappings": [{"candidate_ids": ["u1"], '
                    '"category": "what", '
                    '"tag": "activity/swimming"}]}'
                ]
            )

            tags, cached = prune_and_canonicalize_tags(
                llm=client,
                proposed_mappings=proposed,
                current_tags=["activity/swimming"],
                case_dir=Path(temp_dir),
                no_cache=True,
                provider_errors=[],
            )

            self.assertEqual(tags["what"], ["activity/swimming"])
            self.assertFalse(cached)
        finally:
            shutil.rmtree(temp_dir)
