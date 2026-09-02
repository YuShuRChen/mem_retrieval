import json
import unittest

from src.methods.tag_graph.ingestion.pruning import (
    prune_mappings,
)
from src.methods.tag_graph.ingestion.stage_runner import StageRunResult


class FakeRunner:
    def __init__(self, text: str, cached: bool = False):
        self.text = text
        self.cached = cached
        self.calls = []

    def run(self, **kwargs) -> StageRunResult:
        self.calls.append(kwargs)
        parsed = json.loads(self.text)
        if "validator" in kwargs and kwargs["validator"]:
            kwargs["validator"](parsed)
        return StageRunResult(
            text=json.dumps(parsed),
            parsed=parsed,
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
        runner = FakeRunner('{"resolutions": []}')

        result = prune_mappings(
            runner=runner,
            proposed_mappings=proposed,
            current_tags=["activity/swimming"],
            model_context_limit=65536,
            model_output_limit=32768,
        )

        self.assertEqual(
            result.mappings[0]["candidate_ids"],
            ["u1"],
        )
        self.assertEqual(
            result.mappings[0]["categories"],
            ["what"],
        )
        self.assertEqual(
            result.mappings[0]["tag"],
            "activity/swimming",
        )
        self.assertEqual(result.tags["what"], ["activity/swimming"])
        self.assertEqual(result.tags["who"], [])
        self.assertTrue(result.cached)
        # Exact existing tag resolves deterministically without LLM call
        self.assertEqual(len(runner.calls), 0)

    def test_merged_candidates_produce_one_tag(self):
        proposed = [
            proposed_mapping("u1"),
            proposed_mapping("a1"),
        ]
        runner = FakeRunner('{"resolutions": []}')

        result = prune_mappings(
            runner=runner,
            proposed_mappings=proposed,
            current_tags=["activity/swimming"],
            model_context_limit=65536,
            model_output_limit=32768,
        )

        self.assertEqual(result.tags["what"], ["activity/swimming"])
        self.assertEqual(
            result.mappings[0]["candidate_ids"],
            ["u1", "a1"],
        )

    def test_empty_proposed_mappings_skip(self):
        runner = FakeRunner('{"resolutions": []}')
        result = prune_mappings(
            runner=runner,
            proposed_mappings=[],
            current_tags=[],
            model_context_limit=65536,
            model_output_limit=32768,
        )

        self.assertEqual(result.mappings, [])
        self.assertEqual(result.tags["what"], [])
        self.assertTrue(result.cached)
        self.assertEqual(result.metrics, {})
        self.assertEqual(len(runner.calls), 0)

if __name__ == "__main__":
    unittest.main()
