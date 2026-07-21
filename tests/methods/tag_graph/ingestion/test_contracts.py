import unittest
from src.methods.tag_graph.ingestion.contracts import TurnInput, StageStatus, TurnIngestionResult

class TestContracts(unittest.TestCase):
    def test_turn_input_fields(self):
        turn = TurnInput(user_text="u", assistant_text="a", history_context="h")
        self.assertEqual(turn.user_text, "u")
        self.assertEqual(turn.assistant_text, "a")
        self.assertEqual(turn.history_context, "h")

    def test_stage_status_fields(self):
        status = StageStatus(user_concepts="cache", assistant_concepts="skip", mapping="LIVE", pruning="cache")
        self.assertEqual(status.user_concepts, "cache")
        self.assertEqual(status.assistant_concepts, "skip")
        self.assertEqual(status.mapping, "LIVE")
        self.assertEqual(status.pruning, "cache")

    def test_result_defaults_not_shared(self):
        r1 = TurnIngestionResult(
            user_concepts=[],
            assistant_concepts=[],
            candidates=[],
            mappings=[],
            proposed_mappings=[],
            tags={},
            stage_status=StageStatus("c", "c", "c", "c")
        )
        r2 = TurnIngestionResult(
            user_concepts=[],
            assistant_concepts=[],
            candidates=[],
            mappings=[],
            proposed_mappings=[],
            tags={},
            stage_status=StageStatus("c", "c", "c", "c")
        )
        # Verify distinct dictionary objects for default factory fields
        self.assertIsNot(r1.metrics, r2.metrics)
