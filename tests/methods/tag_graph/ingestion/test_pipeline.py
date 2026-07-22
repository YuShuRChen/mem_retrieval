import unittest
from unittest.mock import patch, MagicMock
from src.methods.tag_graph.ingestion.contracts import TurnInput, StageStatus
from src.methods.tag_graph.ingestion.pipeline import FourPassIngestionPipeline
from src.methods.tag_graph.ingestion.concepts import ConceptStageResult
from src.methods.tag_graph.ingestion.mapping import MappingStageResult
from src.methods.tag_graph.ingestion.pruning import PruningStageResult

class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.runner = MagicMock()
        self.pipeline = FourPassIngestionPipeline(runner=self.runner, log_fn=lambda x: None)

    @patch("src.methods.tag_graph.ingestion.pipeline.extract_user_concepts")
    @patch("src.methods.tag_graph.ingestion.pipeline.extract_assistant_concepts")
    @patch("src.methods.tag_graph.ingestion.pipeline.map_concepts")
    @patch("src.methods.tag_graph.ingestion.pipeline.prune_mappings")
    def test_successful_complete_turn(self, mock_prune, mock_map, mock_assist, mock_user):
        mock_user.return_value = ConceptStageResult(concepts=[{"id": "u1", "type": "fact", "content": "swimming", "evidence": "I like swimming"}], cached=True)
        mock_assist.return_value = ConceptStageResult(concepts=[{"id": "a1", "type": "preference", "content": "running", "evidence": "He likes running"}], cached=False)
        mock_map.return_value = MappingStageResult(mappings=[
            {"candidate_id": "u1", "category": "what", "tag": "activity/swimming"},
            {"candidate_id": "a1", "category": "what", "tag": "activity/running"}
        ], cached=False, metrics={"proposed": 2, "retained": 2})
        mock_prune.return_value = PruningStageResult(tags={
            "who": [],
            "what": ["activity/swimming", "activity/running"],
            "when": [], "where": [], "why": [], "extra": []
        }, cached=True, metrics={"proposed": 2, "retained": 2})

        turn = TurnInput(user_text="I like swimming", assistant_text="He likes running", history_context="None")
        
        callback_records = []
        def cb(stage, status):
            callback_records.append((stage, status))

        result = self.pipeline.process_turn(
            turn=turn,
            current_tags=["activity/swimming", "activity/running"],
            status_callback=cb
        )

        self.assertTrue(result.has_memory_worthy_content)
        self.assertEqual(len(result.candidates), 2)
        self.assertEqual(result.candidates[0]["id"], "u1")
        self.assertEqual(result.candidates[1]["id"], "a1")
        self.assertEqual(result.tags["what"], ["activity/swimming", "activity/running"])
        
        # Verify status callbacks
        self.assertEqual(callback_records, [
            ("user_concepts", "running"),
            ("user_concepts", "cache"),
            ("assistant_concepts", "running"),
            ("assistant_concepts", "LIVE"),
            ("mapping", "running"),
            ("mapping", "LIVE"),
            ("pruning", "running"),
            ("pruning", "cache")
        ])

    @patch("src.methods.tag_graph.ingestion.pipeline.extract_user_concepts")
    def test_candidate_free_turn(self, mock_user):
        mock_user.return_value = ConceptStageResult(concepts=[], cached=True)
        
        turn = TurnInput(user_text="I like swimming", assistant_text="", history_context="None")
        result = self.pipeline.process_turn(
            turn=turn,
            current_tags=[]
        )
        
        self.assertFalse(result.has_memory_worthy_content)
        self.assertEqual(result.stage_status.mapping, "skip")
        self.assertEqual(result.stage_status.pruning, "skip")
        self.assertEqual(result.tags["what"], [])

    @patch("src.methods.tag_graph.ingestion.pipeline.extract_user_concepts")
    @patch("src.methods.tag_graph.ingestion.pipeline.map_concepts")
    def test_final_cleanup_removes_all_tags_raises(self, mock_map, mock_user):
        mock_user.return_value = ConceptStageResult(concepts=[{"id": "u1", "type": "fact", "content": "swimming", "evidence": "I like swimming"}], cached=True)
        mock_map.return_value = MappingStageResult(mappings=[], cached=True, metrics={}) # No mappings returned

        turn = TurnInput(user_text="I like swimming", assistant_text="", history_context="None")
        with self.assertRaises(ValueError):
            self.pipeline.process_turn(
                turn=turn,
                current_tags=[]
            )


class TestArchitectureAndCompatibility(unittest.TestCase):
    def test_dependency_boundaries(self):
        import sys
        # Check that none of the loaded ingestion submodules imported from evaluations
        for mod_name in list(sys.modules.keys()):
            if mod_name.startswith("src.methods.tag_graph.ingestion"):
                mod = sys.modules[mod_name]
                for name, value in getattr(mod, "__dict__", {}).items():
                    if hasattr(value, "__name__"):
                        self.assertFalse(
                            value.__name__.startswith("src.evaluations"),
                            f"Module {mod_name} violates boundary by importing {value.__name__}"
                        )
                        self.assertFalse(
                            value.__name__.startswith("src.methods.tag_graph.notes"),
                            f"Module {mod_name} violates boundary by importing {value.__name__}"
                        )

    def test_public_api_exports(self):
        from src.methods.tag_graph.ingestion import (
            FourPassIngestionPipeline,
            TurnInput,
            TurnIngestionResult,
            StageStatus
        )
        from src.methods.tag_graph.ingestion.stage_runner import IngestionStageRunner
        from src.methods.tag_graph.ingestion.circuit_breaker import StructuralFailureTracker
        from src.methods.tag_graph.ingestion.errors import IngestionResponseError, StructuralResponseError

        self.assertTrue(issubclass(IngestionResponseError, ValueError))
        self.assertIs(StructuralResponseError, IngestionResponseError)

    def test_evaluations_compatibility_tracker_proxies(self):
        from src.evaluations.longmemeval_to_taggraph import (
            structural_failure_tracker,
            fatal_run_event,
            consecutive_structural_failures,
            increment_consecutive_structural_failures,
            reset_consecutive_structural_failures
        )
        
        self.assertIs(fatal_run_event, structural_failure_tracker.fatal_event)
        
        # Test consecutive failures proxy updates the tracker count
        increment_consecutive_structural_failures("concepts")
        self.assertEqual(consecutive_structural_failures["concepts"], 1)
        self.assertEqual(structural_failure_tracker.count("concepts"), 1)
        
        reset_consecutive_structural_failures("concepts")
        self.assertEqual(consecutive_structural_failures["concepts"], 0)
        self.assertEqual(structural_failure_tracker.count("concepts"), 0)

        # Dictionary-like operations checks
        self.assertEqual(consecutive_structural_failures.get("concepts"), 0)
        self.assertEqual(consecutive_structural_failures.get("nonexistent", 999), 999)
        self.assertTrue("concepts" in consecutive_structural_failures)
        self.assertFalse("nonexistent" in consecutive_structural_failures)
        
        # Test equality
        expected_dict = {"concepts": 0, "mappings": 0, "pruning": 0}
        self.assertEqual(dict(consecutive_structural_failures.items()), expected_dict)
        self.assertEqual(consecutive_structural_failures, expected_dict)

