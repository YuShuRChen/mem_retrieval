import unittest
from unittest.mock import patch, MagicMock
from src.methods.tag_graph.ingestion.contracts import TurnInput, StageStatus
from src.methods.tag_graph.ingestion.pipeline import FourPassIngestionPipeline
from src.methods.tag_graph.ingestion.concepts import ConceptStageResult
from src.methods.tag_graph.ingestion.mapping import MappingStageResult
from src.methods.tag_graph.ingestion.pruning import PruningStageResult
from src.methods.tag_graph.ingestion.extraction_contracts import (
    ExtractionDiagnostics,
    ExtractionStatus,
)

class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.runner = MagicMock()
        self.pipeline = FourPassIngestionPipeline(
            runner=self.runner,
            model_context_limit=65_536,
            model_output_limit=32_768,
            log_fn=lambda x: None,
        )

    @patch("src.methods.tag_graph.ingestion.pipeline.extract_user_concepts")
    @patch("src.methods.tag_graph.ingestion.pipeline.extract_assistant_concepts")
    @patch("src.methods.tag_graph.ingestion.pipeline.map_concepts")
    @patch("src.methods.tag_graph.ingestion.pipeline.prune_mappings")
    def test_successful_complete_turn(self, mock_prune, mock_map, mock_assist, mock_user):
        mock_user.return_value = ConceptStageResult(
            concepts=[{"id": "u1", "type": "fact", "category": "what", "content": "swimming", "evidence": "I like swimming"}],
            cached=True,
            extraction_status=ExtractionStatus.PARTIAL_SUCCESS,
            diagnostics=ExtractionDiagnostics(
                hard_invalid_count=1,
                recovery_outcome="repair_returned_unsupported",
            ),
        )
        mock_assist.return_value = ConceptStageResult(concepts=[{"id": "a1", "type": "preference", "category": "what", "content": "running", "evidence": "He likes running"}], cached=False)

        mock_map.return_value = MappingStageResult(mappings=[
            {"candidate_id": "u1", "category": "what", "tag": "activity/swimming"},
            {"candidate_id": "a1", "category": "what", "tag": "activity/running"}
        ], cached=False, metrics={"proposed": 2, "retained": 2})
        mock_prune.return_value = PruningStageResult(
            mappings=[
                {
                    "candidate_ids": ["u1"],
                    "category": "what",
                    "tag": "activity/swimming",
                },
                {
                    "candidate_ids": ["a1"],
                    "category": "what",
                    "tag": "activity/running",
                },
            ],
            tags={
                "who": [],
                "what": ["activity/swimming", "activity/running"],
                "when": [], "where": [], "why": [], "extra": []
            },
            cached=True,
            metrics={"proposed": 2, "retained": 2},
        )

        turn = TurnInput(user_text="I like swimming", assistant_text="He likes running", history_context="None")
        
        callback_records = []
        def cb(stage, status):
            callback_records.append((stage, status))

        result = self.pipeline.process_turn(
            turn=turn,
            current_tags=["activity/swimming", "activity/running"],
            status_callback=cb
        )
        self.assertIs(self.runner.progress_callback, cb)

        self.assertTrue(result.has_memory_worthy_content)
        self.assertEqual(len(result.candidates), 2)
        self.assertEqual(result.candidates[0]["id"], "u1")
        self.assertEqual(result.candidates[1]["id"], "a1")
        self.assertEqual(result.tags["what"], ["activity/swimming", "activity/running"])
        self.assertEqual(
            result.tags["extra"],
            ["preference/activity/running"],
        )
        self.assertEqual(
            result.metrics["extraction"]["user"]["status"],
            "partial_success",
        )
        self.assertEqual(
            result.metrics["extraction"]["user"]["diagnostics"]
            ["recovery_outcome"],
            "repair_returned_unsupported",
        )
        self.assertEqual(
            result.metrics["extraction"]["assistant"]["status"],
            "success",
        )
        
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

        self.assertEqual(
            mock_user.call_args.kwargs["source_format"],
            "plain",
        )

    @patch("src.methods.tag_graph.ingestion.pipeline.extract_user_concepts")
    def test_evidence_source_format_is_forwarded_to_extraction(self, mock_user):
        mock_user.return_value = ConceptStageResult(concepts=[], cached=True)

        self.pipeline.process_turn(
            turn=TurnInput(
                user_text="hi1 / 1",
                assistant_text="",
                history_context="None",
                evidence_source_format="longmemeval_export_v1",
            ),
            current_tags=[],
        )

        self.assertEqual(
            mock_user.call_args.kwargs["source_format"],
            "longmemeval_export_v1",
        )

    @patch("src.methods.tag_graph.ingestion.pipeline.extract_user_concepts")
    @patch("src.methods.tag_graph.ingestion.pipeline.extract_assistant_concepts")
    @patch("src.methods.tag_graph.ingestion.pipeline.map_concepts")
    @patch("src.methods.tag_graph.ingestion.pipeline.prune_mappings")
    def test_non_memory_tags_are_not_mapped_after_pass2(
        self,
        mock_prune,
        mock_map,
        mock_assist,
        mock_user,
    ):
        mock_user.return_value = ConceptStageResult(
            concepts=[],
            cached=False,
            extraction_status=ExtractionStatus.SUCCESS_EMPTY,
            non_memory_tags=[{
                "tag": "generic_greeting",
                "evidence": "Hello",
            }],
        )
        mock_assist.return_value = ConceptStageResult(
            concepts=[],
            cached=False,
            extraction_status=ExtractionStatus.SUCCESS_EMPTY,
            non_memory_tags=[{
                "tag": "politeness_or_acknowledgement",
                "evidence": "You're welcome",
            }],
        )

        result = self.pipeline.process_turn(
            turn=TurnInput(
                user_text="Hello",
                assistant_text="You're welcome",
                history_context="None",
            ),
            current_tags=[],
        )

        self.assertFalse(result.has_memory_worthy_content)
        self.assertEqual(result.candidates, [])
        self.assertEqual(
            result.metrics["extraction"]["user"]["non_memory_tags"][0]["tag"],
            "generic_greeting",
        )
        self.assertEqual(
            result.metrics["extraction"]["assistant"]
            ["non_memory_tags"][0]["tag"],
            "politeness_or_acknowledgement",
        )
        mock_map.assert_not_called()
        mock_prune.assert_not_called()

    @patch("src.methods.tag_graph.ingestion.pipeline.extract_user_concepts")
    @patch("src.methods.tag_graph.ingestion.pipeline.map_concepts")
    @patch("src.methods.tag_graph.ingestion.pipeline.prune_mappings")
    def test_pass4_retains_preference_and_adds_mirrored_tag(
        self,
        mock_prune,
        mock_map,
        mock_user,
    ):
        mock_user.return_value = ConceptStageResult(
            concepts=[
                {
                    "id": "u1",
                    "type": "preference",
                    "category": "what",
                    "content": "likes running",
                    "evidence": "I like running",
                },
                {
                    "id": "u2",
                    "type": "fact",
                    "category": "what",
                    "content": "owns shoes",
                    "evidence": "I own shoes",
                },
            ],
            cached=True,
        )

        mock_map.return_value = MappingStageResult(
            mappings=[
                {
                    "candidate_id": "u1",
                    "category": "what",
                    "tag": "activity/running",
                },
                {
                    "candidate_id": "u2",
                    "category": "what",
                    "tag": "product/shoes",
                },
            ],
            cached=True,
            metrics={},
        )
        mock_prune.return_value = PruningStageResult(
            mappings=[
                {
                    "candidate_ids": ["u1"],
                    "category": "what",
                    "tag": "activity/running",
                },
                {
                    "candidate_ids": ["u2"],
                    "category": "what",
                    "tag": "product/shoes",
                }
            ],
            tags={
                "who": [],
                "what": ["activity/running", "product/shoes"],
                "when": [],
                "where": [],
                "why": [],
                "extra": [],
            },
            cached=False,
            metrics={},
        )

        result = self.pipeline.process_turn(
            turn=TurnInput(
                user_text="I like running and own shoes",
                assistant_text="",
                history_context="None",
            ),
            current_tags=[],
        )

        self.assertEqual(
            result.tags["extra"],
            ["preference/activity/running"],
        )

    @patch("src.methods.tag_graph.ingestion.pipeline.extract_user_concepts")
    @patch("src.methods.tag_graph.ingestion.pipeline.map_concepts")
    @patch("src.methods.tag_graph.ingestion.pipeline.prune_mappings")
    def test_merged_mapping_gets_preference_tag_when_any_source_is_preference(
        self,
        mock_prune,
        mock_map,
        mock_user,
    ):
        mock_user.return_value = ConceptStageResult(
            concepts=[
                {
                    "id": "u1",
                    "type": "preference",
                    "category": "what",
                    "content": "prefers PostgreSQL",
                    "evidence": "I prefer PostgreSQL",
                },
                {
                    "id": "u2",
                    "type": "fact",
                    "category": "what",
                    "content": "Postgres database",
                    "evidence": "Postgres database",
                },
            ],
            cached=True,
        )

        mock_map.return_value = MappingStageResult(
            mappings=[
                {
                    "candidate_id": "u1",
                    "category": "what",
                    "tag": "software/postgres",
                },
                {
                    "candidate_id": "u2",
                    "category": "what",
                    "tag": "software/postgresql",
                },
            ],
            cached=True,
            metrics={},
        )
        mock_prune.return_value = PruningStageResult(
            mappings=[
                {
                    "candidate_ids": ["u1", "u2"],
                    "category": "what",
                    "tag": "software/postgresql",
                }
            ],
            tags={
                "who": [],
                "what": ["software/postgresql"],
                "when": [],
                "where": [],
                "why": [],
                "extra": [],
            },
            cached=False,
            metrics={},
        )

        result = self.pipeline.process_turn(
            turn=TurnInput(
                user_text="I prefer PostgreSQL",
                assistant_text="",
                history_context="None",
            ),
            current_tags=[],
        )

        self.assertEqual(
            result.tags["extra"],
            ["preference/software/postgresql"],
        )

    @patch("src.methods.tag_graph.ingestion.pipeline.extract_user_concepts")
    @patch("src.methods.tag_graph.ingestion.pipeline.map_concepts")
    @patch("src.methods.tag_graph.ingestion.pipeline.prune_mappings")
    def test_pass3_inferred_preference_adds_final_mirror(
        self,
        mock_prune,
        mock_map,
        mock_user,
    ):
        mock_user.return_value = ConceptStageResult(
            concepts=[
                {
                    "id": "u1",
                    "type": "preference",
                    "category": "what",
                    "content": "likes running",
                    "evidence": "I like running",
                }
            ],
            cached=True,

        )
        mock_map.return_value = MappingStageResult(
            mappings=[
                {
                    "candidate_id": "u1",
                    "category": "what",
                    "tag": "activity/running",
                }
            ],
            cached=False,
            metrics={},
        )
        mock_prune.return_value = PruningStageResult(
            mappings=[
                {
                    "candidate_ids": ["u1"],
                    "categories": ["what"],
                    "tag": "activity/running",
                }
            ],

            tags={
                "who": [],
                "what": ["activity/running"],
                "when": [],
                "where": [],
                "why": [],
                "extra": [],
            },
            cached=False,
            metrics={},
        )

        result = self.pipeline.process_turn(
            turn=TurnInput(
                user_text="I like running",
                assistant_text="",
                history_context="None",
            ),
            current_tags=[],
        )

        self.assertEqual(result.tags["what"], ["activity/running"])
        self.assertEqual(result.tags["extra"], ["preference/activity/running"])
        self.assertEqual(
            result.proposed_mappings[0]["candidate_type"],
            "preference",
        )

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

    @patch("src.methods.tag_graph.ingestion.pipeline.extract_user_concepts")
    @patch("src.methods.tag_graph.ingestion.pipeline.extract_assistant_concepts")
    def test_empty_pass1_suppresses_deterministic_candidates(self, mock_assist, mock_user):
        mock_user.return_value = ConceptStageResult(concepts=[], cached=False)
        mock_assist.return_value = ConceptStageResult(concepts=[], cached=False)

        turn = TurnInput(
            user_text="Give me 3 examples in 10 minutes.",
            assistant_text="",
            history_context="",
        )
        result = self.pipeline.process_turn(turn=turn, current_tags=[])

        self.assertFalse(result.has_memory_worthy_content)
        self.assertEqual(result.candidates, [])
        self.assertEqual(result.deterministic_candidates, ())
        self.assertEqual(result.deterministic_fact_map, {})
        self.assertGreater(len(result.user_structured_facts), 0)
        self.assertTrue(all(d.action == "suppressed" for d in result.structured_fact_gate_diagnostics))
        self.assertEqual(
            result.tags,
            {
                "who": [],
                "what": [],
                "when": [],
                "where": [],
                "why": [],
                "extra": [],
            },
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
        from src.methods.tag_graph.ingestion.circuit_breaker import StructuralFailureTracker

        tracker = StructuralFailureTracker(failure_limit=3)
        self.assertEqual(tracker.count("concepts"), 0)

        tracker.record_structural_failure("concepts")
        self.assertEqual(tracker.count("concepts"), 1)

        tracker.reset("concepts")
        self.assertEqual(tracker.count("concepts"), 1)
        self.assertEqual(tracker.total_failures, 1)
