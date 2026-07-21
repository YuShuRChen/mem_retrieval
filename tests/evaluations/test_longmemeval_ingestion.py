import unittest
import tempfile
import shutil
from pathlib import Path
from unittest.mock import MagicMock

from src.evaluations.longmemeval_ingestion import (
    build_history_context,
    build_conversation_text,
    prepare_taggraph_response,
    apply_candidate_free_policy,
    update_global_ingestion_metrics,
    create_case_ingestion_pipeline
)
from src.methods.tag_graph.ingestion.contracts import TurnIngestionResult, StageStatus

class TestLongMemEvalIngestion(unittest.TestCase):
    def test_build_history_context(self):
        # Empty previous turns
        self.assertEqual(build_history_context("", ""), "None")
        
        # User only
        self.assertEqual(build_history_context("hello", ""), "User: hello\nAssistant: ")
        
        # Both
        self.assertEqual(build_history_context("hello", "hi"), "User: hello\nAssistant: hi")

    def test_build_conversation_text(self):
        # User only
        self.assertEqual(build_conversation_text("u", ""), "### User\nu")
        
        # User and assistant
        self.assertEqual(build_conversation_text("u", "a"), "### User\nu\n\n---\n\n### Assistant\na")

    def test_prepare_taggraph_response(self):
        tags = {"who": ["person/alice"], "what": ["activity/run"]}
        res = prepare_taggraph_response(tags)
        parsed = json_loads = json_data = MagicMock()
        import json
        parsed = json.loads(res)
        self.assertEqual(parsed["who"], ["person/alice"])
        self.assertEqual(parsed["what"], ["activity/run"])
        self.assertEqual(parsed["summary"], "")
        self.assertEqual(parsed["when"], [])

    def test_apply_candidate_free_policy(self):
        result_with_content = TurnIngestionResult(
            user_concepts=[], assistant_concepts=[], candidates=[], mappings=[], proposed_mappings=[],
            tags={"who": ["a"]}, stage_status=StageStatus("c", "c", "c", "c"), metrics={},
            has_memory_worthy_content=True
        )
        
        result_no_content = TurnIngestionResult(
            user_concepts=[], assistant_concepts=[], candidates=[], mappings=[], proposed_mappings=[],
            tags={}, stage_status=StageStatus("c", "c", "c", "c"), metrics={},
            has_memory_worthy_content=False
        )

        lock = MagicMock()
        metrics = {"turns_zero_surviving_tags": 0}
        logs = []
        
        # With content
        res1 = apply_candidate_free_policy(
            result_with_content, log_fn=logs.append, session_id="s1", turn_num=1,
            warn_prefix="prefix", global_metrics_lock=lock, GLOBAL_METRICS=metrics
        )
        self.assertEqual(res1.get("who"), ["a"])
        self.assertEqual(metrics["turns_zero_surviving_tags"], 0)
        
        # Without content
        res2 = apply_candidate_free_policy(
            result_no_content, log_fn=logs.append, session_id="s2", turn_num=2,
            warn_prefix="prefix", global_metrics_lock=lock, GLOBAL_METRICS=metrics
        )
        self.assertEqual(res2.get("extra"), ["system/no_memory_worthy_content"])
        self.assertEqual(metrics["turns_zero_surviving_tags"], 1)

    def test_update_global_ingestion_metrics(self):
        result = TurnIngestionResult(
            user_concepts=[], assistant_concepts=[], candidates=[], mappings=[], proposed_mappings=[],
            tags={}, stage_status=StageStatus("c", "c", "c", "c"),
            metrics={
                "mapping": {"proposed": 2, "retained": 2, "discarded": 0, "expected_candidates": 2, "lost_candidates": 0},
                "pruning": {"proposed": 1, "retained": 1, "discarded": 0}
            },
            has_memory_worthy_content=True
        )
        
        lock = MagicMock()
        metrics = {
            "pass3_proposed": 0, "pass3_retained": 0, "pass3_discarded": 0, "pass3_expected": 0, "pass3_lost": 0,
            "pass4_proposed": 0, "pass4_retained": 0, "pass4_discarded": 0
        }
        
        update_global_ingestion_metrics(
            result, global_metrics_lock=lock, GLOBAL_METRICS=metrics, context_log="test", log_fn=lambda x: None
        )
        
        self.assertEqual(metrics["pass3_proposed"], 2)
        self.assertEqual(metrics["pass4_proposed"], 1)
