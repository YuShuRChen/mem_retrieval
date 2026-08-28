import unittest
import ast
import tempfile
import shutil
from pathlib import Path

from src.evaluations.benchmarks.longmemeval import (
    LongMemEvalAdapter,
    map_notes_to_sessions_canonical,
)
from tools.longmemeval.raw_loader import load_dataset
from src.evaluations.longmemeval_to_taggraph import map_notes_to_sessions

class TestLongMemEvalAdapterParity(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.fixture_path = Path(__file__).resolve().parent.parent.parent / "fixtures/benchmarks/longmemeval/minimal.json"
        self.adapter = LongMemEvalAdapter()

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_adapter_to_legacy_parity(self):
        # Load legacy cases
        legacy_cases = load_dataset(self.fixture_path)
        self.assertEqual(len(legacy_cases), 2)
        
        # Load adapter cases and queries
        adapter_cases = self.adapter.load_cases(self.fixture_path)
        adapter_queries = self.adapter.load_queries(self.fixture_path)
        
        self.assertEqual(len(adapter_cases), 2)
        self.assertEqual(len(adapter_queries), 2)
        
        for leg, case, query in zip(legacy_cases, adapter_cases, adapter_queries):
            # Check ID mapping
            self.assertEqual(leg.question_id, case.case_id)
            self.assertEqual(leg.question_id, query.case_id)
            self.assertEqual(leg.question_id, query.query_id)
            
            # Check question and answers
            self.assertEqual(leg.question, query.question)
            self.assertEqual(leg.gold_answer, query.gold_answer)
            self.assertEqual(leg.question_type, query.question_type)
            
            # Check answer session IDs
            self.assertEqual(tuple(leg.answer_session_ids), query.relevance.source_ids)
            
            # Check output directory naming parity
            self.assertEqual(leg.question_id, self.adapter.output_case_name(case))
            
            # Check chronological session order
            leg_sorted_sessions = sorted(leg.sessions, key=lambda s: s.as_datetime())
            
            # Group interactions by session_id in the order they occur
            session_order_adapter = []
            for inter in case.interactions:
                if not session_order_adapter or session_order_adapter[-1] != inter.session_id:
                    session_order_adapter.append(inter.session_id)
                    
            leg_session_ids = [s.session_id for s in leg_sorted_sessions]
            self.assertEqual(leg_session_ids, session_order_adapter)

    def test_note_source_mapping_parity(self):
        # 27. Note-Source Mapping Parity Test
        legacy_cases = load_dataset(self.fixture_path)
        adapter_cases = self.adapter.load_cases(self.fixture_path)
        
        leg_case = legacy_cases[0]
        ad_case = adapter_cases[0]
        
        # Create dummy note files in a temporary case dir matching the expected note prefixes
        # e.g., 2026-07-21-001-some_name.md
        case_dir = self.temp_dir / leg_case.question_id
        case_dir.mkdir()
        
        # Create some note files for session-a and session-b
        # Session A: date 2026-07-21, turn 1 (non-empty), turn 2 (empty), turn 3 (non-empty)
        # Session B: date 2026-07-22, turn 1 (non-empty)
        (case_dir / "2026-07-21-001-car.md").write_text("turn 1", encoding="utf-8")
        # turn 2 is skipped/empty, no file written, so next turn gets contiguous ordinal 002
        (case_dir / "2026-07-21-002-tesla.md").write_text("turn 3", encoding="utf-8")
        (case_dir / "2026-07-22-001-back.md").write_text("session-b turn 1", encoding="utf-8")
        
        # Run legacy mapping with compact_v0
        legacy_map = map_notes_to_sessions(leg_case, case_dir, note_identity_version="compact_v0")
        
        # Run canonical mapping
        canonical_map = map_notes_to_sessions_canonical(ad_case, case_dir)
        
        self.assertEqual(legacy_map, canonical_map)
        self.assertEqual(canonical_map.get("2026-07-21-001-car.md"), "session-a")
        self.assertEqual(canonical_map.get("2026-07-21-002-tesla.md"), "session-a")
        self.assertEqual(canonical_map.get("2026-07-22-001-back.md"), "session-c")

    def test_dependency_boundaries(self):
        # 29. Dependency-Boundary Check using AST
        adapter_file = Path(__file__).resolve().parent.parent.parent.parent / "src/evaluations/benchmarks/longmemeval.py"
        self.assertTrue(adapter_file.exists())
        
        with open(adapter_file, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read())
            
        forbidden_prefixes = (
            "src.methods.tag_graph",
            "src.evaluations.atant",
            "src.evaluations.locomo",
            "src.evaluations.offline_eval",
            "src.evaluations.longmemeval_to_taggraph",
            "src.evaluations.ingestion.pipeline_factory",
        )
        
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for prefix in forbidden_prefixes:
                        self.assertFalse(alias.name.startswith(prefix))
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    for prefix in forbidden_prefixes:
                        self.assertFalse(node.module.startswith(prefix))

    def test_canonicalization_system_check(self):
        # 31. Canonicalization System Check
        # Compare flattened interaction sequence loaded through adapter with that consumed by existing ingestion
        legacy_cases = load_dataset(self.fixture_path)
        adapter_cases = self.adapter.load_cases(self.fixture_path)
        
        for leg, case in zip(legacy_cases, adapter_cases):
            # Get legacy flattened turns sequence (matching ingestion sequence)
            leg_flat_turns = []
            leg_sorted_sessions = sorted(leg.sessions, key=lambda s: s.as_datetime())
            day_counters = {}
            for session in leg_sorted_sessions:
                s_date_str = session.as_date().isoformat()
                for t_idx in range(0, len(session.turns), 2):
                    day_counters[s_date_str] = day_counters.get(s_date_str, 0) + 1
                    user_text = session.turns[t_idx].content.strip()
                    assistant_text = session.turns[t_idx+1].content.strip() if t_idx + 1 < len(session.turns) else ""
                    
                    if not user_text:
                        continue
                    leg_flat_turns.append({
                        "case_id": leg.question_id,
                        "session_id": session.session_id,
                        "user_text": user_text,
                        "assistant_text": assistant_text,
                        "note_date": session.as_date(),
                    })
                    
            # Get adapter flattened interactions
            ad_flat_turns = []
            for inter in case.interactions:
                ad_flat_turns.append({
                    "case_id": case.case_id,
                    "session_id": inter.session_id,
                    "user_text": inter.user_text,
                    "assistant_text": inter.assistant_text,
                    "note_date": inter.note_date,
                })
                
            self.assertEqual(len(leg_flat_turns), len(ad_flat_turns))
            for l_turn, a_turn in zip(leg_flat_turns, ad_flat_turns):
                self.assertEqual(l_turn["case_id"], a_turn["case_id"])
                self.assertEqual(l_turn["session_id"], a_turn["session_id"])
                self.assertEqual(l_turn["user_text"], a_turn["user_text"])
                self.assertEqual(l_turn["assistant_text"], a_turn["assistant_text"])
                self.assertEqual(l_turn["note_date"], a_turn["note_date"])
