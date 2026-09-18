import unittest
import json
import ast
from datetime import date, datetime
from pathlib import Path
from typing import Mapping, Any

from src.evaluations.benchmarking import (
    BenchmarkInteraction,
    BenchmarkCase,
    BenchmarkQuery,
    RelevanceAnnotation,
    RetrievedNote,
)
from src.benchmarks.contracts import (
    QueryEvaluationResult,
    EvaluationCaseResult,
)
from src.ingestion.contracts import (
    InteractionIngestionResult,
    IngestionCaseResult,
)

class TestBenchmarkingContracts(unittest.TestCase):
    def test_dependency_boundaries(self):
        # 18. Add Dependency-Boundary Tests
        contracts_file = Path(__file__).resolve().parent.parent.parent.parent / "src/benchmarks/contracts.py"
        self.assertTrue(contracts_file.exists())
        
        with open(contracts_file, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read())
            
        forbidden_prefixes = ("src.methods", "src.evaluations", "methods", "evaluations")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for prefix in forbidden_prefixes:
                        self.assertFalse(
                            alias.name.startswith(prefix),
                            f"Forbidden import in contracts.py: {alias.name}"
                        )
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    for prefix in forbidden_prefixes:
                        self.assertFalse(
                            node.module.startswith(prefix),
                            f"Forbidden import in contracts.py: from {node.module} import ..."
                        )

    def test_benchmark_interaction(self):
        occurred = datetime(2026, 7, 21, 10, 0)
        n_date = date(2026, 7, 21)
        
        # Standard user-assistant interaction with note_ordinal
        inter = BenchmarkInteraction(
            interaction_id="turn-001",
            source_id="session-a",
            user_text="Hello",
            assistant_text="Hi",
            occurred_at=occurred,
            note_date=n_date,
            session_id="session-a",
            note_ordinal=3,
            metadata={"speaker": "Gina"}
        )
        
        self.assertEqual(inter.interaction_id, "turn-001")
        self.assertEqual(inter.user_text, "Hello")
        self.assertEqual(inter.assistant_text, "Hi")
        self.assertEqual(inter.occurred_at, occurred)
        self.assertEqual(inter.note_date, n_date)
        self.assertEqual(inter.session_id, "session-a")
        self.assertEqual(inter.note_ordinal, 3)
        self.assertEqual(inter.metadata.get("speaker"), "Gina")
        
        # User-only interaction (absent ordinal defaults to None)
        inter_user = BenchmarkInteraction(
            interaction_id="turn-002",
            source_id="session-b",
            user_text="Only user text",
            assistant_text="",
            occurred_at=occurred,
            note_date=n_date
        )
        self.assertEqual(inter_user.assistant_text, "")
        self.assertIsNone(inter_user.note_ordinal)
        
        # Validation of positive note_ordinal
        with self.assertRaises(ValueError):
            BenchmarkInteraction(
                interaction_id="turn-bad",
                source_id="s",
                user_text="u",
                assistant_text="a",
                occurred_at=occurred,
                note_date=n_date,
                note_ordinal=0
            )
            
        with self.assertRaises(ValueError):
            BenchmarkInteraction(
                interaction_id="turn-bad",
                source_id="s",
                user_text="u",
                assistant_text="a",
                occurred_at=occurred,
                note_date=n_date,
                note_ordinal=-5
            )

        # Frozen field assignment rejection
        with self.assertRaises(Exception):
            inter.user_text = "Mutated"

    def test_benchmark_case(self):
        inter1 = BenchmarkInteraction(
            interaction_id="turn-001",
            source_id="session-a",
            user_text="A",
            assistant_text="B",
            occurred_at=datetime(2026, 7, 21, 10, 0),
            note_date=date(2026, 7, 21)
        )
        inter2 = BenchmarkInteraction(
            interaction_id="turn-002",
            source_id="session-a",
            user_text="C",
            assistant_text="D",
            occurred_at=datetime(2026, 7, 21, 10, 5),
            note_date=date(2026, 7, 21)
        )
        
        case = BenchmarkCase(
            benchmark="longmemeval",
            case_id="case-1",
            display_name="Case One",
            interactions=(inter1, inter2),
            metadata={"category": "test"}
        )
        
        self.assertEqual(case.benchmark, "longmemeval")
        self.assertEqual(case.case_id, "case-1")
        self.assertEqual(case.display_name, "Case One")
        self.assertEqual(case.interactions, (inter1, inter2))
        self.assertEqual(case.metadata.get("category"), "test")
        
        # Verify tuple ordering is preserved and not auto-reordered
        self.assertEqual(case.interactions[0], inter1)
        self.assertEqual(case.interactions[1], inter2)

    def test_relevance_annotation(self):
        anno = RelevanceAnnotation(
            source_ids=("session-a", "session-b"),
            expected_substrings=("blue Tesla", "Phoebe Bridgers"),
            evidence_ids=("D1:2", "D1:6"),
            metadata={"original_key": "val"}
        )
        
        self.assertEqual(anno.source_ids, ("session-a", "session-b"))
        self.assertEqual(anno.expected_substrings, ("blue Tesla", "Phoebe Bridgers"))
        self.assertEqual(anno.evidence_ids, ("D1:2", "D1:6"))
        self.assertEqual(anno.metadata.get("original_key"), "val")

    def test_benchmark_query(self):
        anno = RelevanceAnnotation(source_ids=("session-a",))
        query = BenchmarkQuery(
            benchmark="longmemeval",
            query_id="q-1",
            case_id="case-1",
            question="What color is the Tesla?",
            gold_answer="blue",
            question_type="multi-session-user",
            relevance=anno,
            metadata={"depth": 3}
        )
        
        self.assertEqual(query.benchmark, "longmemeval")
        self.assertEqual(query.query_id, "q-1")
        self.assertEqual(query.question, "What color is the Tesla?")
        self.assertEqual(query.gold_answer, "blue")
        self.assertEqual(query.question_type, "multi-session-user")
        self.assertEqual(query.relevance, anno)
        self.assertEqual(query.metadata.get("depth"), 3)

    def test_retrieved_note(self):
        p = Path("test_note.md")
        note = RetrievedNote(
            filename="test_note.md",
            path=p,
            rank=1,
            score=0.95,
            text="Note content",
            source_id="session-a",
            metadata={"db_id": 42}
        )
        
        self.assertEqual(note.filename, "test_note.md")
        self.assertEqual(note.path, p)
        self.assertEqual(note.rank, 1)
        self.assertEqual(note.score, 0.95)
        self.assertEqual(note.text, "Note content")
        self.assertEqual(note.source_id, "session-a")
        
        # Test 1-based rank validation
        with self.assertRaises(ValueError):
            RetrievedNote(
                filename="test.md",
                path=p,
                rank=0,
                score=0.5,
                text="content"
            )

    def test_ingestion_results(self):
        inter_res = InteractionIngestionResult(
            interaction_id="turn-001",
            note_path=Path("out/turn.md"),
            skipped_existing=False,
            memory_worthy=True,
            stage_status={"user_concepts": "LIVE"},
            metrics={"user_concepts_count": 2}
        )
        
        case_res = IngestionCaseResult(
            source="longmemeval",
            case_id="case-1",
            output_dir=Path("out"),
            interactions=(inter_res,),
            processed_count=1,
            skipped_count=0,
            failed_count=0,
            metrics={"total_tags": 5}
        )
        
        self.assertEqual(case_res.source, "longmemeval")
        self.assertEqual(case_res.interactions[0], inter_res)
        self.assertEqual(case_res.processed_count, 1)

    def test_evaluation_results(self):
        note = RetrievedNote(
            filename="test.md",
            path=Path("test.md"),
            rank=1,
            score=0.9,
            text="content"
        )
        query_res = QueryEvaluationResult(
            benchmark="longmemeval",
            case_id="case-1",
            query_id="q-1",
            question_type="multi-session-user",
            question="What is this?",
            gold_answer="A test",
            predicted_answer="A test",
            reciprocal_rank=1.0,
            hit_at={1: 1.0, 5: 1.0},
            recall_at={1: 1.0, 5: 1.0},
            answer_f1=1.0,
            answer_exact_match=1.0,
            retrieved_notes=(note,),
            relevance_flags=(True,),
            error=None
        )
        
        case_res = EvaluationCaseResult(
            benchmark="longmemeval",
            case_id="case-1",
            queries=(query_res,),
            metrics={"mrr": 1.0}
        )
        
        self.assertEqual(case_res.queries[0], query_res)
        self.assertEqual(case_res.metrics.get("mrr"), 1.0)

    def test_metadata_default_isolation(self):
        # 11. Avoid Shared Mutable Defaults
        inter1 = BenchmarkInteraction(
            interaction_id="t1", source_id="s1", user_text="A", assistant_text="B",
            occurred_at=datetime.now(), note_date=date.today()
        )
        inter2 = BenchmarkInteraction(
            interaction_id="t2", source_id="s2", user_text="C", assistant_text="D",
            occurred_at=datetime.now(), note_date=date.today()
        )
        
        # Modify metadata dictionary of inter1
        self.assertEqual(inter1.metadata, {})
        self.assertEqual(inter2.metadata, {})
        self.assertIsNot(inter1.metadata, inter2.metadata)
        
        case1 = BenchmarkCase(benchmark="locomo", case_id="c1", display_name="C1")
        case2 = BenchmarkCase(benchmark="locomo", case_id="c2", display_name="C2")
        self.assertIsNot(case1.metadata, case2.metadata)
        self.assertIsInstance(case1.interactions, tuple)

    def test_longmemeval_fixture_representation(self):
        # 19. LongMemEval Representation Test
        fixture_path = Path(__file__).resolve().parent.parent.parent / "fixtures/benchmarks/longmemeval/minimal.json"
        with open(fixture_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            
        case_data = data[0]
        
        # Build canonical interaction objects
        interactions = []
        turn_id_counter = 0
        for session_idx, (session_id, date_str, turns) in enumerate(zip(
            case_data["haystack_session_ids"],
            case_data["haystack_dates"],
            case_data["haystack_sessions"]
        )):
            # Parse datetime
            # e.g. "2026/07/21 (Tue) 14:00" -> datetime(2026, 7, 21, 14, 0)
            dt_part = date_str.split(" (")[0] + " " + date_str.split(") ")[1]
            dt = datetime.strptime(dt_part, "%Y/%m/%d %H:%M")
            n_date = dt.date()
            
            for t_idx in range(0, len(turns), 2):
                user_text = turns[t_idx]["content"]
                assistant_text = turns[t_idx+1]["content"] if t_idx + 1 < len(turns) else ""
                
                turn_id_counter += 1
                inter = BenchmarkInteraction(
                    interaction_id=f"turn-{turn_id_counter:03d}",
                    source_id=session_id,
                    user_text=user_text,
                    assistant_text=assistant_text,
                    occurred_at=dt,
                    note_date=n_date,
                    session_id=session_id,
                    metadata={
                        "original_role": turns[t_idx]["role"],
                        "session_index": session_idx
                    }
                )
                interactions.append(inter)
                
        case = BenchmarkCase(
            benchmark="longmemeval",
            case_id=case_data["question_id"],
            display_name=case_data["question_id"],
            interactions=tuple(interactions)
        )
        
        relevance = RelevanceAnnotation(
            source_ids=tuple(case_data["answer_session_ids"])
        )
        
        query = BenchmarkQuery(
            benchmark="longmemeval",
            query_id=case_data["question_id"] + "_q",
            case_id=case_data["question_id"],
            question=case_data["question"],
            gold_answer=case_data["answer"],
            question_type=case_data["question_type"],
            relevance=relevance
        )
        
        self.assertEqual(case.case_id, "case-lme-001")
        self.assertEqual(len(case.interactions), 5)
        self.assertEqual(query.relevance.source_ids, ("session-a", "session-b"))

    def test_atant_fixture_representation(self):
        # 19. ATANT Representation Test
        fixture_path = Path(__file__).resolve().parent.parent.parent / "fixtures/benchmarks/atant/minimal.jsonl"
        with open(fixture_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
            
        story_data = json.loads(lines[0])
        
        interactions = []
        for b in story_data["batches"]:
            user_input = b["user_input"]
            # ATANT batches are user-only
            assistant_input = ""
            
            # Synthesize absolute datetime anchored at 2026-01-05
            occurred_at = datetime(2026, 1, 5, 9, 0)
            note_date = occurred_at.date()
            
            inter = BenchmarkInteraction(
                interaction_id=f"batch-{b['batch']}",
                source_id=f"story_{story_data['story_id']}_batch_{b['batch']}",
                user_text=user_input,
                assistant_text=assistant_input,
                occurred_at=occurred_at,
                note_date=note_date,
                session_id=str(story_data["story_id"]),
                metadata={
                    "original_relative_time": b["time"],
                    "batch_number": b["batch"]
                }
            )
            interactions.append(inter)
            
        case = BenchmarkCase(
            benchmark="atant",
            case_id=f"story_{story_data['story_id']}",
            display_name=story_data["story_name"],
            interactions=tuple(interactions)
        )
        
        queries = []
        for q in story_data["questions"]:
            relevance = RelevanceAnnotation(
                expected_substrings=tuple(q["expected_contains"])
            )
            query = BenchmarkQuery(
                benchmark="atant",
                query_id=q["question_id"],
                case_id=case.case_id,
                question=q["question"],
                gold_answer=q["expected_contains"][0],
                question_type="story_question",
                relevance=relevance
            )
            queries.append(query)
            
        self.assertEqual(case.case_id, "story_1")
        self.assertEqual(len(case.interactions), 7)
        self.assertEqual(queries[0].relevance.expected_substrings, ("chess",))

    def test_locomo_fixture_representation(self):
        # 19. LoCoMo Representation Test using the real Phase 0 fixture
        fixture_path = Path(__file__).resolve().parent.parent.parent / "fixtures/benchmarks/locomo/minimal.json"
        with open(fixture_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            
        case_data = data[0]
        
        interactions = []
        conv = case_data["conversation"]
        
        # Turn processing
        session_1 = conv["session_1"]
        dt = datetime.strptime("2023-01-20 16:04:00", "%Y-%m-%d %H:%M:%S")
        
        for idx in range(len(session_1)):
            turn = session_1[idx]
            speaker = turn["speaker"]
            
            inter = BenchmarkInteraction(
                interaction_id=turn["dia_id"],
                source_id=turn["dia_id"],
                user_text=turn["text"],
                assistant_text="",
                occurred_at=dt,
                note_date=dt.date(),
                session_id="session_1",
                metadata={
                    "speaker": speaker,
                    "dia_id": turn["dia_id"],
                    "blip_caption": turn.get("blip_caption")
                }
            )
            interactions.append(inter)
            
        case = BenchmarkCase(
            benchmark="locomo",
            case_id=case_data["sample_id"],
            display_name=case_data["sample_id"],
            interactions=tuple(interactions)
        )
        
        # Verify query construction
        qa = case_data["qa"][0]
        relevance = RelevanceAnnotation(
            evidence_ids=tuple(qa["evidence"])
        )
        
        query = BenchmarkQuery(
            benchmark="locomo",
            query_id=case_data["sample_id"] + "_q1",
            case_id=case.case_id,
            question=qa["question"],
            gold_answer=qa["answer"],
            question_type=str(qa["category"]),
            relevance=relevance
        )
        
        self.assertEqual(case.case_id, "conv-30")
        self.assertEqual(query.relevance.evidence_ids, ("D1:2",))

    def test_fake_adapter_integration(self):
        # Local fake adapter that implements the protocol with benchmark-specific relevance checks
        class BenchmarkFakeAdapter:
            name = "test_fake"
            
            def load_cases(self, p, **kw): return []
            def load_queries(self, p, **kw): return []
            def output_case_name(self, c): return c.display_name
            
            def is_relevant(self, query: BenchmarkQuery, note: RetrievedNote) -> bool:
                if query.benchmark == "longmemeval":
                    return note.source_id in query.relevance.source_ids
                elif query.benchmark == "atant":
                    return all(sub in note.text for sub in query.relevance.expected_substrings)
                elif query.benchmark == "locomo":
                    return note.source_id in query.relevance.evidence_ids
                return False
                
            def gold_relevance_count(self, query: BenchmarkQuery) -> int | None:
                if query.benchmark == "longmemeval":
                    return len(query.relevance.source_ids)
                elif query.benchmark == "locomo":
                    return len(query.relevance.evidence_ids)
                return 1
                
            def result_metadata(self, query: BenchmarkQuery) -> Mapping[str, Any]:
                return {"question_type": query.question_type}
                
        adapter = BenchmarkFakeAdapter()
        
        # Test LongMemEval relevance shape
        lme_query = BenchmarkQuery(
            benchmark="longmemeval",
            query_id="q1",
            case_id="c1",
            question="What color?",
            gold_answer="blue",
            relevance=RelevanceAnnotation(source_ids=("session-a", "session-b"))
        )
        note_match = RetrievedNote(filename="1.md", path=Path("1.md"), rank=1, score=0.9, text="some text", source_id="session-a")
        note_miss = RetrievedNote(filename="2.md", path=Path("2.md"), rank=2, score=0.8, text="other text", source_id="session-c")
        
        self.assertTrue(adapter.is_relevant(lme_query, note_match))
        self.assertFalse(adapter.is_relevant(lme_query, note_miss))
        self.assertEqual(adapter.gold_relevance_count(lme_query), 2)
        
        # Test ATANT relevance shape
        atant_query = BenchmarkQuery(
            benchmark="atant",
            query_id="q1",
            case_id="c1",
            question="What hobby?",
            gold_answer="chess",
            relevance=RelevanceAnnotation(expected_substrings=("chess", "hobby"))
        )
        atant_note_match = RetrievedNote(filename="1.md", path=Path("1.md"), rank=1, score=0.9, text="I started my new hobby of playing chess.")
        atant_note_miss = RetrievedNote(filename="2.md", path=Path("2.md"), rank=2, score=0.8, text="I bought a board.")
        
        self.assertTrue(adapter.is_relevant(atant_query, atant_note_match))
        self.assertFalse(adapter.is_relevant(atant_query, atant_note_miss))
        
        # Test LoCoMo relevance shape
        locomo_query = BenchmarkQuery(
            benchmark="locomo",
            query_id="q1",
            case_id="c1",
            question="When banker job?",
            gold_answer="19 Jan",
            relevance=RelevanceAnnotation(evidence_ids=("D1:2",))
        )
        locomo_note_match = RetrievedNote(filename="1.md", path=Path("1.md"), rank=1, score=0.9, text="job loss", source_id="D1:2")
        locomo_note_miss = RetrievedNote(filename="2.md", path=Path("2.md"), rank=2, score=0.8, text="hello", source_id="D1:1")
        
        self.assertTrue(adapter.is_relevant(locomo_query, locomo_note_match))
        self.assertFalse(adapter.is_relevant(locomo_query, locomo_note_miss))
        self.assertEqual(adapter.gold_relevance_count(locomo_query), 1)

