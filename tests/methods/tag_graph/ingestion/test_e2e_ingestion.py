import unittest
import json
import tempfile
import io
import shutil
from pathlib import Path
from datetime import date
from tools.longmemeval.raw_loader import load_dataset
from src.evaluations.longmemeval_runtime import _process_one_case_impl
from tests.methods.tag_graph.ingestion.test_helpers import ScriptedLLMClient

class TestE2EIngestionAndResume(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.base_out_dir = self.temp_dir / "out"
        self.fixture_path = Path(__file__).parent.parent.parent.parent / "fixtures" / "longmemeval_ingestion" / "minimal_cases.json"
        self.cases = load_dataset(self.fixture_path)
        self.case = self.cases[0]

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_golden_e2e_ingestion_success(self):
        # Program responses for Case 1:
        # Session A Turn 1: Pass 1 (User concepts), Pass 2 (Assistant concepts), Pass 3 (Mapping)
        # Session B Turn 1: Pass 1 (User concepts - empty list)
        # Session C Turn 1: Pass 1 (User concepts), Pass 3 (Mapping)
        # Note: Isolated proposed tags are resolved deterministically by R4 group resolution without Pass 4 LLM calls.
        responses = [
            # Session A Turn 1
            '{"concepts": [{"type": "fact", "category": "what", "content": "bought a concert ticket to see Phoebe Bridgers", "evidence": "bought a concert ticket to see Phoebe Bridgers"}]}',
            '{"concepts": [], "non_memory_tags": [{"tag": "generic_encouragement", "evidence": "That is cool"}]}',
            '{"mappings": [{"candidate_id": "u1", "tag": "concert/ticket_purchase"}]}',
            
            # Session B Turn 1 (Conversational/filler turn, candidate-free)
            '{"concepts": [], "non_memory_tags": [{"tag": "politeness_or_acknowledgement", "evidence": "Thanks for helping me today"}]}',
            
            # Session C Turn 1
            '{"concepts": [{"type": "fact", "category": "what", "content": "checking in for flight to LA", "evidence": "checking in for my flight to LA"}]}',
            '{"mappings": [{"candidate_id": "u1", "tag": "travel/flight_checkin"}]}',
        ]
        
        client = ScriptedLLMClient(responses)
        log_file = io.StringIO()
        
        metrics = _process_one_case_impl(
            case=self.case,
            base_out_dir=self.base_out_dir,
            llm=client,
            provider="mock",
            no_cache=True,
            verbose=False,
            case_idx=None,
            total_cases=None,
            worker_id=None,
            log_file=log_file
        )
        
        # Verify Case Metrics
        self.assertEqual(metrics["question_id"], "test_case_1")
        self.assertEqual(metrics["turns"], 3)
        self.assertEqual(metrics["ontology"], 6) # concert/ticket_purchase, travel/flight_checkin, system/no_memory_worthy_content + category parents

        case_dir = self.base_out_dir / "test_case_1"
        self.assertTrue(case_dir.exists())
        
        # Verify note filenames and contents
        notes = sorted(list(case_dir.glob("*.md")))
        note_names = [n.name for n in notes]
        self.assertIn("ontology.md", note_names)
        
        # Chronological and sequential turn indexing verified by filename numbering
        session_a_notes = list(case_dir.glob("2023-05-20-001-*.md"))
        session_b_notes = list(case_dir.glob("2023-05-20-002-*.md"))
        session_c_notes = list(case_dir.glob("2023-05-21-001-*.md"))
        
        self.assertEqual(len(session_a_notes), 1)
        self.assertEqual(len(session_b_notes), 1)
        self.assertEqual(len(session_c_notes), 1)
        
        session_a_note = session_a_notes[0]
        session_b_note = session_b_notes[0]
        session_c_note = session_c_notes[0]
        
        # Verify candidate-free marker behavior in Session B note
        b_content = session_b_note.read_text(encoding="utf-8")
        self.assertIn("#system/no_memory_worthy_content", b_content)
        
        # Verify ontology content
        ontology_content = (case_dir / "ontology.md").read_text(encoding="utf-8")
        self.assertIn("ticket_purchase", ontology_content)
        self.assertIn("flight_checkin", ontology_content)

    def test_resume_and_partial_failure(self):
        case_dir = self.base_out_dir / "test_case_1"
        
        # 1. Run first ingestion where Session A succeeds, but Session B fails
        responses_run1 = [
            # Session A Turn 1 (Success)
            '{"concepts": [{"type": "fact", "category": "what", "content": "bought a concert ticket to see Phoebe Bridgers", "evidence": "bought a concert ticket to see Phoebe Bridgers"}]}',
            '{"concepts": [], "non_memory_tags": [{"tag": "generic_encouragement", "evidence": "That is cool"}]}',
            '{"mappings": [{"candidate_id": "u1", "tag": "concert/ticket_purchase"}]}',
            
            # Session B Turn 1 (Fails)
            RuntimeError("Simulated LLM network crash on Session B Turn 1")
        ]
        
        client_run1 = ScriptedLLMClient(responses_run1)
        log_file_run1 = io.StringIO()
        
        with self.assertRaises(RuntimeError):
            _process_one_case_impl(
                case=self.case,
                base_out_dir=self.base_out_dir,
                llm=client_run1,
                provider="mock",
                no_cache=True,
                verbose=False,
                case_idx=None,
                total_cases=None,
                worker_id=None,
                log_file=log_file_run1
            )
            
        # Verify Session A note exists on disk
        session_a_notes = list(case_dir.glob("2023-05-20-001-*.md"))
        self.assertEqual(len(session_a_notes), 1)
        
        # Verify Session B note does NOT exist yet
        session_b_notes = list(case_dir.glob("2023-05-20-002-*.md"))
        self.assertEqual(len(session_b_notes), 0)
        
        # 2. Rerun the ingestion.
        # It should skip Session A Turn 1 (making no LLM calls for it) and resume at Session B Turn 1!
        # Thus, the LLM responses program should start immediately with Session B Turn 1!
        responses_run2 = [
            # Session B Turn 1 (Resumes here)
            '{"concepts": [], "non_memory_tags": [{"tag": "politeness_or_acknowledgement", "evidence": "Thanks for helping me today"}]}',
            
            # Session C Turn 1
            '{"concepts": [{"type": "fact", "category": "what", "content": "checking in for flight to LA", "evidence": "checking in for my flight to LA"}]}',
            '{"mappings": [{"candidate_id": "u1", "tag": "travel/flight_checkin"}]}',
        ]
        
        client_run2 = ScriptedLLMClient(responses_run2)
        log_file_run2 = io.StringIO()
        
        metrics = _process_one_case_impl(
            case=self.case,
            base_out_dir=self.base_out_dir,
            llm=client_run2,
            provider="mock",
            no_cache=True,
            verbose=False,
            case_idx=None,
            total_cases=None,
            worker_id=None,
            log_file=log_file_run2
        )
        
        # Verify that run2 successfully processed all remaining turns
        self.assertEqual(metrics["turns"], 3)
        
        session_b_notes = list(case_dir.glob("2023-05-20-002-*.md"))
        self.assertEqual(len(session_b_notes), 1)
        
        session_c_notes = list(case_dir.glob("2023-05-21-001-*.md"))
        self.assertEqual(len(session_c_notes), 1)
        
        # B uses one classified extraction; C uses extraction and mapping.
        # No calls should be made for the already committed Session A turn.
        self.assertEqual(client_run2.call_count, 3)
        
        # Verify the history context for Session B Turn 1 (the first resumed call)
        # It should contain the text of Session A Turn 1, proving that the resume logic
        # correctly reconstructed previous-turn history from the skipped turn!
        first_call = client_run2.calls[0]
        first_prompt = first_call["prompt"]
        
        # The prompt is a formatted string or list of dicts. Let's convert it to string to check context.
        from src.llm.base import format_prompt
        prompt_str = format_prompt(first_prompt)
        
        self.assertIn("I bought a concert ticket to see Phoebe Bridgers.", prompt_str)
        self.assertIn("That is cool!", prompt_str)
