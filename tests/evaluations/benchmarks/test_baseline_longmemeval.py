import unittest
from pathlib import Path
from src.evaluations.longmemeval_loader import load_dataset, Turn, Session
from src.methods.tag_graph.ingestion.validation import remove_format_characters

class TestBaselineLongMemEval(unittest.TestCase):
    def setUp(self):
        self.fixture_path = Path(__file__).resolve().parent.parent.parent / "fixtures/benchmarks/longmemeval/minimal.json"

    def test_dataset_loading(self):
        cases = load_dataset(self.fixture_path)
        self.assertEqual(len(cases), 2)
        
        case1 = cases[0]
        self.assertEqual(case1.question_id, "case-lme-001")
        self.assertEqual(case1.question_type, "multi-session-user")
        self.assertEqual(case1.question, "What color is the Tesla and where is Jon planning to visit?")
        self.assertEqual(case1.gold_answer, "The Tesla is blue and Jon is planning to visit Seattle.")
        self.assertEqual(len(case1.sessions), 3)
        self.assertEqual(case1.answer_session_ids, ["session-a", "session-b"])

        case2 = cases[1]
        self.assertEqual(case2.question_id, "case-lme-002")
        self.assertEqual(case2.question_type, "single-session-user")
        self.assertEqual(case2.gold_answer, "Portland and books")

    def test_session_datetime_sorting(self):
        cases = load_dataset(self.fixture_path)
        case1 = cases[0]
        
        # Verify original order in JSON
        self.assertEqual(case1.sessions[0].session_id, "session-b")
        self.assertEqual(case1.sessions[1].session_id, "session-a")
        self.assertEqual(case1.sessions[2].session_id, "session-c")

        # Sort by datetime (chronological sorting behavior in converter)
        sorted_sessions = sorted(case1.sessions, key=lambda s: s.as_datetime())
        self.assertEqual(sorted_sessions[0].session_id, "session-a")
        self.assertEqual(sorted_sessions[1].session_id, "session-b")
        self.assertEqual(sorted_sessions[2].session_id, "session-c")

        # Test same-date session behavior (session-a and session-b are same date, different times)
        self.assertEqual(sorted_sessions[0].as_date(), sorted_sessions[1].as_date())
        self.assertLess(sorted_sessions[0].as_datetime(), sorted_sessions[1].as_datetime())

    def test_turn_pairing_and_skips(self):
        cases = load_dataset(self.fixture_path)
        case1 = cases[0]
        sorted_sessions = sorted(case1.sessions, key=lambda s: s.as_datetime())

        # session-a turns pairing, skips, empty user turn
        # turns: [user: "Hey, I bought a new car today", assistant: "Congratulations...", user: "", assistant: "", user: "It's a blue Tesla", assistant: "Great choice"]
        session_a = sorted_sessions[0]
        self.assertEqual(len(session_a.turns), 6)
        
        pairs = []
        for t_idx in range(0, len(session_a.turns), 2):
            user_turn = session_a.turns[t_idx]
            assistant_turn = session_a.turns[t_idx + 1] if t_idx + 1 < len(session_a.turns) else None
            
            user_text = remove_format_characters(user_turn.content).strip()
            assistant_text = remove_format_characters(assistant_turn.content).strip() if assistant_turn else ""
            
            if not user_text:
                continue # empty user message skipped
            pairs.append((user_text, assistant_text))
            
        self.assertEqual(len(pairs), 2)
        self.assertEqual(pairs[0], ("Hey, I bought a new car today.", "Congratulations! What kind of car did you get?"))
        self.assertEqual(pairs[1], ("It's a blue Tesla.", "Great choice."))

        # session-c turns pairing, odd final turn with no assistant
        session_c = sorted_sessions[2]
        self.assertEqual(len(session_c.turns), 1)
        
        c_pairs = []
        for t_idx in range(0, len(session_c.turns), 2):
            user_turn = session_c.turns[t_idx]
            assistant_turn = session_c.turns[t_idx + 1] if t_idx + 1 < len(session_c.turns) else None
            
            user_text = remove_format_characters(user_turn.content).strip()
            assistant_text = remove_format_characters(assistant_turn.content).strip() if assistant_turn else ""
            c_pairs.append((user_text, assistant_text))
            
        self.assertEqual(len(c_pairs), 1)
        self.assertEqual(c_pairs[0], ("I am back from my trip.", ""))
