import unittest
import json
from pathlib import Path

class TestBaselineLoCoMo(unittest.TestCase):
    def setUp(self):
        self.fixture_path = Path(__file__).resolve().parent.parent.parent / "fixtures/benchmarks/locomo/minimal.json"

    def test_json_loading(self):
        with open(self.fixture_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(len(data), 1)
        
        case = data[0]
        self.assertEqual(case["sample_id"], "conv-30")

    def test_speakers_and_conversation_grouping(self):
        with open(self.fixture_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        case = data[0]
        conv = case["conversation"]

        self.assertEqual(conv["speaker_a"], "Jon")
        self.assertEqual(conv["speaker_b"], "Gina")

        # Verify session groupings and dates
        self.assertEqual(conv["session_1_date_time"], "4:04 pm on 20 January, 2023")
        self.assertEqual(conv["session_2_date_time"], "2:32 pm on 29 January, 2023")

        # Verify turn attributes and content
        session_1 = conv["session_1"]
        self.assertEqual(len(session_1), 5)
        self.assertEqual(session_1[0]["speaker"], "Gina")
        self.assertEqual(session_1[0]["dia_id"], "D1:1")
        self.assertEqual(session_1[0]["text"], "Hey Jon! Good to see you. What's up? Anything new?")

    def test_questions_answers_and_evidence(self):
        with open(self.fixture_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        case = data[0]
        qa = case["qa"]

        self.assertEqual(len(qa), 2)
        
        # Evidence-backed question
        self.assertEqual(qa[0]["question"], "When did Jon lose his job as a banker?")
        self.assertEqual(qa[0]["answer"], "19 January, 2023")
        self.assertEqual(qa[0]["evidence"], ["D1:2"])
        self.assertEqual(qa[0]["category"], 2)

        # Multi-evidence-backed question
        self.assertEqual(qa[1]["question"], "How do Jon and Gina both like to destress?")
        self.assertEqual(qa[1]["answer"], "by dancing")
        self.assertEqual(qa[1]["evidence"], ["D1:7", "D1:6"])
        self.assertEqual(qa[1]["category"], 4)

    def test_unusual_multimodal_shape(self):
        with open(self.fixture_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        case = data[0]
        session_2 = case["conversation"]["session_2"]

        # First turn in session 2 has multimodal fields
        turn = session_2[0]
        self.assertEqual(turn["speaker"], "Gina")
        self.assertEqual(turn["dia_id"], "D2:1")
        self.assertIn("blip_caption", turn)
        self.assertEqual(turn["blip_caption"], "a photo of a clothing store with a variety of clothes on display")
        self.assertTrue(turn.get("re-download"))
