import unittest
import json
from pathlib import Path
from src.evaluations.benchmarks.locomo import LocomoAdapter

class TestLocomoAdapterParity(unittest.TestCase):
    def setUp(self):
        self.repo_root = Path(__file__).resolve().parent.parent.parent.parent
        self.fixture_path = self.repo_root / "tests/fixtures/benchmarks/locomo/minimal.json"
        self.adapter = LocomoAdapter()

    def test_adapter_to_raw_parity(self):
        # 1. Load raw baseline data
        with open(self.fixture_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
        self.assertEqual(len(raw_data), 1)
        raw_case = raw_data[0]

        # 2. Load adapter data
        cases = self.adapter.load_cases(self.fixture_path)
        self.assertEqual(len(cases), 1)
        case = cases[0]

        # Parity: Conversation ID / sample_id
        self.assertEqual(case.case_id, raw_case["sample_id"])

        # Parity: Speakers
        raw_conv = raw_case["conversation"]
        self.assertEqual(case.metadata["speaker_a"], raw_conv["speaker_a"])
        self.assertEqual(case.metadata["speaker_b"], raw_conv["speaker_b"])

        # Parity: Session Layout and Turn Counts
        session_keys = sorted(
            [k for k in raw_conv.keys() if k.startswith("session_") and not k.endswith("_date_time")],
            key=lambda x: int(x.split("_")[1])
        )
        self.assertEqual(case.metadata["session_count"], len(session_keys))

        # Utterance texts, dia_ids, and speaker order parity
        raw_turns = []
        for s_key in session_keys:
            raw_turns.extend(raw_conv[s_key])

        # Exclude any raw turns that would be skipped (both text and blip caption empty)
        expected_turns = [t for t in raw_turns if (t.get("text") or "").strip() or (t.get("blip_caption") or "").strip()]

        self.assertEqual(len(case.interactions), len(expected_turns))

        for idx, (interaction, raw_turn) in enumerate(zip(case.interactions, expected_turns)):
            self.assertEqual(interaction.user_text, (raw_turn.get("text") or "").strip())
            self.assertEqual(interaction.metadata["speaker"], raw_turn.get("speaker"))
            self.assertEqual(interaction.metadata["dia_id"], raw_turn.get("dia_id"))
            self.assertEqual(interaction.source_id, raw_turn.get("dia_id"))
            
            # BLIP captions parity
            if "blip_caption" in raw_turn:
                self.assertEqual(interaction.metadata["blip_caption"], raw_turn["blip_caption"])
                self.assertTrue(interaction.metadata["multimodal"])
            else:
                self.assertFalse(interaction.metadata["multimodal"])

        # Parity: Queries, answers, categories, evidence IDs
        queries = self.adapter.load_queries(self.fixture_path)
        raw_qas = raw_case["qa"]
        self.assertEqual(len(queries), len(raw_qas))

        for q_idx, (query, raw_qa) in enumerate(zip(queries, raw_qas), start=1):
            self.assertEqual(query.query_id, f"{raw_case['sample_id']}_q{q_idx}")
            self.assertEqual(query.case_id, raw_case["sample_id"])
            self.assertEqual(query.question, raw_qa["question"])
            self.assertEqual(query.gold_answer, raw_qa["answer"])
            self.assertEqual(query.question_type, str(raw_qa["category"]))
            self.assertEqual(query.relevance.evidence_ids, tuple(raw_qa["evidence"]))
            self.assertEqual(query.relevance.source_ids, tuple(raw_qa["evidence"]))
