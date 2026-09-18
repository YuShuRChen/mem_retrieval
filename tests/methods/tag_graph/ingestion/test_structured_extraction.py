"""Unit tests for Stage 2 deterministic fact recognition and overlap resolution."""

import unittest
from decimal import Decimal

from src.methods.tag_graph.ingestion.structured_extraction import (
    extract_structured_facts,
)
from src.methods.tag_graph.ingestion.structured_facts import (
    StructuredFactKind,
    StructuredFactSource,
    validate_structured_fact,
)


class TestStage2StructuredExtraction(unittest.TestCase):
    def test_1_positive_extractions(self):
        # Money
        facts = extract_structured_facts("The plan costs $95 per month.", StructuredFactSource.USER)
        self.assertEqual(len(facts), 1)
        f = facts[0]
        self.assertEqual(f.kind, StructuredFactKind.MONEY)
        self.assertEqual(f.evidence, "$95 per month")
        self.assertEqual(f.normalized["amount"], Decimal("95"))
        self.assertEqual(f.normalized["currency"], "USD")
        self.assertEqual(f.normalized["period"], "month")

        # Count
        facts = extract_structured_facts("We're building three houses.", StructuredFactSource.USER)
        self.assertEqual(len(facts), 1)
        f = facts[0]
        self.assertEqual(f.kind, StructuredFactKind.COUNT)
        self.assertEqual(f.evidence, "three houses")
        self.assertEqual(f.normalized["value"], 3)
        self.assertEqual(f.normalized["object"], "house")

        # Time range
        facts = extract_structured_facts("The shift is from 8am to 12pm.", StructuredFactSource.USER)
        self.assertEqual(len(facts), 1)
        f = facts[0]
        self.assertEqual(f.kind, StructuredFactKind.TIME_RANGE)
        self.assertEqual(f.evidence, "8am to 12pm")
        self.assertEqual(f.normalized["start_hour"], 8)
        self.assertEqual(f.normalized["end_hour"], 12)

        # Frequency
        facts = extract_structured_facts("I exercise three times a week.", StructuredFactSource.USER)
        self.assertEqual(len(facts), 1)
        f = facts[0]
        self.assertEqual(f.kind, StructuredFactKind.FREQUENCY)
        self.assertEqual(f.evidence, "three times a week")
        self.assertEqual(f.normalized["count"], Decimal("3"))
        self.assertEqual(f.normalized["period"], "week")

        # Dimensions
        facts = extract_structured_facts("The bed is 4 feet by 8 feet.", StructuredFactSource.USER)
        self.assertEqual(len(facts), 1)
        f = facts[0]
        self.assertEqual(f.kind, StructuredFactKind.DIMENSIONS)
        self.assertEqual(f.evidence, "4 feet by 8 feet")
        self.assertEqual(f.normalized["values"], (Decimal("4"), Decimal("8")))
        self.assertEqual(f.normalized["unit"], "foot")

    def test_2_multiple_independent_facts(self):
        text = "It costs $95 per month and lasts 10 minutes."
        facts = extract_structured_facts(text, StructuredFactSource.USER)
        self.assertEqual([f.kind for f in facts], [StructuredFactKind.MONEY, StructuredFactKind.DURATION])

    def test_3_overlap_suppression(self):
        # Time range suppresses component times
        facts = extract_structured_facts("8am to 12pm", StructuredFactSource.USER)
        self.assertEqual([f.kind for f in facts], [StructuredFactKind.TIME_RANGE])

        # Dimensions suppresses component measurements
        facts = extract_structured_facts("4 feet by 8 feet", StructuredFactSource.USER)
        self.assertEqual([f.kind for f in facts], [StructuredFactKind.DIMENSIONS])

        # Frequency suppresses component count/duration
        facts = extract_structured_facts("3 times per week", StructuredFactSource.USER)
        self.assertEqual([f.kind for f in facts], [StructuredFactKind.FREQUENCY])

    def test_4_bare_number_and_model_rejection(self):
        self.assertEqual(extract_structured_facts("7", StructuredFactSource.USER), ())
        self.assertEqual(extract_structured_facts("the answer is 3", StructuredFactSource.USER), ())
        self.assertEqual(extract_structured_facts("version 12", StructuredFactSource.USER), ())
        self.assertEqual(extract_structured_facts("GPT-5", StructuredFactSource.USER), ())
        self.assertEqual(extract_structured_facts("iPhone 15", StructuredFactSource.USER), ())

    def test_5_exact_evidence_spans(self):
        text = "I paid $95 for 4 pounds of coffee on January 15, 2026."
        facts = extract_structured_facts(text, StructuredFactSource.USER)
        self.assertTrue(len(facts) >= 3)
        for f in facts:
            validate_structured_fact(f)
            self.assertEqual(text[f.start:f.end], f.evidence)

    def test_6_source_provenance_and_determinism(self):
        text = "Meeting is from 8am to 12pm."
        u_facts = extract_structured_facts(text, StructuredFactSource.USER)
        a_facts = extract_structured_facts(text, StructuredFactSource.ASSISTANT)

        self.assertEqual(len(u_facts), 1)
        self.assertEqual(len(a_facts), 1)
        self.assertEqual(u_facts[0].source, StructuredFactSource.USER)
        self.assertEqual(a_facts[0].source, StructuredFactSource.ASSISTANT)
        self.assertEqual(u_facts[0].normalized, a_facts[0].normalized)

        # Determinism across multiple calls
        self.assertEqual(extract_structured_facts(text, StructuredFactSource.USER), u_facts)

    def test_stage_2_completion_criterion(self):
        text = (
            "The membership costs $95 per month, "
            "classes run from 8am to 12pm, "
            "and I attend three times a week."
        )

        facts = extract_structured_facts(
            text,
            StructuredFactSource.USER,
        )

        self.assertEqual(
            [fact.kind for fact in facts],
            [
                StructuredFactKind.MONEY,
                StructuredFactKind.TIME_RANGE,
                StructuredFactKind.FREQUENCY,
            ],
        )

        for fact in facts:
            validate_structured_fact(fact)
            self.assertEqual(text[fact.start:fact.end], fact.evidence)


if __name__ == "__main__":
    unittest.main()
