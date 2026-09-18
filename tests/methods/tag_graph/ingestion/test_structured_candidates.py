"""Unit tests for Stage 3 conversion of structured facts into ingestion candidates."""

import unittest
from decimal import Decimal
from types import MappingProxyType

from src.methods.tag_graph.ingestion.structured_candidates import (
    structured_facts_to_candidates,
)
from src.methods.tag_graph.ingestion.structured_extraction import (
    extract_structured_facts,
)
from src.methods.tag_graph.ingestion.structured_facts import (
    StructuredFact,
    StructuredFactKind,
    StructuredFactSource,
)


class TestStage3StructuredCandidates(unittest.TestCase):
    def test_1_money_conversion(self):
        fact = StructuredFact(
            kind=StructuredFactKind.MONEY,
            source=StructuredFactSource.USER,
            content="$95 per month",
            evidence="$95 per month",
            start=0,
            end=13,
            normalized=MappingProxyType({
                "amount": Decimal("95"),
                "currency": "USD",
                "period": "month",
            }),
        )
        res = structured_facts_to_candidates([fact])
        cands = res.candidates
        self.assertEqual(len(cands), 1)
        c = cands[0]
        self.assertEqual(c["id"], "du1")
        self.assertEqual(c["type"], "fact")
        self.assertEqual(c["category"], "what")
        self.assertEqual(c["content"], "$95 per month")
        self.assertEqual(c["evidence"], "$95 per month")

    def test_2_time_range_conversion(self):
        fact = StructuredFact(
            kind=StructuredFactKind.TIME_RANGE,
            source=StructuredFactSource.USER,
            content="08:00 to 12:00",
            evidence="8am to 12pm",
            start=0,
            end=11,
            normalized=MappingProxyType({
                "start_hour": 8,
                "start_minute": 0,
                "end_hour": 12,
                "end_minute": 0,
            }),
        )
        res = structured_facts_to_candidates([fact])
        c = res.candidates[0]
        self.assertEqual(c["id"], "du1")
        self.assertEqual(c["type"], "temporal")
        self.assertEqual(c["category"], "when")

    def test_3_frequency_conversion(self):
        fact = StructuredFact(
            kind=StructuredFactKind.FREQUENCY,
            source=StructuredFactSource.USER,
            content="3 times per week",
            evidence="three times a week",
            start=0,
            end=18,
            normalized=MappingProxyType({
                "count": Decimal("3"),
                "period": "week",
            }),
        )
        res = structured_facts_to_candidates([fact])
        c = res.candidates[0]
        self.assertEqual(c["type"], "temporal")
        self.assertEqual(c["category"], "when")

    def test_4_count_conversion(self):
        fact = StructuredFact(
            kind=StructuredFactKind.COUNT,
            source=StructuredFactSource.USER,
            content="3 houses",
            evidence="three houses",
            start=0,
            end=12,
            normalized=MappingProxyType({"value": 3, "object": "house"}),
        )
        res = structured_facts_to_candidates([fact])
        c = res.candidates[0]
        self.assertEqual(c["type"], "fact")
        self.assertEqual(c["category"], "what")

    def test_5_source_specific_ids(self):
        ufact = StructuredFact(
            kind=StructuredFactKind.MONEY,
            source=StructuredFactSource.USER,
            content="$95 per month",
            evidence="$95 per month",
            start=0,
            end=13,
            normalized=MappingProxyType({"amount": Decimal("95"), "currency": "USD", "period": "month"}),
        )
        afact = StructuredFact(
            kind=StructuredFactKind.DURATION,
            source=StructuredFactSource.ASSISTANT,
            content="10 minutes",
            evidence="10 minutes",
            start=0,
            end=10,
            normalized=MappingProxyType({"value": Decimal("10"), "unit": "minute"}),
        )

        res = structured_facts_to_candidates([ufact, afact])
        cands = res.candidates
        self.assertEqual(cands[0]["id"], "du1")
        self.assertEqual(cands[1]["id"], "da1")

    def test_6_provenance_round_trip_and_exact_evidence(self):
        fact = StructuredFact(
            kind=StructuredFactKind.MEASUREMENT,
            source=StructuredFactSource.USER,
            content="4 pounds",
            evidence="4 pounds",
            start=5,
            end=13,
            normalized=MappingProxyType({"value": Decimal("4"), "unit": "pound", "dimension": "mass"}),
        )
        res = structured_facts_to_candidates([fact])
        c = res.candidates[0]
        self.assertEqual(c["evidence"], fact.evidence)
        retrieved_fact = res.fact_by_candidate_id[c["id"]]
        self.assertEqual(retrieved_fact, fact)

    def test_stage_3_completion_criterion(self):
        text = "Membership is $95 per month and classes run from 8am to 12pm."

        facts = extract_structured_facts(
            text,
            StructuredFactSource.USER,
        )

        res = structured_facts_to_candidates(facts)
        candidates = res.candidates

        self.assertEqual(len(candidates), 2)
        self.assertEqual(
            candidates[0],
            {
                "id": "du1",
                "type": "fact",
                "category": "what",
                "content": "$95 per month",
                "evidence": "$95 per month",
            },
        )
        self.assertEqual(
            candidates[1],
            {
                "id": "du2",
                "type": "temporal",
                "category": "when",
                "content": "08:00 to 12:00",
                "evidence": "8am to 12pm",
            },
        )

        self.assertEqual(res.fact_by_candidate_id["du1"], facts[0])
        self.assertEqual(res.fact_by_candidate_id["du2"], facts[1])

    def test_7_invalid_source_raises_value_error(self):
        fact = StructuredFact(
            kind=StructuredFactKind.MONEY,
            source="bogus",
            content="$95 per month",
            evidence="$95 per month",
            start=0,
            end=13,
            normalized=MappingProxyType({"amount": Decimal("95"), "currency": "USD", "period": "month"}),
        )
        with self.assertRaisesRegex(ValueError, "Invalid StructuredFactSource"):
            structured_facts_to_candidates([fact])


if __name__ == "__main__":
    unittest.main()

