"""Unit tests for structured fact preservation audit across Pass 3 and Pass 4."""

import unittest
from decimal import Decimal

from src.methods.tag_graph.ingestion.candidate_dedup import CandidateProvenance
from src.methods.tag_graph.ingestion.structured_facts import (
    StructuredFact,
    StructuredFactKind,
    StructuredFactSource,
)
from src.methods.tag_graph.ingestion.structured_preservation import (
    StructuredMappingDiagnostic,
    audit_turn_preservation,
    check_structured_mapping_preservation,
    is_fact_preserved_in_tag,
)


class TestStructuredPreservation(unittest.TestCase):
    def setUp(self):
        self.fact_du1_money = StructuredFact(
            kind=StructuredFactKind.MONEY,
            source=StructuredFactSource.USER,
            content="$95 monthly price",
            evidence="$95 per month",
            start=0,
            end=13,
            normalized={"amount": Decimal("95"), "currency": "USD", "period": "month"},
        )
        self.fact_du2_duration = StructuredFact(
            kind=StructuredFactKind.DURATION,
            source=StructuredFactSource.USER,
            content="10 minutes duration",
            evidence="10 minutes",
            start=0,
            end=10,
            normalized={"value": Decimal("10"), "unit": "minute"},
        )
        self.fact_du3_count = StructuredFact(
            kind=StructuredFactKind.COUNT,
            source=StructuredFactSource.USER,
            content="4 pounds lost",
            evidence="4 pounds",
            start=0,
            end=8,
            normalized={"value": Decimal("4"), "object": "pound"},
        )
        self.fact_da1_money = StructuredFact(
            kind=StructuredFactKind.MONEY,
            source=StructuredFactSource.ASSISTANT,
            content="$65 monthly price",
            evidence="$65 per month",
            start=0,
            end=13,
            normalized={"amount": Decimal("65"), "currency": "USD", "period": "month"},
        )

    def test_1_direct_deterministic_candidate_preserved(self):
        # du1 -> Pass 3 specific -> Pass 4 same => preserved
        proposed = [{"candidate_id": "du1", "tag": "price/monthly/95_usd"}]
        retained = [{"tag": "price/monthly/95_usd", "candidate_ids": ["du1"]}]
        fact_map = {"du1": self.fact_du1_money}
        prov = {"du1": CandidateProvenance(llm=False, deterministic=True, structured_fact_ids=("du1",))}

        diags = audit_turn_preservation(
            proposed_mappings=proposed,
            retained_mappings=retained,
            deterministic_fact_map=fact_map,
            candidate_provenance=prov,
        )

        self.assertEqual(len(diags), 1)
        d = diags[0]
        self.assertEqual(d.candidate_id, "du1")
        self.assertEqual(d.structured_fact_id, "du1")
        self.assertTrue(d.mapped_preserved)
        self.assertTrue(d.final_preserved)
        self.assertEqual(d.preservation_status, "preserved")

    def test_2_pass4_generalization_detected(self):
        # du2 -> Pass 3 duration/10_minutes -> Pass 4 duration => mapped_preserved=True, final_preserved=False
        proposed = [{"candidate_id": "du2", "tag": "duration/10_minutes"}]
        retained = [{"tag": "duration", "candidate_ids": ["du2"]}]
        fact_map = {"du2": self.fact_du2_duration}
        prov = {"du2": CandidateProvenance(llm=False, deterministic=True, structured_fact_ids=("du2",))}

        diags = audit_turn_preservation(
            proposed_mappings=proposed,
            retained_mappings=retained,
            deterministic_fact_map=fact_map,
            candidate_provenance=prov,
        )

        self.assertEqual(len(diags), 1)
        d = diags[0]
        self.assertTrue(d.mapped_preserved)
        self.assertFalse(d.final_preserved)
        self.assertEqual(d.preservation_status, "possibly_generalized")

    def test_3_pass4_harmless_canonicalization(self):
        # du2 -> Pass 3 duration/10_minutes -> Pass 4 session_duration/10_minute => preserved
        proposed = [{"candidate_id": "du2", "tag": "duration/10_minutes"}]
        retained = [{"tag": "session_duration/10_minute", "candidate_ids": ["du2"]}]
        fact_map = {"du2": self.fact_du2_duration}
        prov = {"du2": CandidateProvenance(llm=False, deterministic=True, structured_fact_ids=("du2",))}

        diags = audit_turn_preservation(
            proposed_mappings=proposed,
            retained_mappings=retained,
            deterministic_fact_map=fact_map,
            candidate_provenance=prov,
        )

        self.assertEqual(len(diags), 1)
        d = diags[0]
        self.assertTrue(d.mapped_preserved)
        self.assertTrue(d.final_preserved)
        self.assertEqual(d.preservation_status, "preserved")

    def test_4_deterministic_fact_absorbed_into_llm_candidate(self):
        # du1 absorbed into u3 -> u3 is mapped and retained
        proposed = [{"candidate_id": "u3", "tag": "price/monthly/95_usd"}]
        retained = [{"tag": "price/monthly/95_usd", "candidate_ids": ["u3"]}]
        fact_map = {"du1": self.fact_du1_money}
        prov = {"u3": CandidateProvenance(llm=True, deterministic=True, structured_fact_ids=("du1",))}

        diags = audit_turn_preservation(
            proposed_mappings=proposed,
            retained_mappings=retained,
            deterministic_fact_map=fact_map,
            candidate_provenance=prov,
        )

        self.assertEqual(len(diags), 1)
        d = diags[0]
        self.assertEqual(d.candidate_id, "u3")
        self.assertEqual(d.structured_fact_id, "du1")
        self.assertTrue(d.mapped_preserved)
        self.assertTrue(d.final_preserved)
        self.assertEqual(d.preservation_status, "preserved")

    def test_5_one_llm_candidate_carries_multiple_facts(self):
        # du1 ($95), du2 (10 min) both absorbed into u1
        proposed = [{"candidate_id": "u1", "tag": "price/monthly/95_usd"}]
        retained = [{"tag": "price/monthly/95_usd", "candidate_ids": ["u1"]}]
        fact_map = {"du1": self.fact_du1_money, "du2": self.fact_du2_duration}
        prov = {"u1": CandidateProvenance(llm=True, deterministic=True, structured_fact_ids=("du1", "du2"))}

        diags = audit_turn_preservation(
            proposed_mappings=proposed,
            retained_mappings=retained,
            deterministic_fact_map=fact_map,
            candidate_provenance=prov,
        )

        self.assertEqual(len(diags), 2)
        diag_by_fact = {d.structured_fact_id: d for d in diags}

        self.assertIn("du1", diag_by_fact)
        self.assertIn("du2", diag_by_fact)

        self.assertTrue(diag_by_fact["du1"].final_preserved)
        self.assertFalse(diag_by_fact["du2"].final_preserved)  # 10 min was lost in u1 tag

    def test_6_multiple_candidates_merged_by_pass4(self):
        # u1 and du2 merged into one final tag in Pass 4
        proposed = [
            {"candidate_id": "u1", "tag": "health/weight_loss"},
            {"candidate_id": "du2", "tag": "duration/10_minutes"},
        ]
        retained = [{"tag": "session_duration/10_minutes", "candidate_ids": ["u1", "du2"]}]
        fact_map = {"du2": self.fact_du2_duration}
        prov = {
            "u1": CandidateProvenance(llm=True, deterministic=False, structured_fact_ids=()),
            "du2": CandidateProvenance(llm=False, deterministic=True, structured_fact_ids=("du2",)),
        }

        diags = audit_turn_preservation(
            proposed_mappings=proposed,
            retained_mappings=retained,
            deterministic_fact_map=fact_map,
            candidate_provenance=prov,
        )

        self.assertEqual(len(diags), 1)
        d = diags[0]
        self.assertEqual(d.candidate_id, "du2")
        self.assertTrue(d.final_preserved)

    def test_7_assistant_side_fact_absorbed(self):
        # da1 absorbed into a2
        proposed = [{"candidate_id": "a2", "tag": "price/monthly/65_usd"}]
        retained = [{"tag": "price/monthly/65_usd", "candidate_ids": ["a2"]}]
        fact_map = {"da1": self.fact_da1_money}
        prov = {"a2": CandidateProvenance(llm=True, deterministic=True, structured_fact_ids=("da1",))}

        diags = audit_turn_preservation(
            proposed_mappings=proposed,
            retained_mappings=retained,
            deterministic_fact_map=fact_map,
            candidate_provenance=prov,
        )

        self.assertEqual(len(diags), 1)
        d = diags[0]
        self.assertEqual(d.candidate_id, "a2")
        self.assertEqual(d.structured_fact_id, "da1")
        self.assertTrue(d.final_preserved)

    def test_8_no_structured_facts_produces_empty(self):
        diags = audit_turn_preservation(
            proposed_mappings=[{"candidate_id": "u1", "tag": "concept/running"}],
            retained_mappings=[{"tag": "concept/running", "candidate_ids": ["u1"]}],
            deterministic_fact_map={},
            candidate_provenance={},
        )
        self.assertEqual(diags, ())

    def test_9_invariant_every_deterministic_fact_audited(self):
        # All deterministic facts in deterministic_fact_map are present in diagnostics
        fact_map = {"du1": self.fact_du1_money, "du2": self.fact_du2_duration}
        prov = {
            "u1": CandidateProvenance(llm=True, deterministic=True, structured_fact_ids=("du1",)),
            "du2": CandidateProvenance(llm=False, deterministic=True, structured_fact_ids=("du2",)),
        }
        proposed = [
            {"candidate_id": "u1", "tag": "price/monthly/95_usd"},
            {"candidate_id": "du2", "tag": "duration/10_minutes"},
        ]
        retained = [
            {"tag": "price/monthly/95_usd", "candidate_ids": ["u1"]},
            {"tag": "duration/10_minutes", "candidate_ids": ["du2"]},
        ]

        diags = audit_turn_preservation(
            proposed_mappings=proposed,
            retained_mappings=retained,
            deterministic_fact_map=fact_map,
            candidate_provenance=prov,
        )

        audited_sf_ids = {d.structured_fact_id for d in diags}
        self.assertEqual(audited_sf_ids, set(fact_map.keys()))


if __name__ == "__main__":
    unittest.main()
