"""Unit tests for Stage 5 Pass 3/4 integration and typed-candidate safety."""

import unittest
from decimal import Decimal

from src.methods.tag_graph.ingestion.candidate_dedup import (
    CandidateProvenance,
    merge_structured_candidates,
)
from src.methods.tag_graph.ingestion.structured_candidates import (
    structured_facts_to_candidates,
)
from src.methods.tag_graph.ingestion.structured_extraction import (
    extract_structured_facts,
)
from src.methods.tag_graph.ingestion.structured_facts import (
    StructuredFactKind,
    StructuredFactSource,
)
from src.methods.tag_graph.ingestion.structured_preservation import (
    audit_turn_preservation,
    check_structured_mapping_preservation,
)


class TestStage5Pass34Integration(unittest.TestCase):
    def test_1_missing_structured_fact_reaches_pass3_and_preserves_info(self):
        source_text = "The membership lasts 10 minutes."
        llm_cands = []  # LLM omitted duration

        det_facts = extract_structured_facts(source_text, StructuredFactSource.USER)
        det_res = structured_facts_to_candidates(det_facts)

        res = merge_structured_candidates(
            llm_cands,
            det_res.candidates,
            det_res.fact_by_candidate_id,
            StructuredFactSource.USER,
        )

        self.assertEqual(len(res.candidates), 1)
        self.assertEqual(res.candidates[0]["id"], "du1")
        self.assertEqual(res.candidates[0]["content"], "10 minutes")

        # Simulate Pass 3 mapping to canonical tag
        mapped_tag = "duration/10_minutes"
        diag = check_structured_mapping_preservation("du1", det_facts[0], mapped_tag, mapped_tag)

        self.assertEqual(diag.candidate_id, "du1")
        self.assertEqual(diag.preservation_status, "preserved")

    def test_2_covered_fact_does_not_duplicate(self):
        source_text = "Membership costs $95 per month."
        llm_cands = [
            {
                "id": "u1",
                "type": "fact",
                "category": "what",
                "content": "membership costs $95 per month",
                "evidence": source_text,
            }
        ]

        det_facts = extract_structured_facts(source_text, StructuredFactSource.USER)
        det_res = structured_facts_to_candidates(det_facts)

        res = merge_structured_candidates(
            llm_cands,
            det_res.candidates,
            det_res.fact_by_candidate_id,
            StructuredFactSource.USER,
        )

        # Only u1 reaches Pass 3
        self.assertEqual([c["id"] for c in res.candidates], ["u1"])
        prov = res.provenance["u1"]
        self.assertTrue(prov.llm)
        self.assertTrue(prov.deterministic)
        self.assertEqual(prov.structured_fact_ids, ("du1",))

    def test_3_same_number_different_contexts_survive_as_distinct_tags(self):
        text_houses = "We are building 3 houses."
        text_bedrooms = "We have 3 bedrooms."

        det_houses = extract_structured_facts(text_houses, StructuredFactSource.USER)
        det_bedrooms = extract_structured_facts(text_bedrooms, StructuredFactSource.USER)

        cand_houses = structured_facts_to_candidates(det_houses).candidates[0]
        cand_bedrooms = structured_facts_to_candidates(det_bedrooms).candidates[0]

        # Different objects produce distinct content and candidate mappings
        self.assertEqual(cand_houses["content"], "3 houses")
        self.assertEqual(cand_bedrooms["content"], "3 bedrooms")

    def test_4_multiple_typed_facts_survive(self):
        text = "$95 per month for 10 months"
        det_facts = extract_structured_facts(text, StructuredFactSource.USER)
        self.assertEqual(len(det_facts), 2)
        kinds = {f.kind for f in det_facts}
        self.assertIn(StructuredFactKind.MONEY, kinds)
        self.assertIn(StructuredFactKind.DURATION, kinds)

    def test_5_no_alias_or_preference_generation_for_deterministic_facts(self):
        fact = extract_structured_facts("10 minutes", StructuredFactSource.USER)[0]
        cand = structured_facts_to_candidates([fact]).candidates[0]

        # Type 'temporal' is outside alias allowlist (entity, reference, organization, etc.)
        self.assertEqual(cand["type"], "temporal")
        self.assertNotIn(cand["type"], ("entity", "reference", "organization", "person", "location", "product"))

    def test_6_provenance_traceability(self):
        source_text = "Classes run for 10 minutes."
        det_facts = extract_structured_facts(source_text, StructuredFactSource.USER)
        det_res = structured_facts_to_candidates(det_facts)

        res = merge_structured_candidates([], det_res.candidates, det_res.fact_by_candidate_id, StructuredFactSource.USER)

        cid = res.candidates[0]["id"]
        prov = res.provenance[cid]
        self.assertEqual(prov.structured_fact_ids, ("du1",))

        recovered_fact = det_res.fact_by_candidate_id["du1"]
        self.assertEqual(recovered_fact.kind, StructuredFactKind.DURATION)
        self.assertEqual(recovered_fact.normalized["value"], Decimal("10"))

    def test_stage_5_completion_criterion(self):
        source_text = "Membership costs $95 per month and lasts 10 minutes."
        llm_cands = [
            {
                "id": "u1",
                "type": "fact",
                "category": "what",
                "content": "membership costs $95 per month",
                "evidence": "Membership costs $95 per month",
            }
        ]

        det_facts = extract_structured_facts(source_text, StructuredFactSource.USER)
        det_res = structured_facts_to_candidates(det_facts)

        res = merge_structured_candidates(
            llm_cands,
            det_res.candidates,
            det_res.fact_by_candidate_id,
            StructuredFactSource.USER,
        )

        pass3_inputs = list(res.candidates)
        self.assertEqual([c["id"] for c in pass3_inputs], ["u1", "du2"])

        # Mapped tags simulation
        mappings = [
            {"candidate_id": "u1", "mapped_tag": "price/monthly/95_usd", "final_tag": "price/monthly/95_usd"},
            {"candidate_id": "du2", "mapped_tag": "duration/10_minutes", "final_tag": "duration/10_minutes"},
        ]

        diags = audit_turn_preservation(mappings, det_res.fact_by_candidate_id)
        self.assertEqual(len(diags), 1)
        self.assertEqual(diags[0].candidate_id, "du2")
        self.assertEqual(diags[0].preservation_status, "preserved")


if __name__ == "__main__":
    unittest.main()
