"""Unit tests for Stage 4 candidate deduplication and merge provenance."""

import unittest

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
from src.methods.tag_graph.ingestion.structured_facts import StructuredFactSource


class TestStage4CandidateDedup(unittest.TestCase):
    def test_1_exact_duplicate_money(self):
        text = "Membership costs $95 per month."
        llm_cands = [
            {
                "id": "u1",
                "type": "fact",
                "category": "what",
                "content": "membership costs $95 per month",
                "evidence": text,
            }
        ]

        det_facts = extract_structured_facts(text, StructuredFactSource.USER)
        det_res = structured_facts_to_candidates(det_facts)

        res = merge_structured_candidates(
            llm_cands,
            det_res.candidates,
            det_res.fact_by_candidate_id,
            StructuredFactSource.USER,
        )

        cands = res.candidates
        self.assertEqual(len(cands), 1)
        self.assertEqual(cands[0]["id"], "u1")

        prov = res.provenance["u1"]
        self.assertTrue(prov.llm)
        self.assertTrue(prov.deterministic)
        self.assertIn("du1", prov.structured_fact_ids)

    def test_2_missing_money_adds_deterministic_candidate(self):
        text = "Gym membership."
        llm_cands = [
            {
                "id": "u1",
                "type": "entity",
                "category": "what",
                "content": "gym membership",
                "evidence": "Gym membership.",
            }
        ]

        full_text = "Gym membership costs $95 per month."
        det_facts = extract_structured_facts(full_text, StructuredFactSource.USER)
        det_res = structured_facts_to_candidates(det_facts)

        res = merge_structured_candidates(
            llm_cands,
            det_res.candidates,
            det_res.fact_by_candidate_id,
            StructuredFactSource.USER,
        )

        cands = res.candidates
        self.assertEqual(len(cands), 2)
        self.assertEqual([c["id"] for c in cands], ["u1", "du1"])

        self.assertTrue(res.provenance["u1"].llm)
        self.assertFalse(res.provenance["u1"].deterministic)

        self.assertFalse(res.provenance["du1"].llm)
        self.assertTrue(res.provenance["du1"].deterministic)

    def test_3_object_sensitive_count_dedup(self):
        # Matching object identity -> duplicate
        text1 = "We are building three houses."
        llm_cands1 = [
            {
                "id": "u1",
                "type": "fact",
                "category": "what",
                "content": "building three houses",
                "evidence": "three houses",
            }
        ]
        det_res1 = structured_facts_to_candidates(extract_structured_facts(text1, StructuredFactSource.USER))
        res1 = merge_structured_candidates(llm_cands1, det_res1.candidates, det_res1.fact_by_candidate_id)
        self.assertEqual(len(res1.candidates), 1)
        self.assertEqual(res1.candidates[0]["id"], "u1")

        # Mismatched object identity -> distinct
        text2 = "We are building 3 bedrooms."
        llm_cands2 = [
            {
                "id": "u1",
                "type": "fact",
                "category": "what",
                "content": "building 3 bedrooms",
                "evidence": "3 bedrooms",
            }
        ]
        det_facts_houses = extract_structured_facts("three houses", StructuredFactSource.USER)
        det_res2 = structured_facts_to_candidates(det_facts_houses)
        res2 = merge_structured_candidates(llm_cands2, det_res2.candidates, det_res2.fact_by_candidate_id)
        self.assertEqual(len(res2.candidates), 2)
        self.assertEqual([c["id"] for c in res2.candidates], ["u1", "du1"])

    def test_4_complementary_facts(self):
        text = "I lost 4 pounds in 10 days."
        llm_cands = [
            {
                "id": "u1",
                "type": "fact",
                "category": "what",
                "content": "lost 4 pounds",
                "evidence": "lost 4 pounds",
            }
        ]
        det_facts = extract_structured_facts(text, StructuredFactSource.USER)
        det_res = structured_facts_to_candidates(det_facts)

        res = merge_structured_candidates(llm_cands, det_res.candidates, det_res.fact_by_candidate_id)
        cands = res.candidates

        # u1 covers 4 pounds; 10 days (du2) is added
        self.assertEqual(len(cands), 2)
        self.assertEqual(cands[0]["id"], "u1")
        self.assertEqual(cands[1]["id"], "du2")
        self.assertEqual(cands[1]["content"], "10 days")

    def test_5_one_llm_candidate_covers_multiple_facts(self):
        text = "Paid $95, which was 50% of the cost."
        llm_cands = [
            {
                "id": "u1",
                "type": "fact",
                "category": "what",
                "content": "paid $95 representing 50% of cost",
                "evidence": text,
            }
        ]
        det_facts = extract_structured_facts(text, StructuredFactSource.USER)
        det_res = structured_facts_to_candidates(det_facts)

        res = merge_structured_candidates(llm_cands, det_res.candidates, det_res.fact_by_candidate_id)
        self.assertEqual(len(res.candidates), 3)
        self.assertEqual([c["id"] for c in res.candidates], ["u1", "du1", "du2"])



    def test_6_cross_source_isolation(self):
        text = "$95 per month"
        u_det = structured_facts_to_candidates(extract_structured_facts(text, StructuredFactSource.USER))
        a_det = structured_facts_to_candidates(extract_structured_facts(text, StructuredFactSource.ASSISTANT))

        res_user = merge_structured_candidates([], u_det.candidates, u_det.fact_by_candidate_id, StructuredFactSource.USER)
        res_asst = merge_structured_candidates([], a_det.candidates, a_det.fact_by_candidate_id, StructuredFactSource.ASSISTANT)

        self.assertEqual(res_user.candidates[0]["id"], "du1")
        self.assertEqual(res_asst.candidates[0]["id"], "da1")

    def test_stage_4_completion_criterion(self):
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

        self.assertEqual(
            res.candidates,
            (
                {
                    "id": "u1",
                    "type": "fact",
                    "category": "what",
                    "content": "membership costs $95 per month",
                    "evidence": "Membership costs $95 per month",
                },
                {
                    "id": "du2",
                    "type": "temporal",
                    "category": "when",
                    "content": "10 minutes",
                    "evidence": "10 minutes",
                },
            ),
        )

        self.assertEqual(
            res.provenance["u1"],
            CandidateProvenance(llm=True, deterministic=True, structured_fact_ids=("du1",)),
        )
        self.assertEqual(
            res.provenance["du2"],
            CandidateProvenance(llm=False, deterministic=True, structured_fact_ids=("du2",)),
        )


if __name__ == "__main__":
    unittest.main()
