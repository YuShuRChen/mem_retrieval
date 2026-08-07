"""Unit tests for strict candidate deduplication rules."""

import unittest

from src.methods.tag_graph.ingestion.candidate_dedup import (
    merge_structured_candidates,
)
from src.methods.tag_graph.ingestion.structured_candidates import (
    structured_facts_to_candidates,
)
from src.methods.tag_graph.ingestion.structured_extraction import (
    extract_structured_facts,
)
from src.methods.tag_graph.ingestion.structured_facts import StructuredFactSource


class TestStrictCandidateDedup(unittest.TestCase):
    # 1. Existing safe money dedup stays unchanged
    def test_1_safe_money_dedup(self):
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

        self.assertEqual([c["id"] for c in res.candidates], ["u1"])
        prov = res.provenance["u1"]
        self.assertTrue(prov.llm)
        self.assertTrue(prov.deterministic)
        self.assertEqual(prov.structured_fact_ids, ("du1",))
        self.assertEqual(res.merge_diagnostics[0].reason, "exact_single_content_identity")

    # 2. Evidence-only match must not dedup
    def test_2_evidence_only_match_retains_deterministic_candidate(self):
        text = "Membership costs $95 per month."
        llm_cands = [
            {
                "id": "u1",
                "type": "fact",
                "category": "what",
                "content": "gym membership",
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

        self.assertEqual([c["id"] for c in res.candidates], ["u1", "du1"])
        self.assertFalse(res.provenance["u1"].deterministic)
        self.assertTrue(res.provenance["du1"].deterministic)
        self.assertEqual(res.merge_diagnostics[0].reason, "evidence_only_match")

    # 3. Content has one fact, evidence has an extra fact
    def test_3_content_has_one_fact_evidence_has_extra_fact(self):
        text = "I lost 4 pounds in 10 days."
        llm_cands = [
            {
                "id": "u1",
                "type": "fact",
                "category": "what",
                "content": "lost 4 pounds",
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

        self.assertEqual([c["id"] for c in res.candidates], ["u1", "du2"])
        diag_map = {d.deterministic_candidate_id: d for d in res.merge_diagnostics}
        self.assertEqual(diag_map["du1"].action, "covered_by_llm")
        self.assertEqual(diag_map["du2"].action, "added_deterministic")
        self.assertEqual(diag_map["du2"].reason, "evidence_only_match")

    # 4. Compound LLM content retaining both atomic candidates
    def test_4_compound_llm_content_retains_both_atomic_candidates(self):
        text = "I lost 4 pounds in 10 days."
        llm_cands = [
            {
                "id": "u1",
                "type": "fact",
                "category": "what",
                "content": "lost 4 pounds in 10 days",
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

        self.assertEqual([c["id"] for c in res.candidates], ["u1", "du1", "du2"])
        self.assertFalse(res.provenance["u1"].deterministic)
        self.assertTrue(res.provenance["du1"].deterministic)
        self.assertTrue(res.provenance["du2"].deterministic)
        for d in res.merge_diagnostics:
            self.assertEqual(d.action, "added_deterministic")
            self.assertEqual(d.reason, "ambiguous_multi_fact_content")

    # 5. Two counts in compound LLM content
    def test_5_two_counts_in_compound_content(self):
        text = "The house has 3 bedrooms and 2 bathrooms."
        llm_cands = [
            {
                "id": "u1",
                "type": "fact",
                "category": "what",
                "content": "3 bedrooms and 2 bathrooms",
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

        self.assertEqual([c["id"] for c in res.candidates], ["u1", "du1", "du2"])

    # 6. Two money values of the same kind in compound content
    def test_6_two_money_values_in_compound_content(self):
        text = "The price changed from $65 to $95 per month."
        llm_cands = [
            {
                "id": "u1",
                "type": "fact",
                "category": "what",
                "content": "price changed from $65 to $95 per month",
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

        self.assertEqual([c["id"] for c in res.candidates], ["u1", "du1", "du2"])

    # 7. Duplicate occurrence of the same fact in content
    def test_7_duplicate_occurrence_of_same_fact(self):
        text = "$95 per month, yes, $95 per month."
        llm_cands = [
            {
                "id": "u1",
                "type": "fact",
                "category": "what",
                "content": "$95 per month, yes, $95 per month",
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

        # Unique content identity count is 1 -> safe dedup
        self.assertEqual([c["id"] for c in res.candidates], ["u1"])
        self.assertTrue(res.provenance["u1"].deterministic)

    # 8. Assistant-side equivalent
    def test_8_assistant_side_dedup(self):
        text = "Noted your $65 per month gym membership."
        llm_cands = [
            {
                "id": "a1",
                "type": "claim",
                "category": "what",
                "content": "$65 per month gym membership",
                "evidence": text,
            }
        ]
        det_facts = extract_structured_facts(text, StructuredFactSource.ASSISTANT)
        det_res = structured_facts_to_candidates(det_facts)

        res = merge_structured_candidates(
            llm_cands,
            det_res.candidates,
            det_res.fact_by_candidate_id,
            StructuredFactSource.ASSISTANT,
        )

        self.assertEqual([c["id"] for c in res.candidates], ["a1"])
        self.assertTrue(res.provenance["a1"].deterministic)


if __name__ == "__main__":
    unittest.main()
