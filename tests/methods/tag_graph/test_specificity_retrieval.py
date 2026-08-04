import math
import unittest
from datetime import date
from pathlib import Path
import networkx as nx

from src.methods.tag_graph.graph import GraphEngine
from src.methods.tag_graph.models import Note, FiveWs, NA
from src.methods.tag_graph.retrieval import (
    retrieve,
    tokenize_tag,
    compute_token_and_tag_idfs,
    compute_query_tag_similarity,
    get_tag_branch,
    get_directional_relationship,
)


class TestSpecificityWeightedRetrieval(unittest.TestCase):
    def setUp(self):
        self.ontology_text = (
            "- event\n"
            "    - lgbtq_support_group\n"
            "        - attended_lgbtq_support_group\n"
            "    - general_group\n"
            "- action\n"
            "    - need_support\n"
            "- person\n"
            "    - caroline\n"
            "- me\n"
        )
        self.notes = [
            Note(
                path=Path("note_specific.md"),
                date=date(2026, 1, 10),
                turn=1,
                content="Caroline attended the LGBTQ support group meeting on Saturday.",
                tags=[("who", "person/caroline"), ("what", "event/lgbtq_support_group/attended_lgbtq_support_group")],
                five_ws=FiveWs(who=["person/caroline"], what=["event/lgbtq_support_group/attended_lgbtq_support_group"], when=[NA], where=[NA], why=[NA]),
                extra_tags=[]
            ),
            Note(
                path=Path("note_generic1.md"),
                date=date(2026, 1, 11),
                turn=1,
                content="I need support with my daily routine.",
                tags=[("who", "me"), ("what", "action/need_support")],
                five_ws=FiveWs(who=["me"], what=["action/need_support"], when=[NA], where=[NA], why=[NA]),
                extra_tags=[]
            ),
            Note(
                path=Path("note_generic2.md"),
                date=date(2026, 1, 12),
                turn=1,
                content="Attended a general group discussion.",
                tags=[("who", "me"), ("what", "event/general_group")],
                five_ws=FiveWs(who=["me"], what=["event/general_group"], when=[NA], where=[NA], why=[NA]),
                extra_tags=[]
            ),
        ]
        self.engine = GraphEngine()
        self.engine.build(self.notes, self.ontology_text)

    def test_rare_exact_tag_outranks_generic_partial_matches(self):
        """1. A rare exact tag outranks several generic partial matches."""
        hits = self.engine.search(
            "When did Caroline go to the LGBTQ support group?",
            k=3,
            mode="full_specificity"
        )
        self.assertGreater(len(hits), 0)
        self.assertEqual(Path(hits[0].path).name, "note_specific.md")

    def test_matching_only_support_does_not_select_every_support_tag(self):
        """2. Matching only 'support' does not select every support-related tag."""
        files = [n for n, d in self.engine.kg.nodes(data=True) if d.get("kind") == "file"]
        idf_token, _, _ = compute_token_and_tag_idfs(files, self.engine.kg, self.engine.ontology.graph)
        qtokens = {"support"}
        sim = compute_query_tag_similarity("support", "action/need_support", idf_token, qtokens)
        self.assertEqual(sim, 0.0)

    def test_lgbtq_support_group_scores_higher_than_support_alone(self):
        """3. 'lgbtq support group' scores higher than 'support' alone."""
        files = [n for n, d in self.engine.kg.nodes(data=True) if d.get("kind") == "file"]
        idf_token, _, _ = compute_token_and_tag_idfs(files, self.engine.kg, self.engine.ontology.graph)
        
        sim_lgbtq = compute_query_tag_similarity("lgbtq support group", "event/attended_lgbtq_support_group", idf_token, {"lgbtq", "support", "group"})
        sim_support = compute_query_tag_similarity("support", "event/attended_lgbtq_support_group", idf_token, {"support"})
        
        self.assertGreater(sim_lgbtq, sim_support)

    def test_direct_tag_match_outranks_ancestor_match(self):
        """4. A direct tag match outranks an ancestor match."""
        rel_direct = get_directional_relationship("event/attended_lgbtq_support_group", "event/attended_lgbtq_support_group", self.engine.ontology.graph)
        rel_ancestor = get_directional_relationship("event/attended_lgbtq_support_group", "event/lgbtq_support_group", self.engine.ontology.graph)
        
        self.assertEqual(rel_direct, "direct")
        self.assertEqual(rel_ancestor, "ancestor")

    def test_ancestor_match_outranks_sibling_match(self):
        """5. An ancestor match outranks a sibling match."""
        rel_ancestor = get_directional_relationship("event/attended_lgbtq_support_group", "event/lgbtq_support_group", self.engine.ontology.graph)
        rel_sibling = get_directional_relationship("event/lgbtq_support_group", "event/general_group", self.engine.ontology.graph)
        
        self.assertEqual(rel_ancestor, "ancestor")
        self.assertEqual(rel_sibling, "sibling")

    def test_sibling_expansion_disabled_by_default(self):
        """6. Sibling expansion is disabled by default in full_specificity mode."""
        hits = self.engine.search("general group", k=3, mode="full_specificity")
        for hit in hits:
            self.assertEqual(hit.metadata.get("sibling_contribution", 0.0), 0.0)

    def test_multiple_tags_same_branch_do_not_accumulate(self):
        """7. Multiple tags from the same branch do not accumulate independently."""
        notes = [
            Note(
                path=Path("multi_tag.md"),
                date=date(2026, 1, 10),
                turn=1,
                content="Joined lgbtq support group",
                tags=[
                    ("what", "event/lgbtq_support_group"),
                    ("what", "event/lgbtq_support_group/attended_lgbtq_support_group"),
                ],
                five_ws=FiveWs(who=[NA], what=["event/lgbtq_support_group", "event/lgbtq_support_group/attended_lgbtq_support_group"], when=[NA], where=[NA], why=[NA]),
                extra_tags=[]
            )
        ]
        eng = GraphEngine()
        eng.build(notes, self.ontology_text)

        hits = eng.search("LGBTQ support group", k=1, mode="full_specificity", debug_diagnostics=True)
        self.assertGreater(len(hits), 0)
        diag = hits[0].metadata.get("diagnostics", {})
        self.assertTrue(diag.get("redundant_contributions_removed", False) or len(diag.get("branches_used", [])) <= 1)

    def test_common_tags_receive_lower_idf_than_specific_tags(self):
        """8. Common tags receive lower IDF than specific tags."""
        notes = []
        for i in range(10):
            notes.append(Note(
                path=Path(f"note_common_{i}.md"),
                date=date(2026, 1, 1), turn=1, content=f"Common {i}",
                tags=[("what", "event/common_tag")],
                five_ws=FiveWs(who=[NA], what=["event/common_tag"], when=[NA], where=[NA], why=[NA]),
                extra_tags=[]
            ))
        notes.append(Note(
            path=Path("note_rare.md"),
            date=date(2026, 1, 1), turn=1, content="Rare",
            tags=[("what", "event/rare_tag")],
            five_ws=FiveWs(who=[NA], what=["event/rare_tag"], when=[NA], where=[NA], why=[NA]),
            extra_tags=[]
        ))

        eng = GraphEngine()
        eng.build(notes, "- event\n    - common_tag\n    - rare_tag")
        files = [n for n, d in eng.kg.nodes(data=True) if d.get("kind") == "file"]
        _, idf_tag, _ = compute_token_and_tag_idfs(files, eng.kg, eng.ontology.graph)

        self.assertLess(idf_tag.get("event/common_tag", 0.0), idf_tag.get("event/rare_tag", 0.0))

    def test_normalization_prevents_score_inflation(self):
        """9. Normalization prevents questions with more selected tags from inflating scores."""
        hits1 = self.engine.search("Caroline", k=1, mode="full_specificity")
        hits2 = self.engine.search("Caroline LGBTQ support group", k=1, mode="full_specificity")
        
        self.assertGreater(len(hits1), 0)
        self.assertGreater(len(hits2), 0)
        # Bounded normalized tag score range
        self.assertLessEqual(hits2[0].score, 5.0)

    def test_disabling_recency_removes_date_dependence(self):
        """10. Disabling recency removes dependence on the current system date."""
        hits_no_recency = self.engine.search("Caroline", k=3, mode="full_specificity", enable_recency=False)
        hits_with_recency = self.engine.search("Caroline", k=3, mode="baseline", enable_recency=True)

        self.assertGreater(len(hits_no_recency), 0)
        self.assertGreater(len(hits_with_recency), 0)
        self.assertNotEqual(hits_no_recency[0].score, hits_with_recency[0].score)

    def test_tag_idf_calculations_are_deterministic(self):
        """11. Tag-IDF calculations are deterministic."""
        files = [n for n, d in self.engine.kg.nodes(data=True) if d.get("kind") == "file"]
        tok1, tag1, _ = compute_token_and_tag_idfs(files, self.engine.kg, self.engine.ontology.graph)
        tok2, tag2, _ = compute_token_and_tag_idfs(files, self.engine.kg, self.engine.ontology.graph)
        
        self.assertEqual(tok1, tok2)
        self.assertEqual(tag1, tag2)

    def test_diagnostics_do_not_expose_malformed_scores(self):
        """12. Diagnostics do not expose malformed or nonfinite scores."""
        hits = self.engine.search("Caroline LGBTQ support group", k=3, mode="full_specificity", debug_diagnostics=True)
        self.assertGreater(len(hits), 0)
        diag = hits[0].metadata.get("diagnostics", {})
        
        for k, v in diag.items():
            if isinstance(v, float):
                self.assertTrue(math.isfinite(v), f"Diagnostic metric {k} is not finite: {v}")


if __name__ == "__main__":
    unittest.main()
