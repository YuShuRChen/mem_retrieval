import math
import unittest
from datetime import date
from pathlib import Path
import networkx as nx

from src.methods.tag_graph.graph import GraphEngine
from src.methods.tag_graph.models import Note, FiveWs, NA
from src.methods.tag_graph.retrieval.corpus_stats import (
    collect_file_nodes,
    collect_file_topics,
    collect_file_tags,
    compute_lexical_statistics,
    compute_tag_statistics,
    find_topic_of_file,
)
from src.methods.tag_graph.retrieval.legacy import compute_token_and_tag_idfs


class TestCorpusStats(unittest.TestCase):
    def setUp(self):
        self.ontology_text = (
            "- event\n"
            "    - lgbtq_support_group\n"
            "- person\n"
            "    - caroline #preference\n"
            "- me\n"
        )
        self.notes = [
            Note(
                path=Path("note1.md"),
                date=date(2026, 1, 10),
                turn=1,
                content="Caroline attended the LGBTQ support group.",
                tags=[("who", "person/caroline"), ("what", "event/lgbtq_support_group")],
                five_ws=FiveWs(who=["person/caroline"], what=["event/lgbtq_support_group"], when=[NA], where=[NA], why=[NA]),
                extra_tags=["preference/active"]
            ),
            Note(
                path=Path("note2.md"),
                date=date(2026, 1, 11),
                turn=1,
                content="Coding a new feature today.",
                tags=[("who", "me")],
                five_ws=FiveWs(who=["me"], what=[NA], when=[NA], where=[NA], why=[NA]),
                extra_tags=[]
            )
        ]
        self.engine = GraphEngine()
        self.engine.build(self.notes, self.ontology_text)

    def test_collect_file_nodes(self):
        all_files = collect_file_nodes(self.engine.kg, preference_only=False)
        pref_files = collect_file_nodes(self.engine.kg, preference_only=True)

        self.assertEqual(len(all_files), 2)
        self.assertIn(Path("note1.md"), all_files)
        self.assertIn(Path("note2.md"), all_files)

        self.assertEqual(len(pref_files), 1)
        self.assertIn(Path("note1.md"), pref_files)

    def test_collect_file_tags(self):
        file_tags = collect_file_tags(self.engine.kg, [Path("note1.md")])
        tags = file_tags[Path("note1.md")]
        self.assertIn("preference/active", tags)
        self.assertIn("person/caroline", tags)
        self.assertIn("event/lgbtq_support_group", tags)

    def test_compute_lexical_statistics(self):
        stats = compute_lexical_statistics(self.engine.kg, [Path("note1.md"), Path("note2.md")])
        self.assertEqual(stats.document_frequency.get("caroline"), 1)
        self.assertTrue(math.isfinite(stats.idf.get("caroline")))

    def test_compute_tag_statistics(self):
        files = collect_file_nodes(self.engine.kg, preference_only=False)
        f_tags = collect_file_tags(self.engine.kg, files)
        stats = compute_tag_statistics(
            files=files,
            file_tags=f_tags,
            kg=self.engine.kg,
            ontology=self.engine.ontology.graph
        )
        self.assertIn("caroline", stats.token_idf)
        self.assertIn("person/caroline", stats.tag_idf)
        self.assertTrue(math.isfinite(stats.token_idf["caroline"]))

    def test_find_topic_of_file(self):
        topic = find_topic_of_file(self.engine.kg, Path("note1.md"))
        self.assertIsNotNone(topic)
        missing_topic = find_topic_of_file(self.engine.kg, "non_existent_file.md")
        self.assertIsNone(missing_topic)

    def test_compute_token_and_tag_idfs_compatibility(self):
        files = list(collect_file_nodes(self.engine.kg, preference_only=False))
        token_idf, tag_idf, file_tags = compute_token_and_tag_idfs(
            files, self.engine.kg, self.engine.ontology.graph
        )
        self.assertIsInstance(token_idf, dict)
        self.assertIsInstance(tag_idf, dict)
        self.assertIsInstance(file_tags, dict)


if __name__ == "__main__":
    unittest.main()
