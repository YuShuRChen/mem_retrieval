import unittest
import tempfile
import shutil
from pathlib import Path
from datetime import date
import json
from src.methods.tag_graph.graph import TagGraph
from src.methods.tag_graph.models import NA


class TestTagGraphIntegration(unittest.TestCase):
    def setUp(self):
        self.temp_storage = Path(tempfile.mkdtemp())
        self.tag_graph = TagGraph(storage_dir=self.temp_storage)

    def tearDown(self):
        shutil.rmtree(self.temp_storage)

    def test_basic_remember_and_graph_build(self):
        # 1. Prepare data
        llm_response = json.dumps({
            "who": "Me",
            "what": "Testing tag_graph",
            "when": "today",
            "where": "home",
            "why": "to verify it works",
            "summary": "This is a test note content."
        })
        fields = {
            "prompt": "What are you doing?",
            "response": llm_response,
            "file_date": date.today()
        }

        # 2. Call remember
        self.tag_graph.remember(fields)

        # 3. Verify File System
        ontology_path = self.temp_storage / "ontology.md"
        self.assertTrue(ontology_path.exists())
        ontology_content = ontology_path.read_text()
        self.assertIn("me", ontology_content.lower())
        self.assertIn("testing_tag_graph", ontology_content.lower())

        # Find the created note
        notes = list(self.temp_storage.glob(f"{date.today().isoformat()}-*.md"))
        self.assertEqual(len(notes), 1)
        note_content = notes[0].read_text()
        self.assertIn("#who:me", note_content)
        self.assertIn("#what:testing_tag_graph", note_content)
        self.assertIn("This is a test note content.", note_content)

        # 4. Verify Graph Engine
        self.tag_graph._refresh_engine()
        kg = self.tag_graph.engine.kg

        # Check nodes
        file_nodes = [n for n, d in kg.nodes(data=True) if d.get("kind") == "file"]
        topic_nodes = [n for n, d in kg.nodes(data=True) if d.get("kind") == "topic"]
        tag_nodes = [n for n, d in kg.nodes(data=True) if d.get("kind") == "tag"]

        self.assertEqual(len(file_nodes), 1)
        self.assertEqual(len(topic_nodes), 1)
        self.assertGreaterEqual(len(tag_nodes), 5)

        # Check edges
        for tag in tag_nodes:
            self.assertTrue(kg.has_edge(tag, topic_nodes[0]))

        self.assertTrue(kg.has_edge(topic_nodes[0], file_nodes[0]))

    def test_topic_consolidation(self):
        from datetime import timedelta
        response_data = {
            "who": "Me",
            "what": "Research",
            "when": "Morning",
            "where": "Lab",
            "why": "Discovery",
            "summary": "Note 1"
        }

        self.tag_graph.remember({
            "prompt": "P1",
            "response": json.dumps(response_data),
            "file_date": date.today()
        })

        response_data["summary"] = "Note 2"
        self.tag_graph.remember({
            "prompt": "P2",
            "response": json.dumps(response_data),
            "file_date": date.today() - timedelta(days=1)
        })

        self.tag_graph._refresh_engine()
        kg = self.tag_graph.engine.kg
        topic_nodes = [n for n, d in kg.nodes(data=True) if d.get("kind") == "topic"]
        file_nodes = [n for n, d in kg.nodes(data=True) if d.get("kind") == "file"]

        self.assertEqual(len(topic_nodes), 1)
        self.assertEqual(len(file_nodes), 2)

        successors = list(kg.successors(topic_nodes[0]))
        for f in file_nodes:
            self.assertIn(f, successors)

    def test_similarity_linking(self):
        self.tag_graph.remember({
            "prompt": "P1",
            "response": json.dumps({
                "who": "Me", "what": "ProjectA", "when": "Monday", "where": "Home", "why": "Work", "summary": "S1"
            }),
            "file_date": date.today()
        })

        self.tag_graph.remember({
            "prompt": "P2",
            "response": json.dumps({
                "who": "Me", "what": "ProjectB", "when": "Tuesday", "where": "Home", "why": "Work", "summary": "S2"
            }),
            "file_date": date.today()
        })

        self.tag_graph._refresh_engine()
        kg = self.tag_graph.engine.kg
        topics = [n for n, d in kg.nodes(data=True) if d.get("kind") == "topic"]
        self.assertEqual(len(topics), 2)

        has_similarity = False
        for u, v, data in kg.edges(data=True):
            if data.get("kind") == "similarity":
                if (u == topics[0] and v == topics[1]) or (u == topics[1] and v == topics[0]):
                    has_similarity = True
                    self.assertGreaterEqual(data["score"], 3)
                    break

        self.assertTrue(has_similarity, "Expected a similarity edge between topics with 3 matching 5W categories")

    def test_ontology_resolution(self):
        ontology_content = "- location\n    - office\n    - home"
        (self.temp_storage / "ontology.md").write_text(ontology_content)

        self.tag_graph._refresh_engine()

        self.tag_graph.remember({
            "prompt": "P1",
            "response": json.dumps({
                "who": "Me", "what": "Work", "when": "Now", "where": "office", "why": "Duty", "summary": "S1"
            }),
            "file_date": date.today()
        })

        self.tag_graph._refresh_engine()
        kg = self.tag_graph.engine.kg
        tag_nodes = [n for n, d in kg.nodes(data=True) if d.get("kind") == "tag"]
        self.assertIn("location/office", tag_nodes)

    def test_query_tag_matching(self):
        # 1. Add some data
        self.tag_graph.remember({
            "prompt": "What is the secret code?",
            "response": json.dumps({
                "who": "Agent X", "what": "Secret Mission", "when": "Midnight", "where": "Underground", "why": "Classified", "summary": "The secret code is 12345."
            }),
            "file_date": date.today()
        })
        
        # 2. Query by tag (case insensitive, hashtag style or keyword)
        messages = self.tag_graph.query("What happened in the #Underground?")
        context = messages[0]["content"]
        self.assertIn("The secret code is 12345.", context)
        
        # Query by keyword matching tag leaf
        messages = self.tag_graph.query("Tell me about the secret mission.")
        context = messages[0]["content"]
        self.assertIn("The secret code is 12345.", context)

    def test_query_content_fallback(self):
        # Add a note with specific unique content but common tags
        self.tag_graph.remember({
            "prompt": "Random info",
            "response": json.dumps({
                "who": "Me", "what": "Notes", "when": "Today", "where": "Home", "why": "Work", "summary": "The blue elephant dances at noon."
            }),
            "file_date": date.today()
        })

        # Query for unique content that isn't in tags
        messages = self.tag_graph.query("When does the blue elephant dance?")
        context = messages[0]["content"]
        self.assertIn("The blue elephant dances at noon.", context)

    def test_query_ontology_expansion(self):
        # Setup hierarchy: animals -> cats -> lions
        ontology_content = "- animals\n    - cats\n        - lions"
        (self.temp_storage / "ontology.md").write_text(ontology_content)
        self.tag_graph._refresh_engine()

        # Add note about lions
        self.tag_graph.remember({
            "prompt": "Big cats",
            "response": json.dumps({
                "who": "Nature", "what": "lions", "when": "Always", "where": "Savanna", "why": "Survival", "summary": "Lions are kings of the jungle."
            }),
            "file_date": date.today()
        })

        # Query for parent tag 'animals' should find the lion note
        messages = self.tag_graph.query("Tell me about #animals.")
        context = messages[0]["content"]
        self.assertIn("Lions are kings of the jungle.", context)

        # Query for 'cats' should also find it
        messages = self.tag_graph.query("Are there any notes about cats?")
        context = messages[0]["content"]
        self.assertIn("Lions are kings of the jungle.", context)

    def test_data_quality_constraints(self):
        # 1. Pass: 'what' is present, and only 1 other category is filled (who and what)
        response_data = {
            "who": "Me",
            "what": "Valid Topic",
            "when": "n/a",
            "where": "n/a",
            "why": "n/a",
            "summary": "This should pass."
        }
        self.tag_graph.remember({
            "prompt": "Pass thin",
            "response": json.dumps(response_data),
            "file_date": date.today()
        })

        # 2. Pass: 'what' is present, plus 2 others (who and when)
        response_data["when"] = "Today"
        self.tag_graph.remember({
            "prompt": "Pass me",
            "response": json.dumps(response_data),
            "file_date": date.today()
        })

    def test_multitag_retrieval(self):
        # Note with multiple people in 'who'
        response_data = {
            "who": ["Michael", "Sarah"],
            "what": "Design Sync",
            "when": "Morning",
            "where": "Office",
            "why": "Planning",
            "summary": "Discussed the new architecture."
        }
        self.tag_graph.remember({
            "prompt": "Sync notes",
            "response": json.dumps(response_data),
            "file_date": date.today()
        })

        # Query for Michael should work
        messages = self.tag_graph.query("What did Michael say?")
        self.assertIn("Discussed the new architecture", messages[0]["content"])

        # Query for Sarah should also work
        messages = self.tag_graph.query("What did Sarah say?")
        self.assertIn("Discussed the new architecture", messages[0]["content"])

    def test_ontology_persistence_on_disk(self):
        # Start with simple ontology
        (self.temp_storage / "ontology.md").write_text("- project")
        self.tag_graph._refresh_engine()

        # Ingest note with NEW tag 'secret_weapon'
        self.tag_graph.remember({
            "prompt": "Top secret",
            "response": json.dumps({
                "who": "Me", "what": "secret_weapon", "when": "Now", "where": "Lab", "why": "Science", "summary": "Code Red"
            }),
            "file_date": date.today()
        })

        # Verify ontology.md on disk was updated
        ontology_text = (self.temp_storage / "ontology.md").read_text()
        self.assertIn("secret_weapon", ontology_text.lower())

    def test_preference_index_uses_existing_ontology_format(self):
        self.tag_graph.remember({
            "prompt": "What exercise do you enjoy?",
            "response": json.dumps({
                "who": [],
                "what": ["activity/running"],
                "when": [],
                "where": [],
                "why": [],
                "extra": ["preference/activity/running"],
                "summary": "",
            }),
            "file_date": date.today(),
        })

        ontology_text = (
            self.temp_storage / "ontology.md"
        ).read_text(encoding="utf-8")
        self.assertIn(
            "- activity\n    - running",
            ontology_text,
        )
        self.assertIn(
            "- preference\n    - activity\n        - running",
            ontology_text,
        )

        note_path = next(
            path
            for path in self.temp_storage.glob("*.md")
            if path.name != "ontology.md"
        )
        note_text = note_path.read_text(encoding="utf-8")
        self.assertIn("#what:activity/running", note_text)
        self.assertIn("#preference/activity/running", note_text)


if __name__ == "__main__":
    unittest.main()
