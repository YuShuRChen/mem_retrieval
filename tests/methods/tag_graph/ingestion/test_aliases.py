"""Unit tests for Stage 3 deterministic surface alias generation."""

import unittest
from src.methods.tag_graph.ingestion.aliases import (
    candidate_aliases,
    derive_turn_aliases,
    is_valid_surface_alias,
)
from src.methods.tag_graph.graph import OntologyGraph


class TestStage3AliasDerivation(unittest.TestCase):
    def test_1_entity_alias(self):
        candidate = {
            "id": "u1",
            "type": "entity",
            "content": "AutoCare Plus",
            "evidence": "AutoCare Plus",
        }
        canonical = "organization/autocare_plus"
        aliases = candidate_aliases(candidate, canonical)
        self.assertEqual(aliases, ["AutoCare Plus"])

    def test_2_unicode(self):
        candidate = {
            "id": "u2",
            "type": "entity",
            "content": "senora martinez",
            "evidence": "Señora Martinez",
        }
        canonical = "person/senora_martinez"
        aliases = candidate_aliases(candidate, canonical)
        self.assertEqual(aliases, ["Señora Martinez"])

    def test_3_punctuation(self):
        candidate = {
            "id": "u3",
            "type": "organization",
            "content": "carlos bakery",
            "evidence": "Carlo's Bakery",
        }
        canonical = "organization/carlos_bakery"
        aliases = candidate_aliases(candidate, canonical)
        self.assertEqual(aliases, ["Carlo's Bakery"])

    def test_4_normalized_duplicate(self):
        candidate = {
            "id": "u4",
            "type": "software",
            "content": "PostgreSQL",
            "evidence": "PostgreSQL",
        }
        canonical = "software/postgresql"
        aliases = candidate_aliases(candidate, canonical)
        self.assertEqual(aliases, ["PostgreSQL"])

    def test_5_generic_entity_rejection(self):
        candidate = {
            "id": "u5",
            "type": "entity",
            "content": "the company",
            "evidence": "the company",
        }
        canonical = "organization/some_company"
        aliases = candidate_aliases(candidate, canonical)
        self.assertEqual(aliases, [])

        self.assertFalse(is_valid_surface_alias("this place", "location/place"))
        self.assertFalse(is_valid_surface_alias("it", "object/item"))

    def test_6_sentence_like_rejection(self):
        candidate = {
            "id": "u6",
            "type": "entity",
            "content": "AutoCare Plus repaired the brakes yesterday",
            "evidence": "AutoCare Plus repaired the brakes yesterday",
        }
        canonical = "event/car_repair"
        aliases = candidate_aliases(candidate, canonical)
        self.assertEqual(aliases, [])

    def test_7_non_entity_candidate_rejection(self):
        candidate = {
            "id": "u7",
            "type": "constraint",
            "content": "boat holds one item",
            "evidence": "boat holds one item",
        }
        canonical = "constraint/boat_capacity"
        aliases = candidate_aliases(candidate, canonical)
        self.assertEqual(aliases, [])

    def test_8_determinism(self):
        candidates = [
            {"id": "u1", "type": "entity", "content": "AutoCare Plus", "evidence": "AutoCare Plus"},
            {"id": "u2", "type": "person", "content": "senora martinez", "evidence": "Señora Martinez"},
        ]
        retained_mappings = [
            {"tag": "organization/autocare_plus", "candidate_ids": ["u1"]},
            {"tag": "person/senora_martinez", "candidate_ids": ["u2"]},
        ]
        res1 = derive_turn_aliases(retained_mappings, candidates)
        res2 = derive_turn_aliases(retained_mappings, candidates)
        self.assertEqual(res1, res2)
        self.assertEqual(
            res1,
            {
                "organization/autocare_plus": ["AutoCare Plus"],
                "person/senora_martinez": ["Señora Martinez"],
            },
        )

    def test_stage_3_completion_criterion(self):
        candidates = [
            {
                "id": "u1",
                "type": "entity",
                "content": "AutoCare Plus",
                "evidence": "AutoCare Plus",
            }
        ]
        retained_mappings = [
            {
                "tag": "organization/autocare_plus",
                "candidate_ids": ["u1"],
            }
        ]
        derived = derive_turn_aliases(retained_mappings, candidates)
        self.assertEqual(derived, {"organization/autocare_plus": ["AutoCare Plus"]})

        ontology = OntologyGraph()
        ontology.add_tag("organization/autocare_plus")
        # Stage 3 produces derived alias map without mutating ontology graph yet
        self.assertFalse(ontology.is_alias("alias:organization/autocare_plus:autocare_plus"))
        self.assertEqual(ontology.get_aliases("organization/autocare_plus"), [])


if __name__ == "__main__":
    unittest.main()
