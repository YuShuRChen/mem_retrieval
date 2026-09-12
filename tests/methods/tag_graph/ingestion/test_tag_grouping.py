"""Tests for deterministic tag similarity grouping."""

import unittest
from src.methods.tag_graph.ingestion.canonical_reuse import compare_canonical_tag_pair
from src.methods.tag_graph.ingestion.errors import GroupResolutionError
from src.methods.tag_graph.ingestion.tag_grouping import (
    GROUP_MATCH_THRESHOLD,
    build_tag_resolution_groups,
)


class TestTagGrouping(unittest.TestCase):
    def test_01_exact_five_field_enriched_input_and_schema_validation(self):
        # Valid 5-field entry
        valid_input = [
            {
                "candidate_id": "u1",
                "candidate_content": "Pottery class is calming.",
                "candidate_type": "fact",
                "category": "what",
                "tag": "activity/pottery_calming",
            }
        ]
        groups = build_tag_resolution_groups(proposed_mappings=valid_input, current_tags=[])
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0].candidate_ids, ("u1",))
        self.assertEqual(groups[0].proposed_tags, ("activity/pottery_calming",))
        self.assertEqual(groups[0].deterministic_outcome, "isolated_new")

        # Missing fields test (missing 'category' or 'tag')
        with self.assertRaises(GroupResolutionError):
            build_tag_resolution_groups(
                proposed_mappings=[{"candidate_id": "u1", "candidate_content": "c", "candidate_type": "fact", "tag": "activity/pottery"}],
                current_tags=[],
            )

        # Independent extra field test (extra 'normalization' or 'extra_key')
        with self.assertRaises(GroupResolutionError):
            build_tag_resolution_groups(
                proposed_mappings=[
                    {
                        "candidate_id": "u1",
                        "candidate_content": "c",
                        "candidate_type": "fact",
                        "category": "what",
                        "tag": "activity/pottery",
                        "normalization": "extra_value",
                    }
                ],
                current_tags=[],
            )

        # Invalid types for EVERY one of the 5 fields:
        # candidate_id: non-str (123), empty (""), whitespace (" u1 ")
        for inv_id in [123, "", " u1 "]:
            with self.assertRaises(GroupResolutionError):
                build_tag_resolution_groups(
                    proposed_mappings=[{"candidate_id": inv_id, "candidate_content": "c", "candidate_type": "fact", "category": "what", "tag": "activity/pottery"}],
                    current_tags=[],
                )

        # candidate_content: non-str ([]), empty (""), whitespace (" ")
        for inv_content in [[], "", " "]:
            with self.assertRaises(GroupResolutionError):
                build_tag_resolution_groups(
                    proposed_mappings=[{"candidate_id": "u1", "candidate_content": inv_content, "candidate_type": "fact", "category": "what", "tag": "activity/pottery"}],
                    current_tags=[],
                )

        # candidate_type: invalid string ("bogus_type"), non-str (None)
        for inv_type in ["bogus_type", None]:
            with self.assertRaises(GroupResolutionError):
                build_tag_resolution_groups(
                    proposed_mappings=[{"candidate_id": "u1", "candidate_content": "c", "candidate_type": inv_type, "category": "what", "tag": "activity/pottery"}],
                    current_tags=[],
                )

        # category: invalid string ("how"), non-str (123)
        for inv_cat in ["how", 123]:
            with self.assertRaises(GroupResolutionError):
                build_tag_resolution_groups(
                    proposed_mappings=[{"candidate_id": "u1", "candidate_content": "c", "candidate_type": "fact", "category": inv_cat, "tag": "activity/pottery"}],
                    current_tags=[],
                )

        # tag: invalid syntax ("invalid tag spaces"), non-canonical ("time/yesterday"), non-str (None)
        for inv_tag in ["invalid tag spaces", "time/yesterday", None]:
            with self.assertRaises(GroupResolutionError):
                build_tag_resolution_groups(
                    proposed_mappings=[{"candidate_id": "u1", "candidate_content": "c", "candidate_type": "fact", "category": "what", "tag": inv_tag}],
                    current_tags=[],
                )

        # Duplicate candidate_id -> rejected
        with self.assertRaises(GroupResolutionError):
            build_tag_resolution_groups(
                proposed_mappings=[
                    {"candidate_id": "u1", "candidate_content": "c1", "candidate_type": "fact", "category": "what", "tag": "activity/p1"},
                    {"candidate_id": "u1", "candidate_content": "c2", "candidate_type": "fact", "category": "what", "tag": "activity/p2"},
                ],
                current_tags=[],
            )

    def test_02_pair_symmetry_and_phase1_parity(self):
        # Symmetry: compare(A, B) equals compare(B, A)
        m1 = compare_canonical_tag_pair("activity/pottery_calming", "activity/pottery_relaxing")
        m2 = compare_canonical_tag_pair("activity/pottery_relaxing", "activity/pottery_calming")
        self.assertIsNotNone(m1)
        self.assertIsNotNone(m2)
        self.assertEqual(m1, m2)
        self.assertEqual(m1.left_tag, "activity/pottery_calming")
        self.assertEqual(m1.right_tag, "activity/pottery_relaxing")
        self.assertEqual(m1.score, 7500)

        # Exact match parity
        m_exact = compare_canonical_tag_pair("activity/swimming", "activity/swimming")
        self.assertIsNotNone(m_exact)
        self.assertEqual(m_exact.score, 10000)
        self.assertEqual(m_exact.reasons, ("exact_match",))

    def test_03_candidate_content_does_not_affect_graph_edges(self):
        # Different candidate contents produce identical grouping structure
        p1 = [
            {"candidate_id": "u1", "candidate_content": "CONTENT A", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming"},
            {"candidate_id": "u2", "candidate_content": "CONTENT B", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_relaxing"},
        ]
        p2 = [
            {"candidate_id": "u1", "candidate_content": "DIFFERENT X", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming"},
            {"candidate_id": "u2", "candidate_content": "DIFFERENT Y", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_relaxing"},
        ]
        g1 = build_tag_resolution_groups(proposed_mappings=p1, current_tags=[])
        g2 = build_tag_resolution_groups(proposed_mappings=p2, current_tags=[])
        self.assertEqual(len(g1), len(g2))
        self.assertEqual(g1[0].proposed_tags, g2[0].proposed_tags)
        self.assertEqual(g1[0].candidate_ids, g2[0].candidate_ids)
        # Note: group_key will differ because content is in semantic key
        self.assertNotEqual(g1[0].group_key, g2[0].group_key)

    def test_04_exact_repeated_and_isolated_deterministic_outcomes(self):
        # Isolated new: 1 proposed tag, 1 candidate, 0 existing alternatives -> isolated_new
        p_iso = [{"candidate_id": "u1", "candidate_content": "c", "candidate_type": "fact", "category": "what", "tag": "activity/unique_tag"}]
        g_iso = build_tag_resolution_groups(proposed_mappings=p_iso, current_tags=[])
        self.assertEqual(g_iso[0].deterministic_outcome, "isolated_new")

        # Exact proposed: 1 proposed tag, 2 candidates, 0 existing alternatives -> exact_proposed
        p_exact_prop = [
            {"candidate_id": "u1", "candidate_content": "c1", "candidate_type": "fact", "category": "what", "tag": "activity/unique_tag"},
            {"candidate_id": "u2", "candidate_content": "c2", "candidate_type": "fact", "category": "what", "tag": "activity/unique_tag"},
        ]
        g_exact_prop = build_tag_resolution_groups(proposed_mappings=p_exact_prop, current_tags=[])
        self.assertEqual(g_exact_prop[0].deterministic_outcome, "exact_proposed")

        # Exact existing: 1 proposed tag, 1 candidate, 1 existing alternative matching exact_match -> exact_existing
        p_exact_exist = [{"candidate_id": "u1", "candidate_content": "c", "candidate_type": "fact", "category": "what", "tag": "activity/swimming"}]
        g_exact_exist = build_tag_resolution_groups(proposed_mappings=p_exact_exist, current_tags=["activity/swimming"])
        self.assertEqual(g_exact_exist[0].deterministic_outcome, "exact_existing")

    def test_05_forest_action_family_groups_and_5999_6000_threshold(self):
        from unittest.mock import patch
        from src.methods.tag_graph.ingestion.canonical_reuse import CanonicalTagPairMatch, compare_canonical_tag_pair
        from src.methods.tag_graph.ingestion.tag_grouping import GROUP_MATCH_THRESHOLD
        self.assertEqual(GROUP_MATCH_THRESHOLD, 6000)

        # Edge scored EXACTLY 6,000 (different roots, family match + shared token)
        m_6000 = compare_canonical_tag_pair("activity/pottery_calming", "subject/pottery_relaxing")
        self.assertIsNotNone(m_6000)
        self.assertEqual(m_6000.score, 6000)
        self.assertGreaterEqual(m_6000.score, GROUP_MATCH_THRESHOLD)
        p_6000 = [
            {"candidate_id": "u1", "candidate_content": "c1", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming"},
            {"candidate_id": "u2", "candidate_content": "c2", "candidate_type": "fact", "category": "what", "tag": "subject/pottery_relaxing"},
        ]
        g_6000 = build_tag_resolution_groups(proposed_mappings=p_6000, current_tags=[])
        self.assertEqual(len(g_6000), 1) # Joined into single group

        # Edge scored EXACTLY 5,999 (sub-threshold exclusion proof)
        p_5999 = [
            {"candidate_id": "u1", "candidate_content": "c1", "candidate_type": "fact", "category": "what", "tag": "activity/tag_5999_a"},
            {"candidate_id": "u2", "candidate_content": "c2", "candidate_type": "fact", "category": "what", "tag": "activity/tag_5999_b"},
        ]

        def mock_compare(t1, t2):
            if set([t1, t2]) == {"activity/tag_5999_a", "activity/tag_5999_b"}:
                return CanonicalTagPairMatch(left_tag="activity/tag_5999_a", right_tag="activity/tag_5999_b", score=5999, reasons=("weak_test_edge",))
            return compare_canonical_tag_pair(t1, t2)

        with patch("src.methods.tag_graph.ingestion.tag_grouping.compare_canonical_tag_pair", side_effect=mock_compare):
            m_5999 = mock_compare("activity/tag_5999_a", "activity/tag_5999_b")
            self.assertIsNotNone(m_5999)
            self.assertEqual(m_5999.score, 5999)
            self.assertLess(m_5999.score, GROUP_MATCH_THRESHOLD)

            g_5999 = build_tag_resolution_groups(proposed_mappings=p_5999, current_tags=[])
            self.assertEqual(len(g_5999), 2) # Excluded, forms 2 separate groups

    def test_06_shared_existing_path_connects_proposed_buckets(self):
        # Exact-plus-strong connectivity: P1 matches E with exact 10,000 edge; P2 matches E with strong 7,500 edge
        p = [
            {"candidate_id": "u1", "candidate_content": "c1", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_relaxing"},
            {"candidate_id": "u2", "candidate_content": "c2", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming"},
        ]
        # Existing alternative E: activity/pottery_relaxing
        g = build_tag_resolution_groups(proposed_mappings=p, current_tags=["activity/pottery_relaxing"])
        self.assertEqual(len(g), 1)
        self.assertEqual(len(g[0].existing_alternatives), 1)
        alt = g[0].existing_alternatives[0]
        self.assertEqual(alt.tag, "activity/pottery_relaxing")
        self.assertEqual(len(alt.matches), 2)
        # Verify match 1 (P1 to E) is exact 10,000 and match 2 (P2 to E) is strong 7,500
        self.assertEqual(alt.matches[0].score, 10000)
        self.assertEqual(alt.matches[1].score, 7500)

    def test_07_transitive_connected_components_and_disjoint_groups(self):
        from src.methods.tag_graph.ingestion.canonical_reuse import compare_canonical_tag_pair
        # P1-P2 score 6,500 >= 6000, P2-P3 score 6,500 >= 6000, but direct P1-P3 score 0 < 6000!
        p1_tag = "activity/pottery_studio_workshop_a"
        p2_tag = "activity/pottery_studio_workshop_b"
        p3_tag = "activity/pottery_studio_class_b"

        m12 = compare_canonical_tag_pair(p1_tag, p2_tag)
        m23 = compare_canonical_tag_pair(p2_tag, p3_tag)
        m13 = compare_canonical_tag_pair(p1_tag, p3_tag)

        self.assertIsNotNone(m12)
        self.assertIsNotNone(m23)
        self.assertGreaterEqual(m12.score, 6000)
        self.assertGreaterEqual(m23.score, 6000)
        self.assertTrue(m13 is None or m13.score < 6000)

        p = [
            {"candidate_id": "u1", "candidate_content": "c1", "candidate_type": "fact", "category": "what", "tag": p1_tag},
            {"candidate_id": "u2", "candidate_content": "c2", "candidate_type": "fact", "category": "what", "tag": p2_tag},
            {"candidate_id": "u3", "candidate_content": "c3", "candidate_type": "fact", "category": "what", "tag": p3_tag},
            {"candidate_id": "u4", "candidate_content": "c4", "candidate_type": "fact", "category": "what", "tag": "vehicle/bus_rapid_express"},
            {"candidate_id": "u5", "candidate_content": "c5", "candidate_type": "fact", "category": "what", "tag": "vehicle/bus_rapid_transit"},
        ]
        groups = build_tag_resolution_groups(proposed_mappings=p, current_tags=[])
        # Transitive Pottery component {P1, P2, P3} + Bus component {P4, P5} = 2 disjoint groups
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[0].candidate_ids, ("u1", "u2", "u3"))
        self.assertEqual(groups[1].candidate_ids, ("u4", "u5"))

    def test_08_match_record_preservation_for_every_proposed_to_existing_edge(self):
        from src.methods.tag_graph.ingestion.canonical_reuse import compare_canonical_tag_pair
        # P1 matches 32 qualifying existing alternatives (score >= 6000)
        p = [{"candidate_id": "u1", "candidate_content": "c1", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming"}]
        current_32 = [f"activity/pottery_relaxing_{i}" for i in range(32)]
        groups = build_tag_resolution_groups(proposed_mappings=p, current_tags=current_32)
        self.assertEqual(len(groups), 1)
        # All 32 qualifying existing paths are preserved in existing_alternatives
        self.assertEqual(len(groups[0].existing_alternatives), 32)
        for alt in groups[0].existing_alternatives:
            self.assertEqual(len(alt.matches), 1)
            expected = compare_canonical_tag_pair(alt.matches[0].proposed_tag, alt.tag)
            self.assertIsNotNone(expected)
            self.assertEqual(alt.matches[0].score, expected.score)
            self.assertEqual(alt.matches[0].reasons, expected.reasons)

    def test_09_deterministic_ordering_under_shuffled_inputs(self):
        p1 = [
            {"candidate_id": "u1", "candidate_content": "c1", "candidate_type": "fact", "category": "what", "tag": "activity/swimming"},
            {"candidate_id": "u2", "candidate_content": "c2", "candidate_type": "fact", "category": "what", "tag": "vehicle/bus"},
        ]
        g1 = build_tag_resolution_groups(proposed_mappings=p1, current_tags=["vehicle/bus", "activity/swimming"])

        # Shuffled current_tags order
        g2 = build_tag_resolution_groups(proposed_mappings=p1, current_tags=["activity/swimming", "vehicle/bus"])
        self.assertEqual(g1, g2)

    def test_10_stable_full_sha_group_key_and_earlier_group_insertion(self):
        p_base = [
            {"candidate_id": "u2", "candidate_content": "pottery class", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming"}
        ]
        g_base = build_tag_resolution_groups(proposed_mappings=p_base, current_tags=[])
        key_base = g_base[0].group_key

        # Insert an unrelated earlier group
        p_inserted = [
            {"candidate_id": "u1", "candidate_content": "bus ride", "candidate_type": "fact", "category": "where", "tag": "vehicle/bus"},
            {"candidate_id": "u2", "candidate_content": "pottery class", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming"},
        ]
        g_inserted = build_tag_resolution_groups(proposed_mappings=p_inserted, current_tags=[])
        self.assertEqual(len(g_inserted), 2)
        # Unrelated group key for u2 remains byte-identical!
        self.assertEqual(g_inserted[1].group_key, key_base)

    def test_11_oversized_components_fall_back_to_per_tag_retention(self):
        # 64 candidates -> accepted
        p_64 = [
            {"candidate_id": f"u{i}", "candidate_content": f"content {i}", "candidate_type": "fact", "category": "what", "tag": "activity/swimming"}
            for i in range(64)
        ]
        g_64 = build_tag_resolution_groups(proposed_mappings=p_64, current_tags=[])
        self.assertEqual(len(g_64), 1)
        self.assertEqual(len(g_64[0].candidate_ids), 64)

        # 65 candidates with one proposed tag do not require a resolution
        # prompt; retain that tag deterministically.
        p_65 = [
            {"candidate_id": f"u{i}", "candidate_content": f"content {i}", "candidate_type": "fact", "category": "what", "tag": "activity/swimming"}
            for i in range(65)
        ]
        g_65 = build_tag_resolution_groups(proposed_mappings=p_65, current_tags=[])
        self.assertEqual(len(g_65), 1)
        self.assertEqual(len(g_65[0].candidate_ids), 65)
        self.assertEqual(
            g_65[0].deterministic_outcome,
            "capacity_retained_proposed",
        )

        # 33 proposed tags in one connected group are partitioned rather than
        # retried as an oversized prompt.
        p_33 = [
            {"candidate_id": f"u{i}", "candidate_content": f"c{i}", "candidate_type": "fact", "category": "what", "tag": f"activity/swimming_pool_{i}"}
            for i in range(33)
        ]
        g_33 = build_tag_resolution_groups(proposed_mappings=p_33, current_tags=[])
        self.assertEqual(len(g_33), 33)
        self.assertTrue(all(
            group.deterministic_outcome == "capacity_retained_proposed"
            for group in g_33
        ))

    def test_15_oversized_single_proposal_existing_alternatives_bounded(self):
        # 40 equally-scored existing alternatives for a single proposed tag:
        # the group must be bounded to 32, with the overflow recorded and the
        # tie-broken (score desc, tag asc) selection order preserved.
        p = [{"candidate_id": "u1", "candidate_content": "c1", "candidate_type": "fact", "category": "what", "tag": "activity/pottery_calming"}]
        current_40 = [f"activity/pottery_relaxing_{i:02d}" for i in range(40)]
        groups = build_tag_resolution_groups(proposed_mappings=p, current_tags=current_40)
        self.assertEqual(len(groups), 1)
        g = groups[0]
        self.assertEqual(len(g.existing_alternatives), 32)
        self.assertEqual(g.existing_alternatives_omitted, 8)
        kept_tags = [alt.tag for alt in g.existing_alternatives]
        self.assertEqual(
            kept_tags,
            sorted(f"activity/pottery_relaxing_{i:02d}" for i in range(32)),
        )

    def test_16_exact_match_and_per_proposal_representatives_survive_bounding(self):
        # Two proposed tags share a connecting existing alternative that is an
        # exact match for P1; 40 more existing tags only strengthen P2's side,
        # forcing the group past the 32-alternative cap.
        p1, p2 = "activity/pottery_relaxing", "activity/pottery_calming"
        connector = "activity/pottery_relaxing"  # exact match for p1
        p2_variants = [f"activity/pottery_calming_variant_{i:02d}" for i in range(40)]
        proposed = [
            {"candidate_id": "u1", "candidate_content": "c1", "candidate_type": "fact", "category": "what", "tag": p1},
            {"candidate_id": "u2", "candidate_content": "c2", "candidate_type": "fact", "category": "what", "tag": p2},
        ]
        current_tags = [connector] + p2_variants

        groups = build_tag_resolution_groups(proposed_mappings=proposed, current_tags=current_tags)
        self.assertEqual(len(groups), 1)
        g = groups[0]
        self.assertLessEqual(len(g.existing_alternatives), 32)
        self.assertEqual(len(g.existing_alternatives), 32)
        self.assertEqual(g.existing_alternatives_omitted, 41 - 32)
        kept_tags = {alt.tag for alt in g.existing_alternatives}
        self.assertIn(connector, kept_tags)
        self.assertTrue(any(any(m.proposed_tag == p1 for m in alt.matches) for alt in g.existing_alternatives))
        self.assertTrue(any(any(m.proposed_tag == p2 for m in alt.matches) for alt in g.existing_alternatives))
        self.assertEqual(g.candidate_ids, ("u1", "u2"))

        import random
        shuffled = list(current_tags)
        random.Random(7).shuffle(shuffled)
        groups_shuffled = build_tag_resolution_groups(proposed_mappings=proposed, current_tags=shuffled)
        g_shuffled = groups_shuffled[0]
        self.assertEqual(g_shuffled.group_key, g.group_key)
        self.assertEqual(
            [alt.tag for alt in g_shuffled.existing_alternatives],
            [alt.tag for alt in g.existing_alternatives],
        )

    def test_12_malformed_preference_alias_na_exclusions_and_immutability(self):
        p = [{"candidate_id": "u1", "candidate_content": "c", "candidate_type": "fact", "category": "what", "tag": "activity/swimming"}]
        import copy
        p_copy = copy.deepcopy(p)

        # current_tags containing NA, preference/..., alias:..., and malformed tags are excluded from existing alternatives
        current_tags_with_invalid = [
            "activity/swimming",
            "NA",
            "preference/activity/swimming",
            "alias:activity/swim",
            "invalid tag spaces",
        ]
        groups = build_tag_resolution_groups(proposed_mappings=p, current_tags=current_tags_with_invalid)
        self.assertEqual(len(groups), 1)
        # Only valid canonical tag activity/swimming is considered an existing alternative
        self.assertEqual(groups[0].deterministic_outcome, "exact_existing")
        self.assertEqual(p, p_copy)

    def test_13_forged_group_key_and_invalid_outcome_rejection(self):
        from src.methods.tag_graph.ingestion.tag_grouping import TagResolutionGroup, verify_group_key
        p = [{"candidate_id": "u1", "candidate_content": "pottery class", "candidate_type": "fact", "category": "what", "tag": "activity/pottery"}]
        g = build_tag_resolution_groups(proposed_mappings=p, current_tags=[])[0]

        # Valid key -> verify passes
        verify_group_key(g, p)

        # Forged key (64 zeroes) -> raises GroupResolutionError
        forged_g = TagResolutionGroup(
            group_key="0" * 64,
            candidate_ids=g.candidate_ids,
            proposed_tags=g.proposed_tags,
            existing_alternatives=g.existing_alternatives,
            deterministic_outcome=g.deterministic_outcome,
        )
        with self.assertRaises(GroupResolutionError):
            verify_group_key(forged_g, p)

        # Invalid outcome -> raises GroupResolutionError
        bad_outcome_g = TagResolutionGroup(
            group_key=g.group_key,
            candidate_ids=g.candidate_ids,
            proposed_tags=g.proposed_tags,
            existing_alternatives=g.existing_alternatives,
            deterministic_outcome="bogus_invalid_outcome",
        )
        with self.assertRaises(GroupResolutionError):
            verify_group_key(bad_outcome_g, p)

    def test_14_protected_semantic_distinction_matrix(self):
        pairs = [
            # Negation
            ("constraint/no_dogs", "constraint/allows_dogs"),
            # Numeric quantity
            ("quantity/two_dogs", "quantity/three_dogs"),
            # Condition
            ("activity/summer_hiking", "activity/winter_hiking"),
            # Participant / Owner
            ("entity/user_dog", "entity/friend_dog"),
            # Relationship / Direction
            ("person/parent", "person/child"),
            # Subtype
            ("activity/mountain_hiking", "activity/trail_hiking"),
            # Time / Location
            ("activity/morning_run", "activity/evening_run"),
            ("activity/park_run", "activity/gym_run"),
            # Reason / Purpose / Outcome
            ("activity/exercise_run", "activity/commute_run"),
        ]

        for tag1, tag2 in pairs:
            p = [
                {"candidate_id": "u1", "candidate_content": "c1", "candidate_type": "fact", "category": "what", "tag": tag1},
                {"candidate_id": "u2", "candidate_content": "c2", "candidate_type": "fact", "category": "what", "tag": tag2},
            ]
            groups = build_tag_resolution_groups(proposed_mappings=p, current_tags=[])
            # Protected distinctions must NOT be merged into a deterministic consensus outcome
            if len(groups) == 1:
                self.assertIsNone(
                    groups[0].deterministic_outcome,
                    f"Protected pair {tag1} vs {tag2} must not produce deterministic_outcome {groups[0].deterministic_outcome!r}"
                )
            else:
                self.assertEqual(len(groups), 2)


if __name__ == "__main__":
    unittest.main()
