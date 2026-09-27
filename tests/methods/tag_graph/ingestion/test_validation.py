import unittest
import json
from src.methods.tag_graph.ingestion.errors import (
    IngestionResponseError,
    MappingValidationError,
    StructuralResponseError,
)
from src.methods.tag_graph.ingestion.validation import (
    check_evidence_in_source,
    validate_concept_response_generator,
    validate_mapping_response_generator,
    transliterate_tag,
    validate_tag_path,
    validate_final_tag_path,
    coerce_text_field,
    coerce_tag_list,
    validate_extraction,
    extract_json_with_key,
)
from src.llm.errors import LLMResponseParseError

class TestValidation(unittest.TestCase):
    def test_evidence_matching(self):
        source = "This is a simple sentence. The concatenate mat. We also saw the elephant."

        # Exact match
        self.assertTrue(check_evidence_in_source("simple sentence", source))
        # Capitalization differences
        self.assertTrue(check_evidence_in_source("SIMPLE SENTENCE", source))
        # Punctuation differences
        self.assertTrue(check_evidence_in_source("simple, sentence.", source))
        # Markdown formatting
        self.assertTrue(check_evidence_in_source("**simple** `sentence`", source))
        # Unicode normalization
        self.assertTrue(check_evidence_in_source("simple\u00a0sentence", source))
        # Curly quotation marks
        self.assertTrue(check_evidence_in_source("“simple” sentence", source))

        # Ellipsized wildcard evidence is rejected as noncontiguous
        self.assertFalse(check_evidence_in_source("simple sentence...the elephant", source))
        self.assertFalse(check_evidence_in_source("simple sentence…the elephant", source))


        # Ellipsized in wrong order
        self.assertFalse(check_evidence_in_source("the elephant...simple sentence", source))

        # Token-boundary rejection
        self.assertFalse(check_evidence_in_source("cat", source)) # Matches 'concatenate' in character search, but not word-based
        self.assertFalse(check_evidence_in_source("he", source))  # Matches 'the', but not word-based

        # Paraphrased
        self.assertFalse(check_evidence_in_source("easy sentence", source))

        # Only in history (returns False for check against current source)
        self.assertFalse(check_evidence_in_source("history evidence", source))

    def test_concept_response_handling(self):
        source = "I love eating delicious apples here."
        history = "Previously user said they hate oranges."

        validator = validate_concept_response_generator(source, history)
           # Normal response
        data = {
            "concepts": [
                {"type": "preference", "category": "what", "content": "likes apples", "evidence": "love eating delicious apples"}
            ]
        }
        validator(data)
        self.assertEqual(len(data["concepts"]), 1)
        self.assertEqual(data["concepts"][0]["type"], "preference")

        # Single concept object
        data = {
            "concepts": {"type": "preference", "category": "what", "content": "likes apples", "evidence": "love eating delicious apples"}
        }
        validator(data)
        self.assertEqual(len(data["concepts"]), 1)

        # Singleton string lists for fields
        data = {
            "concepts": [
                {"type": ["preference"], "category": ["what"], "content": ["likes apples"], "evidence": ["love eating delicious apples"]}
            ]
        }
        validator(data)
        self.assertEqual(data["concepts"][0]["type"], "preference")

        # Scalar content/evidence
        data = {
            "concepts": [
                {"type": "preference", "category": "what", "content": 123, "evidence": "love eating delicious apples"}
            ]
        }
        validator(data)
        self.assertEqual(data["concepts"][0]["content"], "123")

        # Missing fields
        data = {
            "concepts": [
                {"type": "preference", "category": "what", "content": "likes apples"}
            ]
        }
        with self.assertRaises(StructuralResponseError):
            validator(data)

        # Empty fields
        data = {
            "concepts": [
                {"type": "preference", "category": "what", "content": "", "evidence": "love eating delicious apples"}
            ]
        }
        validator(data)
        self.assertEqual(
            data["concepts"][0]["content"],
            "love eating delicious apples",
        )

        # Non-dictionary concept entry
        data = {
            "concepts": ["invalid_concept"]
        }
        with self.assertRaises(StructuralResponseError):
            validator(data)

        # Explicit empty list
        data = {"concepts": []}
        validator(data)
        self.assertEqual(data["concepts"], [])

    def test_concept_response_limit_keeps_priority_order(self):
        evidence = [f"item {index}" for index in range(15)]
        data = {
            "concepts": [
                {
                    "type": "fact",
                    "category": "what",
                    "content": value,
                    "evidence": value,
                }
                for value in evidence
            ]
        }
        logs = []
        validator = validate_concept_response_generator(
            " ".join(evidence),
            "",
            log_fn=logs.append,
            max_concepts=12,
        )

        validator(data)

        self.assertEqual(len(data["concepts"]), 12)
        self.assertEqual(
            [concept["content"] for concept in data["concepts"]],
            evidence[:12],
        )
        self.assertTrue(any("[CONCEPT LIMIT]" in line for line in logs))

        source = "I love eating delicious apples here."
        history = "Previously user said they hate oranges."
        validator = validate_concept_response_generator(source, history)

        # Mixed valid and malformed concepts retain the valid candidate.
        data = {
            "concepts": [
                {"type": "preference", "category": "what", "content": "likes apples", "evidence": "love eating delicious apples"},
                {"type": "preference"}
            ]
        }
        validator(data)
        self.assertEqual(len(data["concepts"]), 1)
        self.assertEqual(data["concepts"][0]["content"], "likes apples")

        # Mixed valid and unsupported concepts retain the grounded candidate.
        data = {
            "concepts": [
                {"type": "preference", "category": "what", "content": "likes apples", "evidence": "love eating delicious apples"},
                {"type": "preference", "category": "what", "content": "likes grapes", "evidence": "love eating grapes"}
            ]
        }
        validator(data)
        self.assertEqual(len(data["concepts"]), 1)
        self.assertEqual(data["concepts"][0]["content"], "likes apples")

        # All concepts being history leaks
        data = {
            "concepts": [
                {"type": "preference", "category": "what", "content": "hates oranges", "evidence": "hate oranges"}
            ]
        }
        validator_soft = validate_concept_response_generator(source, history)
        with self.assertRaises(StructuralResponseError):
            validator_soft(data, soft=True)

        # A nonempty all-invalid attempt is not reinterpreted as semantic empty.
        data = {
            "concepts": [
                {"type": "preference", "category": "what", "content": "likes grapes", "evidence": "love eating grapes"}
            ]
        }
        with self.assertRaises(StructuralResponseError):
            validator_soft(data, soft=True)

    def test_concept_response_normalizes_types_and_exact_duplicates(self):
        validator = validate_concept_response_generator(
            "I like apples",
            "",
            allowed_types={"preference", "fact"},
        )
        data_valid = {
            "concepts": [
                {
                    "type": "Preferences",
                    "category": "what",
                    "content": "likes apples",
                    "evidence": "I like apples",
                },
                {
                    "type": "preference",
                    "category": "what",
                    "content": "  likes apples  ",
                    "evidence": "I like apples",
                },
            ]
        }
        validator(data_valid)
        self.assertEqual(
            data_valid["concepts"],
            [
                {
                    "type": "preference",
                    "category": "what",
                    "content": "likes apples",
                    "evidence": "I like apples",
                },
            ],
        )

        data_unexpected = {
            "concepts": [
                {
                    "type": "unexpected label",
                    "category": "what",
                    "content": "apples are liked",
                    "evidence": "I like apples",
                },
            ]
        }
        with self.assertRaises(StructuralResponseError):
            validator(data_unexpected)



    def test_tag_normalization_and_validation(self):
        # lowercase conversion & spaces to underscores
        self.assertEqual(transliterate_tag("Animal/Fox Cub"), "animal/fox_cub")
        # Latin diacritic removal
        self.assertEqual(transliterate_tag("café/boisson"), "cafe/boisson")

        # Valid depth, including a root-level fallback
        validate_tag_path("animal")
        validate_tag_path("animal/fox")
        validate_tag_path("animal/fox/red")
        validate_tag_path("animal/fox/red/north")
        validate_tag_path("animal/fox/red/north/extra")
        validate_tag_path("animal/fox/red/north/extra/detail")

        # Invalid depth
        with self.assertRaises(ValueError):
            validate_tag_path("animal/fox/red/north/extra/detail/overflow")

        # Leading / trailing / repeated slash
        with self.assertRaises(ValueError):
            validate_tag_path("/animal/fox")
        with self.assertRaises(ValueError):
            validate_tag_path("animal/fox/")
        with self.assertRaises(ValueError):
            validate_tag_path("animal//fox")

        # Surrounding whitespace is rejected per Amendment 001
        for ws_tag in (" animal/fox ", " animal", "animal/fox ", " animal/fox"):
            with self.subTest(ws_tag=ws_tag), self.assertRaisesRegex(
                StructuralResponseError,
                "whitespace",
            ):
                validate_tag_path(ws_tag)

        # Category prefix
        with self.assertRaises(ValueError):
            validate_tag_path("what:animal/fox")

        # Periods in decimal values
        validate_tag_path("duration/1.5_hours")

        # Invalid trailing or repeated periods
        with self.assertRaises(ValueError):
            validate_tag_path("duration/1.5_hours.")
        with self.assertRaises(ValueError):
            validate_tag_path("duration/1..5_hours")

        # Invalid punctuation
        with self.assertRaises(ValueError):
            validate_tag_path("animal/fox!")

        # Placeholder path components do not encode a reusable concept.
        for tag in (
            "experience/fishing/none",
            "experience/fishing/unknown",
            "experience/fishing/n_a",
            "experience/fishing/n/a",
        ):
            with self.subTest(tag=tag), self.assertRaisesRegex(
                ValueError,
                "placeholder component",
            ):
                validate_tag_path(tag)

        # Explicit absence and uncertainty are meaningful when expressed as
        # substantive semantic components rather than placeholders.
        validate_tag_path("membership/rina/no_current_club_membership")
        validate_tag_path("knowledge/rina/not_known")

        # Preference indexes are added by Python after Pass 4. Their semantic
        # base path still obeys the ordinary six-component limit.
        validate_final_tag_path(
            "preference/media/show/that/character/world_realization/season_one"
        )
        with self.assertRaises(ValueError):
            validate_final_tag_path(
                "preference/media/show/that/character/world_realization/season_one/finale"
            )

    def test_pass3_mapping_validation(self):
        candidates = [
            {
                "id": "c1",
                "type": "fact",
                "category": "what",
                "content": "likes tea",
                "evidence": "love tea",
            }
        ]
        validator = validate_mapping_response_generator(candidates)

        # Complete exact candidate coverage
        data = {
            "mappings": [
                {"candidate_id": "c1", "category": "what", "tag": "food/tea"}
            ]
        }
        validator(data)

        # Missing candidate
        data = {"mappings": []}
        with self.assertRaises(ValueError):
            validator(data)

        # Duplicate candidate
        data = {
            "mappings": [
                {"candidate_id": "c1", "category": "what", "tag": "food/tea"},
                {"candidate_id": "c1", "category": "what", "tag": "food/tea"}
            ]
        }
        with self.assertRaises(ValueError):
            validator(data)

        # Unknown candidate
        data = {
            "mappings": [
                {"candidate_id": "c1", "category": "what", "tag": "food/tea"},
                {"candidate_id": "c2", "category": "what", "tag": "food/tea"}
            ]
        }
        with self.assertRaises(ValueError):
            validator(data)

        # Extra mapping
        data = {
            "mappings": [
                {"candidate_id": "c1", "category": "what", "tag": "food/tea"},
                {"candidate_id": "unknown", "category": "what", "tag": "food/tea"}
            ]
        }
        with self.assertRaises(ValueError):
            validator(data)

        # An LLM-supplied category is ignored in favor of the candidate.
        data = {
            "mappings": [
                {"candidate_id": "c1", "category": "topic", "tag": "food/tea"}
            ]
        }
        validator(data)
        self.assertEqual(data["mappings"][0]["category"], "what")

        # Casing and surrounding whitespace
        data = {
            "mappings": [
                {"candidate_id": "c1", "category": "  What  ", "tag": "food/tea"}
            ]
        }
        validator(data)
        self.assertEqual(data["mappings"][0]["category"], "what")

        # Single mapping object
        data = {
            "mappings": {"candidate_id": "c1", "category": "what", "tag": "food/tea"}
        }
        validator(data)
        self.assertEqual(len(data["mappings"]), 1)

        # Stringified JSON mapping list
        data = {
            "mappings": '[{"candidate_id": "c1", "category": "what", "tag": "food/tea"}]'
        }
        validator(data)
        self.assertEqual(len(data["mappings"]), 1)

        # Invalid tag syntax
        data = {
            "mappings": [
                {"candidate_id": "c1", "category": "what", "tag": "food/"}
            ]
        }
        with self.assertRaises(ValueError):
            validator(data)

    def test_pass3_allows_semantically_unusual_category_tag_pairs(self):
        candidates = [
            {
                "id": "c1",
                "type": "entity",
                "category": "who",
                "content": "the talking tree",
                "evidence": "the talking tree",
            },
            {
                "id": "c2",
                "type": "location",
                "category": "where",
                "content": "on the bus",
                "evidence": "on the bus",
            },
        ]
        data = {
            "mappings": [
                {"candidate_id": "c1", "tag": "object/talking_tree"},
                {"candidate_id": "c2", "tag": "vehicle/bus"},
            ]
        }

        validate_mapping_response_generator(candidates)(data)

        self.assertEqual(
            [(item["category"], item["tag"]) for item in data["mappings"]],
            [("who", "object/talking_tree"), ("where", "vehicle/bus")],
        )

    def test_pass3_recovers_preference_prefix_when_remainder_is_a_complete_path(self):
        # "preference/activity/running" is a safe recovery: the remainder
        # after stripping the reserved prefix is already a complete,
        # unambiguous 2-component semantic path.
        candidates = [
            {
                "id": "u1",
                "type": "preference",
                "category": "what",
                "content": "likes running",
                "evidence": "I like running",
            }
        ]
        validator = validate_mapping_response_generator(candidates)

        data = {
            "mappings": [
                {
                    "candidate_id": "u1",
                    "category": "what",
                    "tag": "preference/activity/running",
                }
            ]
        }
        validator(data)
        self.assertEqual(data["mappings"][0]["tag"], "activity/running")
        self.assertNotIn("is_preference", data["mappings"][0])

        data = {
            "mappings": [
                {
                    "candidate_id": "u1",
                    "category": "what",
                    "tag": "activity/running",
                }
            ]
        }
        validator(data)

    def test_pass3_rejects_preference_prefix_with_single_component_remainder(self):
        # "preference/running" has no safe recovery: stripping the reserved
        # prefix leaves a single, ambiguous component. Inventing a parent
        # from the candidate's type is exactly the bug this guards against --
        # the recovery must fail loudly here, not silently produce "running".
        candidates = [
            {
                "id": "u1",
                "type": "preference",
                "category": "what",
                "content": "likes running",
                "evidence": "I like running",
            }
        ]
        validator = validate_mapping_response_generator(candidates)

        data = {
            "mappings": [
                {
                    "candidate_id": "u1",
                    "category": "what",
                    "tag": "preference/running",
                }
            ]
        }
        with self.assertRaisesRegex(
            StructuralResponseError,
            r"Candidate u1 used the reserved preference/ prefix",
        ):
            validator(data)

    def test_pass3_rejects_doubled_preference_prefix(self):
        # "preference/preference/running": stripping the reserved prefix
        # ONCE leaves "preference/running" -- which has a "/" and would have
        # been (wrongly) accepted as "already a complete path" by a check
        # that only tested for the presence of a slash. It is still not an
        # ordinary semantic path: its own first component is the reserved
        # word "preference". This must be rejected, not silently reduced to
        # "preference/running" and treated as safe.
        candidates = [
            {
                "id": "u1",
                "type": "preference",
                "category": "what",
                "content": "likes running",
                "evidence": "I like running",
            }
        ]
        validator = validate_mapping_response_generator(candidates)

        data = {
            "mappings": [
                {
                    "candidate_id": "u1",
                    "category": "what",
                    "tag": "preference/preference/running",
                }
            ]
        }
        with self.assertRaisesRegex(
            StructuralResponseError,
            r"Candidate u1 used the reserved preference/ prefix",
        ):
            validator(data)

    def test_pass3_rejects_bare_preference_prefix_with_trailing_slash(self):
        # "preference/" with nothing after it must also raise INSIDE
        # _recover_reserved_preference_tag (candidate-ID-scoped), not fall
        # through to a generic downstream empty-tag error.
        candidates = [
            {
                "id": "u1",
                "type": "preference",
                "category": "what",
                "content": "likes running",
                "evidence": "I like running",
            }
        ]
        validator = validate_mapping_response_generator(candidates)

        data = {
            "mappings": [
                {
                    "candidate_id": "u1",
                    "category": "what",
                    "tag": "preference/",
                }
            ]
        }
        with self.assertRaisesRegex(
            StructuralResponseError,
            r"Candidate u1 used the reserved preference/ prefix",
        ):
            validator(data)

    def test_pass3_rejects_ambiguous_preference_recovery_regardless_of_candidate_type(self):
        # The candidate type must never be used to guess an ontology parent
        # for a single-component remainder -- confirm this holds even for a
        # non-"preference" candidate type, where a type-based parent guess
        # would previously have been attempted.
        candidates = [
            {
                "id": "u1",
                "type": "fact",
                "category": "what",
                "content": "trying new things is refreshing",
                "evidence": "I find trying new things refreshing",
            }
        ]
        validator = validate_mapping_response_generator(candidates)

        data = {
            "mappings": [
                {
                    "candidate_id": "u1",
                    "category": "what",
                    "tag": "preference/trying_new_things_refreshing",
                }
            ]
        }
        with self.assertRaisesRegex(
            StructuralResponseError,
            r"Candidate u1 used the reserved preference/ prefix",
        ):
            validator(data)

    def test_phase3_pass3_root_normalization_and_provenance(self):
        candidates = [
            {"id": "u1", "type": "fact", "category": "when", "content": "yesterday"},
            {"id": "u2", "type": "fact", "category": "what", "content": "time management"},
            {"id": "u3", "type": "preference", "category": "what", "content": "prefers running"},
        ]
        validator = validate_mapping_response_generator(candidates)

        raw_data = {
            "mappings": [
                {"candidate_id": "u1", "tag": "time/yesterday"},
                {"candidate_id": "u2", "tag": "activity/time_management"},
                {"candidate_id": "u3", "tag": "preference/time/yesterday"},
            ]
        }
        validator(raw_data)

        m1 = raw_data["mappings"][0]
        self.assertEqual(m1["tag"], "temporal/yesterday")
        self.assertEqual(m1["normalization"], {
            "original_tag": "time/yesterday",
            "reserved_preference_prefix_recovered": False,
            "canonical_root_rewritten": True,
            "clock_separator_normalized": False,
        })

        m2 = raw_data["mappings"][1]
        self.assertEqual(m2["tag"], "activity/time_management")
        self.assertEqual(m2["normalization"], {
            "original_tag": "activity/time_management",
            "reserved_preference_prefix_recovered": False,
            "canonical_root_rewritten": False,
            "clock_separator_normalized": False,
        })

        m3 = raw_data["mappings"][2]
        self.assertEqual(m3["tag"], "temporal/yesterday")
        self.assertEqual(m3["normalization"], {
            "original_tag": "preference/time/yesterday",
            "reserved_preference_prefix_recovered": True,
            "canonical_root_rewritten": True,
            "clock_separator_normalized": False,
        })

        self.assertEqual(raw_data["_metrics"]["canonical_root_rewrites"], 2)
        self.assertEqual(raw_data["_metrics"]["recovered_reserved_preference_prefixes"], 1)

        import copy
        cached_data = copy.deepcopy(raw_data)
        validator(cached_data)
        self.assertEqual(cached_data, raw_data)

    def test_phase3_normalizes_only_valid_whole_clock_components(self):
        candidates = [
            {
                "id": "u1",
                "type": "temporal",
                "category": "when",
                "content": "appointment at 12:30 PM",
            }
        ]
        validator = validate_mapping_response_generator(candidates)
        data = {
            "mappings": [
                {"candidate_id": "u1", "tag": "schedule/12:30_pm"}
            ]
        }

        validator(data)

        self.assertEqual(data["mappings"][0]["tag"], "schedule/12_30_pm")
        self.assertTrue(
            data["mappings"][0]["normalization"][
                "clock_separator_normalized"
            ]
        )
        self.assertEqual(data["_metrics"]["clock_separator_normalizations"], 1)

    def test_phase3_does_not_treat_category_prefix_as_clock_syntax(self):
        candidates = [
            {"id": "u1", "type": "fact", "category": "what", "content": "a fact"}
        ]
        validator = validate_mapping_response_generator(candidates)

        with self.assertRaises(MappingValidationError) as raised:
            validator(
                {
                    "mappings": [
                        {"candidate_id": "u1", "tag": "what:activity/running"}
                    ]
                }
            )

        self.assertEqual(raised.exception.code, "illegal_category_prefix")
        self.assertEqual(raised.exception.candidate_id, "u1")
        self.assertEqual(
            raised.exception.rejected_tag, "what:activity/running"
        )

    def test_phase3_overdeep_and_brace_paths_have_structured_issues(self):
        candidates = [
            {"id": "u1", "type": "fact", "category": "what", "content": "a fact"}
        ]
        validator = validate_mapping_response_generator(candidates)

        with self.assertRaises(MappingValidationError) as overdeep:
            validator(
                {
                    "mappings": [
                        {"candidate_id": "u1", "tag": "a/b/c/d/e/f/g"}
                    ]
                }
            )
        self.assertEqual(overdeep.exception.code, "path_too_deep")
        self.assertEqual(overdeep.exception.details["component_count"], 7)

        with self.assertRaises(MappingValidationError) as placeholder:
            validator(
                {
                    "mappings": [
                        {"candidate_id": "u1", "tag": "activity/{name}"}
                    ]
                }
            )
        self.assertEqual(placeholder.exception.code, "placeholder_syntax")

    def test_phase3_candidate_coverage_failures_have_structured_issues(self):
        candidates = [
            {"id": "u1", "type": "fact", "category": "what", "content": "one"},
            {"id": "u2", "type": "fact", "category": "what", "content": "two"},
        ]
        validator = validate_mapping_response_generator(candidates)

        with self.assertRaises(MappingValidationError) as raised:
            validator(
                {
                    "mappings": [
                        {"candidate_id": "u1", "tag": "number/one"}
                    ]
                }
            )

        self.assertEqual(
            raised.exception.code, "incomplete_candidate_coverage"
        )
        self.assertEqual(
            raised.exception.details["missing_candidate_ids"], ["u2"]
        )

    def test_phase3_reuses_legacy_success_cache_without_clock_flag(self):
        candidates = [
            {"id": "u1", "type": "fact", "category": "what", "content": "running"}
        ]
        validator = validate_mapping_response_generator(candidates)
        cached = {
            "mappings": [
                {
                    "candidate_id": "u1",
                    "category": "what",
                    "tag": "activity/running",
                    "normalization": {
                        "original_tag": "activity/running",
                        "reserved_preference_prefix_recovered": False,
                        "canonical_root_rewritten": False,
                    },
                }
            ],
            "_metrics": {
                "proposed": 1,
                "retained": 1,
                "discarded": 0,
                "expected_candidates": 1,
                "lost_candidates": 0,
                "lost_candidate_ids": [],
            },
        }

        validator(cached)

        self.assertFalse(
            cached["mappings"][0]["normalization"][
                "clock_separator_normalized"
            ]
        )

    def test_phase3_v1_cached_mapping_rejected(self):
        candidates = [{"id": "u1", "type": "fact", "category": "when", "content": "yesterday"}]
        validator = validate_mapping_response_generator(candidates)

        v1_cached = {
            "mappings": [
                {"candidate_id": "u1", "category": "when", "tag": "temporal/yesterday"}
            ],
            "_metrics": {"proposed": 1, "retained": 1, "expected_candidates": 1},
        }
        with self.assertRaises(StructuralResponseError):
            validator(v1_cached)

    def test_phase3_forged_normalization_record_rejected(self):
        candidates = [{"id": "u1", "type": "fact", "category": "when", "content": "yesterday"}]
        validator = validate_mapping_response_generator(candidates)

        forged_cached = {
            "mappings": [
                {
                    "candidate_id": "u1",
                    "category": "when",
                    "tag": "temporal/yesterday",
                    "normalization": {
                        "original_tag": "time/yesterday",
                        "reserved_preference_prefix_recovered": False,
                        "canonical_root_rewritten": False,
                    },
                }
            ]
        }
        with self.assertRaises(StructuralResponseError):
            validator(forged_cached)

    def test_phase3_late_invalid_mapping_commits_no_partial_data(self):
        candidates = [
            {"id": "u1", "type": "fact", "category": "when", "content": "yesterday"},
            {"id": "u2", "type": "fact", "category": "what", "content": "invalid"},
        ]
        validator = validate_mapping_response_generator(candidates)

        raw_data = {
            "mappings": [
                {"candidate_id": "u1", "tag": "time/yesterday"},
                {"candidate_id": "u2", "tag": "invalid/path//syntax"},
            ]
        }

        import copy
        raw_copy = copy.deepcopy(raw_data)
        with self.assertRaises(StructuralResponseError):
            validator(raw_data)

        self.assertEqual(raw_data, raw_copy)

    def test_phase3_late_invalid_stringified_mappings_commits_no_data_or_type_mutation(self):
        candidates = [
            {"id": "u1", "type": "fact", "category": "when", "content": "yesterday"},
            {"id": "u2", "type": "fact", "category": "what", "content": "invalid"},
        ]
        validator = validate_mapping_response_generator(candidates)

        raw_data = {
            "mappings": '[{"candidate_id": "u1", "tag": "time/yesterday"}, {"candidate_id": "u2", "tag": "invalid/path//syntax"}]'
        }

        import copy
        raw_copy = copy.deepcopy(raw_data)
        with self.assertRaises(StructuralResponseError):
            validator(raw_data)

        self.assertEqual(raw_data, raw_copy)
        self.assertIsInstance(raw_data["mappings"], str)

    def test_phase3_candidate_ordering_preserved_when_model_reverses_order(self):
        candidates = [
            {"id": "u1", "type": "fact", "category": "when", "content": "first"},
            {"id": "u2", "type": "fact", "category": "what", "content": "second"},
        ]
        validator = validate_mapping_response_generator(candidates)

        # Model returns u2 first, then u1
        raw_data = {
            "mappings": [
                {"candidate_id": "u2", "tag": "time/tomorrow"},
                {"candidate_id": "u1", "tag": "time/yesterday"},
            ]
        }

        validator(raw_data)
        self.assertEqual(
            [m["candidate_id"] for m in raw_data["mappings"]],
            ["u1", "u2"],
        )

    def test_phase3_mixed_provenance_rejected(self):
        candidates = [
            {"id": "u1", "type": "fact", "category": "when", "content": "first"},
            {"id": "u2", "type": "fact", "category": "what", "content": "second"},
        ]
        validator = validate_mapping_response_generator(candidates)

        # One cached-style entry with provenance, one raw entry without provenance
        mixed_data = {
            "mappings": [
                {
                    "candidate_id": "u1",
                    "category": "when",
                    "tag": "temporal/yesterday",
                    "normalization": {
                        "original_tag": "time/yesterday",
                        "reserved_preference_prefix_recovered": False,
                        "canonical_root_rewritten": True,
                    },
                },
                {"candidate_id": "u2", "tag": "activity/swimming"},
            ]
        }

        with self.assertRaisesRegex(
            StructuralResponseError,
            "Inconsistent normalization provenance",
        ):
            validator(mixed_data)

    def test_phase3_non_object_normalization_record_rejected(self):
        candidates = [{"id": "u1", "type": "fact", "category": "when", "content": "yesterday"}]
        validator = validate_mapping_response_generator(candidates)

        for bad_norm in ["forged", ["forged"], 123, True, None]:
            bad_data = {
                "mappings": [
                    {
                        "candidate_id": "u1",
                        "tag": "time/yesterday",
                        "normalization": bad_norm,
                    }
                ]
            }
            with self.assertRaisesRegex(
                StructuralResponseError,
                "Mapping entry normalization record must be a dictionary",
            ):
                validator(bad_data)

    def test_pass3_rejects_bare_preference_without_a_subject(self):
        # A bare "preference" tag must now raise INSIDE
        # _recover_reserved_preference_tag itself (so the error carries the
        # candidate ID), rather than falling through to the downstream
        # empty-tag check in validate_tag_path.
        candidates = [
            {
                "id": "u1",
                "type": "preference",
                "category": "what",
                "content": "likes running",
                "evidence": "I like running",
            }
        ]

        with self.assertRaisesRegex(
            StructuralResponseError,
            r"Candidate u1 used the reserved preference/ prefix",
        ):
            validate_mapping_response_generator(candidates)(
                {
                    "mappings": [
                        {
                            "candidate_id": "u1",
                            "tag": "preference",
                        }
                    ]
                }
            )

    def test_final_cleanup(self):
        # Stable ordering and deduplication without semantic parent filtering.
        result = {
            "who": ["person/alice", "location/office"],
            "what": ["food/tea"],
            "when": [],
            "where": ["location/office", "role/manager", "person/bob"],
            "why": [],
            "extra": ["n/a", "none", "unknown", "valid/tag"]
        }
        cleaned = validate_extraction(result)
        self.assertEqual(cleaned["who"], ["person/alice", "location/office"])
        self.assertEqual(
            cleaned["where"],
            ["location/office", "role/manager", "person/bob"],
        )
        self.assertEqual(cleaned["extra"], ["valid/tag"])

    def test_extract_json_with_key(self):
        # Clean object with expected key
        text = '{"concepts": []}'
        self.assertEqual(extract_json_with_key(text, "concepts"), {"concepts": []})

        # Expected key in second JSON object
        text = '{"metadata": 1}\n{"concepts": []}'
        self.assertEqual(extract_json_with_key(text, "concepts"), {"concepts": []})

        # Expected key tuple
        text = '{"what": ["some/tag"]}'
        self.assertEqual(extract_json_with_key(text, ("who", "what", "when", "where", "why", "extra")), {"what": ["some/tag"]})

        # Parseable object without expected key -> IngestionResponseError
        text = '{"result": []}'
        with self.assertRaises(IngestionResponseError):
            extract_json_with_key(text, "concepts")

        # No parseable JSON -> LLMResponseParseError
        with self.assertRaises(LLMResponseParseError):
            extract_json_with_key("not json", "concepts")

        # Top-level list -> LLMResponseParseError
        with self.assertRaises(LLMResponseParseError):
            extract_json_with_key('[{"concepts": []}]', "concepts")

        # Multiple embedded objects
        text = '{"meta": 1} {"concepts": []}'
        self.assertEqual(extract_json_with_key(text, "concepts"), {"concepts": []})

        # Braces inside strings
        text = '{"concepts": [], "text": "Use {braces} here"}'
        self.assertEqual(extract_json_with_key(text, "concepts"), {"concepts": [], "text": "Use {braces} here"})
