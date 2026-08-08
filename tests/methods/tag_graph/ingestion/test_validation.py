import unittest
import json
from src.methods.tag_graph.ingestion.errors import StructuralResponseError, IngestionResponseError
from src.methods.tag_graph.ingestion.validation import (
    check_evidence_in_source,
    validate_concept_response_generator,
    validate_mapping_response_generator,
    validate_pruning_response_generator,
    normalize_pruned_response_dict,
    transliterate_tag,
    validate_tag_path,
    coerce_text_field,
    coerce_tag_list,
    validate_extraction,
    extract_json_with_key,
)
from src.llm.errors import LLMResponseParseError

class TestValidation(unittest.TestCase):
    def test_pruning_rejects_expansion(self):
        proposed = [
            {"candidate_id": "c1", "category": "what", "tag": "food/tea"},
        ]
        validator = validate_pruning_response_generator(proposed)
        response = {
            "mappings": [
                {
                    "candidate_ids": ["c1"],
                    "tag": "food/tea",
                },
                {
                    "candidate_ids": ["c1"],
                    "tag": "food/coffee",
                },
            ],
        }

        with self.assertRaisesRegex(
            StructuralResponseError,
            "appears more than once",
        ):
            validator(response)

    def test_pruning_metrics_compare_inputs_to_unique_outputs(self):
        proposed = [
            {
                "candidate_id": f"c{index}",
                "category": "what",
                "tag": f"topic/input-{index}",
            }
            for index in range(10)
        ]
        response = {
            "mappings": {
                "topic/output-0": ["c0", "c1", "c2", "c3", "c4"],
                **{
                    f"topic/output-{index}": [f"c{index + 4}"]
                    for index in range(1, 6)
                },
            }
        }

        validate_pruning_response_generator(proposed)(response)

        self.assertEqual(
            response["_metrics"],
            {
                "proposed": 10,
                "retained": 10,
                "discarded": 0,
                "final_tags": 6,
                "merged": 4,
            },
        )
        self.assertEqual(len(response["mappings"]), 6)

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
        
        # Invalid depth
        with self.assertRaises(ValueError):
            validate_tag_path("animal/fox/red/north/extra")
            
        # Leading / trailing / repeated slash
        with self.assertRaises(ValueError):
            validate_tag_path("/animal/fox")
        with self.assertRaises(ValueError):
            validate_tag_path("animal/fox/")
        with self.assertRaises(ValueError):
            validate_tag_path("animal//fox")
            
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

    def test_pass3_recovers_preference_prefix_as_additive_facet(self):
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
        validator(data)
        self.assertEqual(data["mappings"][0]["tag"], "running")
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

    def test_pass3_rejects_bare_preference_without_a_subject(self):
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
            "Tag cannot be empty",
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


    def test_pass4_pruning_validation(self):
        proposed = [
            {"candidate_id": "c1", "category": "what", "tag": "food/tea"},
            {"candidate_id": "c2", "category": "extra", "tag": "activity/swimming"},
            {"candidate_id": "c3", "category": "extra", "tag": "person/bob"},
        ]
        validator = validate_pruning_response_generator(proposed)

        data = {
            "mappings": {
                "Food/Tea": ["c1"],
                "activity/swimming": ["c2"],
                "person/bob": ["c3"],
            }
        }
        validator(data)
        self.assertEqual(
            data["mappings"],
            [
                {
                    "candidate_ids": ["c1"],
                    "categories": ["what"],
                    "tag": "food/tea",
                },
                {
                    "candidate_ids": ["c2"],
                    "categories": ["extra"],
                    "tag": "activity/swimming",
                },
                {
                    "candidate_ids": ["c3"],
                    "categories": ["extra"],
                    "tag": "person/bob",
                },
            ],
        )

        stringified = {
            "mappings": json.dumps({
                "food/tea": ["c1"],
                "activity/swimming": ["c2"],
                "person/bob": ["c3"],
            })
        }
        validator(stringified)
        self.assertEqual(
            stringified["mappings"][1]["candidate_ids"],
            ["c2"],
        )

        with self.assertRaises(StructuralResponseError):
            validator({"mappings": {"nested": "dict"}})

        with self.assertRaisesRegex(
            ValueError,
            "did not assign every candidate ID exactly once",
        ):
            validator({"mappings": {}})

    def test_pass4_allows_semantically_unusual_category_tag_pairs(self):
        proposed = [
            {
                "candidate_id": "c1",
                "category": "who",
                "tag": "object/talking_tree",
            },
            {
                "candidate_id": "c2",
                "category": "where",
                "tag": "vehicle/bus",
            },
        ]
        data = {
            "mappings": {
                "object/talking_tree": ["c1"],
                "vehicle/bus": ["c2"],
            }
        }

        validate_pruning_response_generator(proposed)(data)

        self.assertEqual(
            [(item["categories"], item["tag"]) for item in data["mappings"]],
            [(["who"], "object/talking_tree"), (["where"], "vehicle/bus")],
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
