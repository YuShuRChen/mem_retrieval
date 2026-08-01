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
    validate_category_tag,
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
                    "category": "what",
                    "tag": "food/tea",
                },
                {
                    "candidate_ids": ["c1"],
                    "category": "what",
                    "tag": "food/coffee",
                },
            ],
        }

        with self.assertRaisesRegex(
            StructuralResponseError,
            "more than one final mapping",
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
            "mappings": [
                {
                    "candidate_ids": [f"c{index}"],
                    "category": "what",
                    "tag": f"topic/output-{index}",
                }
                for index in range(6)
            ]
        }

        validate_pruning_response_generator(proposed)(response)

        self.assertEqual(
            response["_metrics"],
            {
                "proposed": 10,
                "retained": 6,
                "discarded": 4,
                "final_tags": 6,
                "merged": 0,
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
        
        # Ellipsized evidence in source order
        self.assertTrue(check_evidence_in_source("simple...elephant", source))
        self.assertTrue(check_evidence_in_source("simple…elephant", source))
        
        # Ellipsized in wrong order
        self.assertFalse(check_evidence_in_source("elephant...simple", source))
        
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
                {"type": "preference", "content": "likes apples", "evidence": "love eating delicious apples"}
            ]
        }
        validator(data)
        self.assertEqual(len(data["concepts"]), 1)
        self.assertEqual(data["concepts"][0]["type"], "preference")
        
        # Single concept object
        data = {
            "concepts": {"type": "preference", "content": "likes apples", "evidence": "love eating delicious apples"}
        }
        validator(data)
        self.assertEqual(len(data["concepts"]), 1)
        
        # Singleton string lists for fields
        data = {
            "concepts": [
                {"type": ["preference"], "content": ["likes apples"], "evidence": ["love eating delicious apples"]}
            ]
        }
        validator(data)
        self.assertEqual(data["concepts"][0]["type"], "preference")
        
        # Scalar content/evidence
        data = {
            "concepts": [
                {"type": "preference", "content": 123, "evidence": "love eating delicious apples"}
            ]
        }
        validator(data)
        self.assertEqual(data["concepts"][0]["content"], "123")
        
        # Missing fields
        data = {
            "concepts": [
                {"type": "preference", "content": "likes apples"}
            ]
        }
        with self.assertRaises(ValueError):
            validator(data)
            
        # Empty fields
        data = {
            "concepts": [
                {"type": "preference", "content": "", "evidence": "love eating delicious apples"}
            ]
        }
        with self.assertRaises(ValueError):
            validator(data)
            
        # Non-dictionary concept entry
        data = {
            "concepts": ["invalid_concept"]
        }
        with self.assertRaises(ValueError):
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
        
        # Mixed valid and malformed concepts
        data = {
            "concepts": [
                {"type": "preference", "content": "likes apples", "evidence": "love eating delicious apples"},
                {"type": "preference"}
            ]
        }
        with self.assertRaises(ValueError):
            validator(data)
            
        # Mixed valid and unsupported concepts
        data = {
            "concepts": [
                {"type": "preference", "content": "likes apples", "evidence": "love eating delicious apples"},
                {"type": "preference", "content": "likes grapes", "evidence": "love eating grapes"}
            ]
        }
        with self.assertRaises(ValueError):
            validator(data)
            
        # All concepts being history leaks
        data = {
            "concepts": [
                {"type": "preference", "content": "hates oranges", "evidence": "hate oranges"}
            ]
        }
        validator_soft = validate_concept_response_generator(source, history)
        validator_soft(data, soft=True)
        self.assertEqual(data["concepts"], [])
        
        # All concepts being malformed or unsupported on final soft attempt
        data = {
            "concepts": [
                {"type": "preference", "content": "likes grapes", "evidence": "love eating grapes"}
            ]
        }
        with self.assertRaisesRegex(ValueError, "All generated concepts failed validation"):
            validator_soft(data, soft=True)

    def test_tag_normalization_and_validation(self):
        # lowercase conversion & spaces to underscores
        self.assertEqual(transliterate_tag("Animal/Fox Cub"), "animal/fox_cub")
        # Latin diacritic removal
        self.assertEqual(transliterate_tag("café/boisson"), "cafe/boisson")
        
        # Valid depth
        validate_tag_path("animal/fox")
        validate_tag_path("animal/fox/red")
        validate_tag_path("animal/fox/red/north")
        
        # Invalid depth
        with self.assertRaises(ValueError):
            validate_tag_path("animal")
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
            
        # Category/tag compatibility
        validate_category_tag("who", "person/alice")
        validate_category_tag("where", "location/office")
        with self.assertRaises(ValueError):
            validate_category_tag("where", "role/manager")
        with self.assertRaises(ValueError):
            validate_category_tag("who", "location/office")

    def test_pass3_mapping_validation(self):
        candidates = [
            {"id": "c1", "type": "fact", "content": "likes tea", "evidence": "love tea"}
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
            
        # Unknown category becoming extra
        data = {
            "mappings": [
                {"candidate_id": "c1", "category": "topic", "tag": "food/tea"}
            ]
        }
        validator(data)
        self.assertEqual(data["mappings"][0]["category"], "extra")
        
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

    def test_pass3_preference_candidate_requires_semantic_base_tag(self):
        candidates = [
            {
                "id": "u1",
                "type": "preference",
                "content": "likes running",
                "evidence": "I like running",
            }
        ]
        validator = validate_mapping_response_generator(candidates)

        with self.assertRaisesRegex(
            StructuralResponseError,
            "semantic base tag",
        ):
            validator(
                {
                    "mappings": [
                        {
                            "candidate_id": "u1",
                            "category": "what",
                            "tag": "preference/running",
                        }
                    ]
                }
            )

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

    def test_pass4_pruning_validation(self):
        proposed = [
            {"candidate_id": "c1", "category": "what", "tag": "food/tea"},
            {"candidate_id": "c2", "category": "extra", "tag": "activity/swimming"},
            {"candidate_id": "c3", "category": "extra", "tag": "person/bob"},
        ]
        validator = validate_pruning_response_generator(proposed)

        data = {
            "mappings": {
                "candidate_id": "c1",
                "category": " What ",
                "tag": "Food/Tea",
            }
        }
        validator(data)
        self.assertEqual(
            data["mappings"],
            [
                {
                    "candidate_ids": ["c1"],
                    "category": "what",
                    "tag": "food/tea",
                }
            ],
        )

        stringified = {
            "mappings": (
                '[{"candidate_ids": ["c2"], "category": "what", '
                '"tag": "activity/swimming"}]'
            )
        }
        validator(stringified)
        self.assertEqual(
            stringified["mappings"][0]["candidate_ids"],
            ["c2"],
        )

        with self.assertRaises(StructuralResponseError):
            validator({"mappings": {"nested": "dict"}})

        with self.assertRaisesRegex(ValueError, "Pruning removed every proposed"):
            validator({"mappings": []})

    def test_final_cleanup(self):
        # Stable valid tags ordering and filtering incompatibilities
        result = {
            "who": ["person/alice", "location/office"],
            "what": ["food/tea"],
            "when": [],
            "where": ["location/office", "role/manager", "person/bob"],
            "why": [],
            "extra": ["n/a", "none", "unknown", "valid/tag"]
        }
        cleaned = validate_extraction(result)
        self.assertEqual(cleaned["who"], ["person/alice"])
        self.assertEqual(cleaned["where"], ["location/office"])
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
