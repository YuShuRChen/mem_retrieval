import unittest
from src.llm.parsing import find_json_objects, decode_json_object
from src.llm.errors import DuplicateJSONKeyError, LLMResponseParseError
from src.methods.tag_graph.ingestion.validation import extract_json_with_key
from src.methods.tag_graph.ingestion.errors import StructuralResponseError

class TestLLMParsing(unittest.TestCase):
    def test_complete_response_parsing(self):
        text = '{"concepts": []}'
        self.assertEqual(decode_json_object(text), {"concepts": []})

    def test_whitespace(self):
        text = ' \n {"value": 1} \n '
        self.assertEqual(decode_json_object(text), {"value": 1})

    def test_json_surrounded_by_prose(self):
        text = 'Here is the result:\n\n{"concepts": []}\n\nDone.'
        self.assertEqual(decode_json_object(text), {"concepts": []})

    def test_json_in_markdown_code_block(self):
        text = '```json\n{"concepts": []}\n```'
        self.assertEqual(decode_json_object(text), {"concepts": []})

    def test_multiple_json_objects(self):
        text = '{"metadata": 1}\n\n{"concepts": []}'
        objs = find_json_objects(text)
        self.assertEqual(len(objs), 2)
        self.assertEqual(objs[0], {"metadata": 1})
        self.assertEqual(objs[1], {"concepts": []})
        self.assertEqual(decode_json_object(text), {"metadata": 1})

    def test_braces_inside_json_strings(self):
        text = '{"text": "Use {braces} here"}'
        self.assertEqual(decode_json_object(text), {"text": "Use {braces} here"})

    def test_nested_json_objects(self):
        text = '{"outer": {"inner": 1}}'
        self.assertEqual(decode_json_object(text), {"outer": {"inner": 1}})

    def test_top_level_list_rejected(self):
        text = '[{"concepts": []}]'
        with self.assertRaises(LLMResponseParseError):
            decode_json_object(text)

    def test_scalar_json_rejected(self):
        text = '"hello"'
        with self.assertRaises(LLMResponseParseError):
            decode_json_object(text)

    def test_malformed_json_rejected(self):
        with self.assertRaises(LLMResponseParseError):
            decode_json_object('{"concepts": [')
        with self.assertRaises(LLMResponseParseError):
            decode_json_object('not json')

    def test_several_opening_braces_before_valid_object(self):
        text = '{invalid { braced text {{ {"valid_key": "valid_value"}'
        self.assertEqual(decode_json_object(text), {"valid_key": "valid_value"})

    def test_unicode_content(self):
        text = '{"text": "café — 東京"}'
        self.assertEqual(decode_json_object(text), {"text": "café — 東京"})

    def test_duplicate_keys_are_rejected_before_values_are_lost(self):
        text = (
            '{"mappings": {'
            '"jewelry/necklace/symbolism": ["u7"], '
            '"jewelry/necklace/symbolism": ["u9"]}}'
        )

        with self.assertRaisesRegex(
            DuplicateJSONKeyError,
            "duplicate key",
        ):
            decode_json_object(text)


class TestStageSpecificSelection(unittest.TestCase):
    def test_expected_key_in_clean_json(self):
        text = '{"concepts": []}'
        self.assertEqual(extract_json_with_key(text, "concepts"), {"concepts": []})

    def test_expected_key_in_second_object(self):
        text = '{"metadata": 1}\n{"concepts": []}'
        self.assertEqual(extract_json_with_key(text, "concepts"), {"concepts": []})

    def test_expected_key_tuple(self):
        text = '{"what": ["some/tag"]}'
        keys = ("who", "what", "when", "where", "why", "extra")
        self.assertEqual(extract_json_with_key(text, keys), {"what": ["some/tag"]})

    def test_parseable_object_without_expected_key(self):
        # Valid JSON, but expected key is absent -> StructuralResponseError
        text = '{"result": []}'
        with self.assertRaises(StructuralResponseError):
            extract_json_with_key(text, "concepts")

    def test_no_parseable_json_object(self):
        text = 'not json at all'
        with self.assertRaises(LLMResponseParseError):
            extract_json_with_key(text, "concepts")


class TestLLMDependencyBoundaries(unittest.TestCase):
    def test_llm_boundaries(self):
        import sys
        # Check that none of the loaded src.llm submodules imported from src.methods or src.evaluations
        for mod_name in list(sys.modules.keys()):
            if mod_name.startswith("src.llm"):
                mod = sys.modules[mod_name]
                for name, value in getattr(mod, "__dict__", {}).items():
                    if hasattr(value, "__name__"):
                        self.assertFalse(
                            value.__name__.startswith("src.methods"),
                            f"LLM module {mod_name} violates boundary by importing {value.__name__}"
                        )
                        self.assertFalse(
                            value.__name__.startswith("src.evaluations"),
                            f"LLM module {mod_name} violates boundary by importing {value.__name__}"
                        )
