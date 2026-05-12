import unittest
from datetime import date

from canonical import (
    canonical_value,
    format_tag,
    normalize_category,
    topic_id,
    topic_slug,
    filename_for,
)
from models import FiveWs


class TestCanonicalValue(unittest.TestCase):
    def test_title_cases_proper_nouns(self):
        self.assertEqual(canonical_value("michael"), "Michael")
        self.assertEqual(canonical_value("MICHAEL"), "Michael")
        self.assertEqual(canonical_value("Michael"), "Michael")

    def test_replaces_spaces_with_underscore(self):
        self.assertEqual(canonical_value("the glass menagerie"), "The_Glass_Menagerie")

    def test_strips_hash_prefix_from_value(self):
        self.assertEqual(canonical_value("#who/Michael"), "Michael")

    def test_drops_na_and_empty(self):
        self.assertEqual(canonical_value("n/a"), "")
        self.assertEqual(canonical_value("N/A"), "")
        self.assertEqual(canonical_value(""), "")

    def test_dates_unchanged(self):
        self.assertEqual(canonical_value("2026-05-04"), "2026-05-04")


class TestFormatTag(unittest.TestCase):
    def test_assembles_canonical_tag(self):
        self.assertEqual(format_tag("who", "michael"), "#who/Michael")
        self.assertEqual(format_tag("what", "tea"), "#what/Tea")


class TestNormalizeCategory(unittest.TestCase):
    def test_dedupes_case_variants(self):
        self.assertEqual(
            normalize_category("who", ["michael", "Michael", "MICHAEL"]),
            ["Me", "Michael"],
        )

    def test_strips_category_prefix(self):
        self.assertEqual(
            normalize_category("what", ["#what/Tea", "tea"]),
            ["Tea"],
        )

    def test_who_always_includes_me(self):
        self.assertIn("Me", normalize_category("who", []))

    def test_other_categories_default_to_na(self):
        self.assertEqual(normalize_category("where", []), ["n/a"])

    def test_bare_string_does_not_explode_into_letters(self):
        # LLM sometimes returns a string instead of a list; the canonicalizer
        # must NOT iterate the string character-by-character.
        self.assertEqual(normalize_category("what", "Apple"), ["Apple"])
        self.assertEqual(normalize_category("what", "Asked about graduation"),
                         ["Asked_About_Graduation"])

    def test_none_yields_default(self):
        self.assertEqual(normalize_category("what", None), ["n/a"])


class TestTopicIdentity(unittest.TestCase):
    def test_same_fws_yields_same_topic_id(self):
        a = FiveWs(who=("Me", "Michael"), what=("Tea",), when=("2026-05-04",), where=("n/a",), why=("n/a",))
        b = FiveWs(who=("Me", "Michael"), what=("Tea",), when=("2026-05-05",), where=("n/a",), why=("n/a",))
        # `when` is excluded from topic identity
        self.assertEqual(topic_id(a), topic_id(b))

    def test_different_fws_yields_different_topic_id(self):
        a = FiveWs(who=("Me",), what=("Tea",), when=("n/a",), where=("n/a",), why=("n/a",))
        b = FiveWs(who=("Me",), what=("Coffee",), when=("n/a",), where=("n/a",), why=("n/a",))
        self.assertNotEqual(topic_id(a), topic_id(b))

    def test_topic_slug_is_human_readable(self):
        fws = FiveWs(who=("Me", "Michael"), what=("Tea",), when=("n/a",), where=("Taipei",), why=("n/a",))
        slug = topic_slug(fws)
        self.assertIn("Michael", slug)
        self.assertIn("Tea", slug)

    def test_filename_uses_topic_slug(self):
        fws = FiveWs(who=("Me",), what=("Tea",), when=("n/a",), where=("n/a",), why=("n/a",))
        fn = filename_for(date(2026, 5, 4), fws)
        self.assertTrue(fn.startswith("2026-05-04-"))
        self.assertTrue(fn.endswith(".md"))
        # Same topic, same day → identical filename (no collision possible)
        self.assertEqual(fn, filename_for(date(2026, 5, 4), fws))


if __name__ == "__main__":
    unittest.main()
