import unittest
from src.methods.tag_graph.canonical import parse_tag, normalize_tag


class TestCanonical(unittest.TestCase):
    def test_parse_tag(self):
        # Case 1: Full Role + Path
        self.assertEqual(parse_tag("#where:company/apple"), ("where", "company/apple"))

        # Case 2: Role + Short Name
        self.assertEqual(parse_tag("#who:michael"), ("who", "michael"))

        # Case 3: No Role (defaults to extra)
        self.assertEqual(parse_tag("#company/apple"), ("extra", "company/apple"))

        # Case 4: Dual Hash
        self.assertEqual(parse_tag("#where:#company/apple"), ("where", "company/apple"))

    def test_normalize_tag(self):
        # Standard cleanup
        self.assertEqual(normalize_tag("Michael"), "michael")
        self.assertEqual(
            normalize_tag("Social Media/Discord App"),
            "social_media/discord_app"
        )

        # Case 1: NA Variants
        self.assertEqual(normalize_tag("NA"), "n/a")
        self.assertEqual(normalize_tag("None"), "n/a")
        self.assertEqual(normalize_tag("n/a"), "n/a")
        self.assertEqual(normalize_tag(""), "n/a")

        # Case 2: Special Characters & Punctuation
        self.assertEqual(normalize_tag("Work!"), "work")
        self.assertEqual(normalize_tag("Project-X"), "project-x")
        self.assertEqual(normalize_tag("Hello World..."), "hello_world")

        # Case 3: Path Scrubbing & Literal Integrity
        self.assertEqual(normalize_tag(" company / tech "), "company/tech")
        self.assertEqual(normalize_tag("tag/na/sub"), "tag/na/sub")
        self.assertEqual(normalize_tag("tag/n/a/sub"), "tag/n/a/sub")

        # Case 4: Robustness (Multiple slashes and padding)
        self.assertEqual(normalize_tag("tag///sub"), "tag/sub")
        self.assertEqual(normalize_tag("  /  tag  /  "), "tag")
        self.assertEqual(
            normalize_tag("Social Media / Discord App"),
            "social_media/discord_app"
        )

    def test_strictness(self):
        # Verify unknown categories fail
        with self.assertRaisesRegex(ValueError, "Unknown category"):
            parse_tag("#project:alpha")

        # Verify invalid tags fail
        with self.assertRaisesRegex(ValueError, "Invalid tag"):
            parse_tag("not-a-tag")


if __name__ == "__main__":
    unittest.main()
