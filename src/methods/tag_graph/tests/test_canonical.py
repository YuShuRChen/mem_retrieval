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
        self.assertEqual(
            normalize_tag("Social Media/Discord App"),
            "social_media/discord_app"
        )
        self.assertEqual(normalize_tag("Michael"), "michael")


if __name__ == "__main__":
    unittest.main()
