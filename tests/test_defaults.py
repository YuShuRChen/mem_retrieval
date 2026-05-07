import unittest
from graph import extract_5ws_from_tags

class TestDefaults(unittest.TestCase):
    def test_default_me(self):
        # Test 1: Empty tags
        ws = extract_5ws_from_tags([])
        self.assertEqual(ws.who, ("me",))
        
        # Test 2: Alice mentioned
        ws = extract_5ws_from_tags(["#who/alice"])
        self.assertEqual(ws.who, ("alice", "me"))

if __name__ == "__main__":
    unittest.main()
