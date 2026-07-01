import unittest
from src.methods.tag_graph.hybrid import rrf_fuse, dense_search, hybrid_search
from src.methods.tag_graph.models import RetrievalHit


class _FakeEngine:
    def __init__(self, ranking):
        self._ranking = ranking
    def search(self, query, k):
        return [RetrievalHit(path=p, score=float(len(self._ranking) - i))
                for i, p in enumerate(self._ranking)][:k]


class _FakeDense:
    def __init__(self, ranking):
        self._ranking = ranking
    def rank(self, query):
        return list(self._ranking)


class RrfTest(unittest.TestCase):
    def test_rrf_rewards_agreement(self):
        # A is 1st in both lists -> highest fused score.
        fused = rrf_fuse([["A", "B", "C"], ["A", "C", "B"]], k_rrf=60)
        top = max(fused, key=fused.get)
        self.assertEqual(top, "A")
        # exact value: 1/61 + 1/61
        self.assertAlmostEqual(fused["A"], 2 / 61)

    def test_absent_item_scores_from_one_list_only(self):
        fused = rrf_fuse([["A"], ["B"]], k_rrf=60)
        self.assertAlmostEqual(fused["A"], 1 / 61)
        self.assertAlmostEqual(fused["B"], 1 / 61)

    def test_hybrid_search_returns_retrievalhits_fused(self):
        eng = _FakeEngine(["x.md", "y.md"])      # lexical likes x
        dense = _FakeDense(["y.md", "x.md"])      # dense likes y
        hits = hybrid_search(eng, dense, query="q", k=2, depth=10)
        self.assertEqual({h.path for h in hits}, {"x.md", "y.md"})
        self.assertTrue(all(isinstance(h, RetrievalHit) for h in hits))
        # scores are descending
        self.assertGreaterEqual(hits[0].score, hits[1].score)

    def test_dense_search_wraps_ranking_as_hits(self):
        dense = _FakeDense(["a.md", "b.md", "c.md"])
        hits = dense_search(dense, query="q", k=2)
        self.assertEqual([h.path for h in hits], ["a.md", "b.md"])


if __name__ == "__main__":
    unittest.main()
