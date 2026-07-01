import unittest
from src.methods.tag_graph.dense import DenseScorer


def _stub_embed(texts):
    # Deterministic 2-D vectors: map by keyword so cosine ordering is predictable.
    table = {"cat": [1.0, 0.0], "dog": [0.9, 0.1], "car": [0.0, 1.0]}
    out = []
    for t in texts:
        for kw, v in table.items():
            if kw in t:
                out.append(v)
                break
        else:
            out.append([0.5, 0.5])
    return out


class DenseScorerTest(unittest.TestCase):
    def test_ranks_notes_by_cosine_to_query(self):
        scorer = DenseScorer(_stub_embed)
        scorer.index({"n_cat.md": "a cat", "n_car.md": "a car"})
        ranked = scorer.rank("cat")
        self.assertEqual(ranked[0], "n_cat.md")   # cat-note first
        self.assertEqual(ranked[1], "n_car.md")

    def test_rank_returns_all_indexed_paths(self):
        scorer = DenseScorer(_stub_embed)
        scorer.index({"a.md": "cat", "b.md": "dog", "c.md": "car"})
        self.assertEqual(set(scorer.rank("dog")), {"a.md", "b.md", "c.md"})

    def test_nonfinite_embedding_does_not_produce_nan_ranking(self):
        import numpy as np
        def bad_embed(texts):
            # Return inf vector for "bad_note", normal for others and queries
            out = []
            for text in texts:
                if "bad_note" in text:
                    out.append([float("inf"), 0.0])
                else:
                    out.append([0.0, 1.0])
            return out

        scorer = DenseScorer(bad_embed)
        scorer.index({"bad.md": "bad_note content", "good.md": "good content"})

        ranked = scorer.rank("query text")  # query embeds to [0, 1]

        # All paths must be returned
        self.assertEqual(set(ranked), {"bad.md", "good.md"})

        # Matrix must be finite after normalization (NaN/inf should be sanitized)
        self.assertFalse(np.isnan(scorer._mat).any())
        self.assertTrue(np.isfinite(scorer._mat).all())


if __name__ == "__main__":
    unittest.main()
