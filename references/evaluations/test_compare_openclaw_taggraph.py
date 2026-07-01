import sys, csv, json, tempfile, unittest
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from compare_openclaw_taggraph import summarize_taggraph_csv, build_table


class CompareTest(unittest.TestCase):
    def test_summarize_csv_means_per_type(self):
        p = Path(tempfile.mkdtemp()) / "tg.csv"
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["question_type", "recall_at_1", "recall_at_5", "mrr"])
            w.writeheader()
            w.writerow({"question_type": "multi-session", "recall_at_1": "1.0", "recall_at_5": "1.0", "mrr": "1.0"})
            w.writerow({"question_type": "multi-session", "recall_at_1": "0.0", "recall_at_5": "0.0", "mrr": "0.0"})
        s = summarize_taggraph_csv(p)
        self.assertAlmostEqual(s["overall"]["recall@5"], 0.5)
        self.assertAlmostEqual(s["perType"]["multi-session"]["recall@1"], 0.5)

    def test_build_table_contains_both_engines(self):
        report = {"overall": {"recall@1": 84.2, "recall@5": 93.6, "MRR": 0.88},
                  "perType": [{"label": "multi-session", "recall@1": 82.7, "recall@5": 96.2, "MRR": 0.879}]}
        tg = {"overall": {"recall@1": 0.12, "recall@5": 0.36, "MRR": 0.30},
              "perType": {"multi-session": {"recall@1": 0.1, "recall@5": 0.3, "MRR": 0.25}}}
        table = build_table(report, tg)
        self.assertIn("openclaw", table)
        self.assertIn("TagGraph", table)
        self.assertIn("multi-session", table)


if __name__ == "__main__":
    unittest.main()
