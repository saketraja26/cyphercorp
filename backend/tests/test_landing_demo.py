"""The homepage scroll stages show numbers from frontend/src/data/landingDemo.json.

These tests fail if the churn sample or the pipelines change without regenerating that
file (python backend/scripts/generate_landing_demo.py), so the homepage never shows stale
or invented figures.
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

backend_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_path not in sys.path:
    sys.path.insert(0, backend_path)

from app.datasets.samples import SAMPLES, build_sample  # noqa: E402
from app.profiling.data_quality import analyze_data_quality  # noqa: E402
from app.sql.sql_engine import execute_sql_query  # noqa: E402

DEMO = Path(backend_path).parent / "frontend" / "src" / "data" / "landingDemo.json"
HINT = "Regenerate with: python backend/scripts/generate_landing_demo.py"


class TestLandingDemoInSync(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo = json.loads(DEMO.read_text(encoding="utf-8"))
        cls.df = build_sample("churn")
        cls.csv = Path(tempfile.mkdtemp(prefix="cc_demo_")) / "churn.csv"
        cls.df.to_csv(cls.csv, index=False)

    def test_analysis_matches_pipeline(self):
        a = self.demo["analysis"]
        quality = analyze_data_quality(str(self.csv))
        self.assertEqual(a["dataset"], SAMPLES["churn"]["name"], HINT)
        self.assertEqual((a["rows"], a["columns"]), self.df.shape, HINT)
        self.assertEqual(a["health_score"], quality["health_score"], HINT)
        self.assertEqual(a["missing"][0]["column"], "age", HINT)
        self.assertAlmostEqual(a["missing"][0]["pct"], self.df["age"].isna().mean() * 100, delta=0.1, msg=HINT)
        outliers = [p for p in a["strip"]["points"] if p["outlier"]]
        self.assertTrue(outliers and all(p["v"] > a["strip"]["upper"] or p["v"] < a["strip"]["lower"] for p in outliers), HINT)

    def test_sql_rows_match_engine(self):
        s = self.demo["sql"]
        res = execute_sql_query(str(self.csv), s["executed_sql"])
        self.assertEqual(res["rows"], s["rows"], HINT)

    def test_audience_examples_match_engine(self):
        audiences = self.demo["audiences"]
        self.assertEqual([a["key"] for a in audiences], ["founder", "analyst", "student"], HINT)
        for a in audiences:
            csv = Path(tempfile.mkdtemp(prefix="cc_aud_")) / f"{a['dataset']}.csv"
            build_sample(a["sample"]).to_csv(csv, index=False)
            res = execute_sql_query(str(csv), a["executed_sql"])
            self.assertEqual(res["rows"], a["rows"], f"{a['key']}: {HINT}")
            self.assertTrue(a["answer"] and a["question"].endswith("?"))
            self.assertIn(a["dataset"], a["sql"])  # shows the dataset's real name, not "dataset"

    def test_automl_shape_and_champion(self):
        m = self.demo["automl"]
        board = m["leaderboard"]
        self.assertGreaterEqual(len(board), 4)
        scores = [x["score"] for x in board]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(m["champion"], board[0]["model_name"])
        self.assertEqual(m["target"], SAMPLES["churn"]["suggested_target"], HINT)
        # a leaderboard worth showing: the winner must beat the majority-class baseline
        baseline = max((self.df["churned"] == "Yes").mean(), (self.df["churned"] == "No").mean())
        self.assertGreater(board[0]["accuracy"], baseline + 0.03, HINT)


if __name__ == "__main__":
    unittest.main()
