import os
import sys
import unittest

backend_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_path not in sys.path:
    sys.path.insert(0, backend_path)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from app.datasets.insight_feed import build_insights  # noqa: E402
from app.datasets.samples import SAMPLES, build_sample  # noqa: E402


def _insights(key):
    return build_insights(
        build_sample(key), dataset_id=3, preferred_target=SAMPLES[key]["suggested_target"]
    )


class TestInsightFeed(unittest.TestCase):
    def test_churn_leads_with_inactivity(self):
        items = _insights("churn")
        top = items[0]
        self.assertEqual(top["kind"], "segment")
        self.assertIn("days since last login is above", top["title"])
        self.assertIn("more likely", top["title"])
        self.assertGreaterEqual(float(top["metric"].rstrip("×")), 2.0)
        self.assertEqual(top["cta_path"], "/ml/3")
        self.assertTrue(any("Age is missing 14%" in i["title"] for i in items))
        self.assertTrue(any("Month-to-month" in i["title"] for i in items))

    def test_sales_finds_west_and_q4(self):
        titles = [i["title"] for i in _insights("sales")]
        self.assertTrue(any("region is West" in t and "lower" in t for t in titles), titles)
        self.assertTrue(any("above average in Oct" in t for t in titles), titles)

    def test_hr_surfaces_attrition_signals_and_duplicates_quality(self):
        items = _insights("hr")
        self.assertTrue(any("satisfaction score" in i["title"] for i in items))
        self.assertTrue(any(i["kind"] == "quality" for i in items))

    def test_shape_limits_and_unique_ids(self):
        for key in SAMPLES:
            items = _insights(key)
            self.assertLessEqual(len(items), 6)
            self.assertEqual(len({i["id"] for i in items}), len(items))
            self.assertLessEqual(sum(i["kind"] == "quality" for i in items), 2)
            for i in items:
                self.assertIn(i["severity"], {"opportunity", "warning", "info"})
                self.assertTrue(i["title"] and i["detail"] and i["cta_path"].startswith("/"))
                self.assertNotIn("score", i)
                self.assertNotIn("protective", i)

    def test_no_mirrored_or_excess_protective_findings(self):
        items = _insights("churn")
        protective = [i for i in items if "less likely" in i["title"]]
        self.assertLessEqual(len(protective), 1)
        cols = [i["title"].split(" when ")[1] for i in items if i["kind"] == "segment"]
        self.assertEqual(len({c.split(" is ")[0] for c in cols}), len(cols))  # one per column

    def test_pure_noise_produces_no_business_findings(self):
        rng = np.random.default_rng(0)
        n = 800
        df = pd.DataFrame(
            {
                "id": range(n),
                "a": rng.normal(size=n),
                "b": rng.normal(size=n),
                "grp": rng.choice(["x", "y", "z"], n),
                "label": rng.choice(["Yes", "No"], n),
            }
        )
        kinds = {i["kind"] for i in build_insights(df, dataset_id=1, preferred_target="label")}
        self.assertFalse(kinds & {"segment", "group", "trend", "correlation"}, kinds)

    def test_tiny_dataset_only_gets_quality(self):
        df = pd.DataFrame({"a": [1, 2, None, 4], "b": ["x", "y", "x", "y"]})
        items = build_insights(df, dataset_id=1)
        self.assertTrue(all(i["kind"] == "quality" for i in items))
        self.assertTrue(items)

    def test_numeric_target_group_is_robust_to_outliers(self):
        rng = np.random.default_rng(5)
        n = 600
        df = pd.DataFrame(
            {
                "grp": rng.choice(["A", "B"], n),
                "revenue": rng.normal(100, 10, n),
            }
        )
        df.loc[df["grp"] == "B", "revenue"] *= 0.8  # real 20% gap
        df.loc[rng.choice(n, 5, replace=False), "revenue"] *= 40  # a few huge outliers
        titles = [i["title"] for i in build_insights(df, dataset_id=1, preferred_target="revenue")]
        self.assertTrue(any("grp is B" in t and "lower" in t for t in titles), titles)


if __name__ == "__main__":
    unittest.main()
