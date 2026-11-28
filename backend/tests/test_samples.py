import os
import sys
import unittest

backend_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_path not in sys.path:
    sys.path.insert(0, backend_path)

import pandas as pd  # noqa: E402

from app.datasets.samples import SAMPLES, build_sample  # noqa: E402


class TestSampleGenerators(unittest.TestCase):
    def test_deterministic(self):
        for key, meta in SAMPLES.items():
            pd.testing.assert_frame_equal(meta["build"](), meta["build"]())

    def test_shape_and_names(self):
        names = set()
        for key, meta in SAMPLES.items():
            df = build_sample(key)
            self.assertGreaterEqual(len(df), 500)
            self.assertGreaterEqual(df.shape[1], 8)
            self.assertIn(meta["suggested_target"], df.columns)
            self.assertRegex(meta["name"], r"^[a-z_]+$")  # safe as a SQL table name
            names.add(meta["name"])
        self.assertEqual(len(names), len(SAMPLES))

    def test_planted_flaws_and_patterns(self):
        churn = build_sample("churn")
        self.assertAlmostEqual(churn["age"].isna().mean(), 0.14, delta=0.01)
        inactive = churn["days_since_last_login"] >= 60
        rate = lambda m: (churn.loc[m, "churned"] == "Yes").mean()  # noqa: E731
        self.assertGreater(rate(inactive), 2 * rate(~inactive))

        sales = build_sample("sales")
        self.assertEqual(sales.groupby("region")["revenue"].sum().idxmin(), "West")
        self.assertGreater(sales["discount"].isna().sum(), 0)

        hr = build_sample("hr")
        self.assertGreater(hr.duplicated().sum(), 0)
        self.assertGreater(hr["satisfaction_score"].isna().sum(), 0)


if __name__ == "__main__":
    unittest.main()
