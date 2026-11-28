import os
import sys
import unittest

backend_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_path not in sys.path:
    sys.path.insert(0, backend_path)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from app.datasets.next_step import (  # noqa: E402
    build_next_step,
    empty_next_step,
    has_date_column,
    issue_columns,
    suggest_question,
    suggest_target,
)
from app.datasets.samples import build_sample  # noqa: E402


def _clean_df(n=100):
    rng = np.random.default_rng(1)
    return pd.DataFrame(
        {
            "id": range(n),
            "region": rng.choice(["N", "S", "E"], n),
            "spend": rng.normal(50, 10, n),
            "churned": rng.choice(["Yes", "No"], n),
        }
    )


def _step(df, **kw):
    args = dict(dataset_id=7, dataset_name="d", health_score=95.0, asked=False, trained=False)
    args.update(kw)
    return build_next_step(df, **args)


class TestNextStep(unittest.TestCase):
    def test_messy_data_says_clean_first(self):
        churn = build_sample("churn")  # 14% of age missing
        step = _step(churn, health_score=71.0, sample_key="churn")
        self.assertEqual(step["step"], "clean")
        self.assertIn("health is 71", step["title"])
        self.assertIn("Fix 1 column", step["title"])
        self.assertIn("predicting churned", step["title"])
        self.assertIn("age (14% missing)", step["detail"])
        self.assertEqual(step["cta_path"], "/studio/7")
        self.assertEqual([j["done"] for j in step["journey"]], [False, False, False])

    def test_duplicates_trigger_cleaning(self):
        df = pd.concat([_clean_df(), _clean_df().head(3)], ignore_index=True)
        step = _step(df)
        self.assertEqual(step["step"], "clean")
        self.assertIn("3 duplicate rows", step["detail"])

    def test_clean_then_ask_then_predict_then_explore(self):
        df = _clean_df()
        ask = _step(df)
        self.assertEqual(ask["step"], "ask")
        self.assertEqual(ask["cta_path"], "/sql/7")
        self.assertIn("average spend by region", ask["detail"])
        self.assertTrue(ask["journey"][0]["done"])

        predict = _step(df, asked=True)
        self.assertEqual(predict["step"], "predict")
        self.assertEqual(predict["target"], "churned")
        self.assertEqual(predict["cta_path"], "/ml/7")

        done = _step(df, asked=True, trained=True)
        self.assertEqual(done["step"], "explore")
        self.assertEqual(done["cta_path"], "/analysis/7")
        self.assertTrue(all(j["done"] for j in done["journey"]))

    def test_explore_offers_forecast_with_dates(self):
        df = _clean_df()
        df["order_date"] = pd.date_range("2024-01-01", periods=len(df)).strftime("%Y-%m-%d")
        step = _step(df, asked=True, trained=True)
        self.assertEqual(step["cta_path"], "/forecast/7")

    def test_helpers(self):
        df = _clean_df()
        self.assertEqual(suggest_target(df), "churned")
        self.assertEqual(suggest_target(df, "spend"), "spend")
        self.assertEqual(suggest_question(df, ["Custom?"]), "Custom?")
        self.assertFalse(has_date_column(df))
        df.loc[:9, "spend"] = np.nan
        self.assertEqual(issue_columns(df), [("spend", 10.0)])

    def test_empty_state(self):
        step = empty_next_step()
        self.assertEqual(step["step"], "start")
        self.assertEqual(step["cta_path"], "/datasets")


if __name__ == "__main__":
    unittest.main()
