import os
import sys
import unittest
import warnings

backend_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_path not in sys.path:
    sys.path.insert(0, backend_path)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from app.datasets.samples import build_sample  # noqa: E402
from app.ml.data_cleaner import DataCleaner  # noqa: E402
from app.ml.forecast_candidates import describe_forecast_candidates  # noqa: E402
from app.ml.forecaster import ForecastingEngine  # noqa: E402

warnings.filterwarnings("ignore")


class TestForecastCandidates(unittest.TestCase):
    def test_sales_defaults_skip_ids_and_pick_revenue(self):
        c = describe_forecast_candidates(build_sample("sales"))
        self.assertTrue(c["has_dates"])
        self.assertEqual(c["recommended_date"], "order_date")
        self.assertEqual(c["recommended_target"], "revenue")
        self.assertNotIn("order_id", c["numeric_columns"])
        self.assertEqual(c["default_aggregation"]["revenue"], "sum")
        self.assertEqual(c["default_aggregation"]["unit_price"], "mean")
        self.assertEqual(c["history_days"], 365)

    def test_files_without_dates_say_so(self):
        for key in ("churn", "hr"):
            c = describe_forecast_candidates(build_sample(key))
            self.assertFalse(c["has_dates"], key)
            self.assertIsNone(c["recommended_date"], key)

    def test_text_columns_are_not_mistaken_for_dates(self):
        df = pd.DataFrame({"payment_method": ["Card", "Wire"] * 20, "when": ["2024-01-01"] * 40, "amount": range(40)})
        c = describe_forecast_candidates(df)
        self.assertEqual(c["date_columns"], ["when"])


class TestPlainForecast(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sales = build_sample("sales")

    def test_weekly_totals_summary_is_consistent(self):
        r = ForecastingEngine.forecast(
            self.sales, "revenue", "order_date", aggregation="sum", resample="W", forecast_horizon=4
        )
        s = r["summary"]
        self.assertEqual((s["aggregation"], s["period"], s["periods"]), ("sum", "week", 4))
        # recent_value is the real sum of the last 4 complete weeks in the history
        hist = [h["value"] for h in r["historical_points"]]
        self.assertAlmostEqual(s["recent_value"], sum(hist[-4:]), places=1)
        fc = [p["predicted"] for p in r["forecast_points"][:4]]
        self.assertAlmostEqual(s["forecast_value"], sum(fc), places=1)
        expected = round((sum(fc) - sum(hist[-4:])) / sum(hist[-4:]) * 100, 1)
        self.assertEqual(s["change_pct"], expected)
        self.assertEqual(s["direction"], "up" if expected > 2 else ("down" if expected < -2 else "flat"))
        self.assertLessEqual(s["forecast_low"], s["forecast_value"])
        self.assertGreaterEqual(s["forecast_high"], s["forecast_value"])
        self.assertGreaterEqual(s["forecast_low"], 0)  # revenue cannot be negative

    def test_totals_differ_from_averages(self):
        total = ForecastingEngine.forecast(self.sales, "revenue", "order_date", aggregation="sum", resample="W")
        avg = ForecastingEngine.forecast(self.sales, "revenue", "order_date", aggregation="mean", resample="W")
        self.assertGreater(total["summary"]["recent_value"], avg["summary"]["recent_value"] * 2)

    def test_likely_range_is_never_a_hairline(self):
        r = ForecastingEngine.forecast(
            self.sales, "revenue", "order_date", aggregation="sum", resample="MS", forecast_horizon=3
        )
        for p in r["forecast_points"]:
            self.assertGreater(p["likely_high"] - p["likely_low"], 0.05 * p["predicted"], p)

    def test_thin_history_is_never_called_good(self):
        r = ForecastingEngine.forecast(
            self.sales, "revenue", "order_date", aggregation="sum", resample="MS", forecast_horizon=3
        )
        self.assertEqual(r["summary"]["history_periods"], 12)
        self.assertEqual(r["summary"]["reliability"]["label"], "Rough guide")
        self.assertIn("only 12 months", r["summary"]["reliability"]["note"])

    def test_partial_last_week_is_not_counted(self):
        # 20 weeks of 1-per-day data (Mon..Sun), then 3 extra days: the stub week must be excluded
        start = pd.Timestamp("2024-01-01")  # a Monday
        days = pd.date_range(start, periods=20 * 7 + 3)
        df = pd.DataFrame({"day": days.strftime("%Y-%m-%d"), "sales": 10.0})
        r = ForecastingEngine.forecast(df, "sales", "day", aggregation="sum", resample="W", forecast_horizon=2)
        hist = r["historical_points"]
        self.assertTrue(all(abs(h["value"] - 70.0) < 1e-6 for h in hist), [h["value"] for h in hist][-3:])
        self.assertEqual(pd.Timestamp(hist[-1]["date"]).dayofweek, 6)  # last bucket is a full Mon-Sun week

    def test_too_little_history_gives_a_clear_error(self):
        df = pd.DataFrame({"day": pd.date_range("2024-01-01", periods=20).strftime("%Y-%m-%d"), "sales": range(20)})
        with self.assertRaises(ValueError) as ctx:
            ForecastingEngine.forecast(df, "sales", "day", aggregation="sum", resample="MS")
        self.assertIn("not enough", str(ctx.exception).lower())

    def test_default_behaviour_is_unchanged(self):
        r = ForecastingEngine.forecast(self.sales, "revenue", "order_date")  # old call signature
        self.assertEqual(r["summary"]["aggregation"], "mean")
        self.assertIn("insights", r)
        self.assertTrue(r["forecast_points"])


class TestPlainCleaningLog(unittest.TestCase):
    def test_log_uses_plain_words(self):
        df = build_sample("hr")  # blanks + duplicates
        cleaned, report = DataCleaner.clean_automated(df)
        log = " ".join(report["audit_log"])
        self.assertIn("blanks", log)
        self.assertIn("repeated rows", log)
        for jargon in ("Imputed", "outliers in", "percentiles", "ISO DateTime", "Winsor"):
            self.assertNotIn(jargon, log)
        self.assertEqual(int(cleaned.isna().sum().sum()), 0)


if __name__ == "__main__":
    unittest.main()
