"""Dates must be read correctly whatever order they are written in, and the forecaster must use
frequency codes that current pandas accepts (pandas 3 removed "M" and "H")."""
import os
import sys
import time
import unittest
import warnings

backend_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_path not in sys.path:
    sys.path.insert(0, backend_path)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from app.ml.data_cleaner import DataCleaner  # noqa: E402
from app.ml.forecast_candidates import describe_forecast_candidates  # noqa: E402
from app.ml.forecaster import ForecastingEngine, to_pandas_freq  # noqa: E402
from app.profiling.dates import detect_day_first, looks_like_dates, parse_dates  # noqa: E402


def iso(values):
    return list(parse_dates(pd.Series(values)).dt.strftime("%Y-%m-%d").fillna("NaT"))


class TestParseDates(unittest.TestCase):
    def test_day_first_column_with_an_ambiguous_first_value(self):
        # pandas' default reads 05/06 as May 6 and turns the three later dates into blanks
        self.assertEqual(
            iso(["05/06/2024", "06/06/2024", "13/06/2024", "14/06/2024", "20/06/2024"]),
            ["2024-06-05", "2024-06-06", "2024-06-13", "2024-06-14", "2024-06-20"],
        )

    def test_month_first_column_is_still_month_first(self):
        self.assertEqual(iso(["06/05/2024", "06/13/2024", "06/14/2024"]), ["2024-06-05", "2024-06-13", "2024-06-14"])

    def test_fully_ambiguous_column_stays_month_first_as_before(self):
        self.assertEqual(iso(["03/04/2024", "04/04/2024"]), ["2024-03-04", "2024-04-04"])

    def test_other_separators_and_formats(self):
        self.assertEqual(iso(["25-12-2024", "01-01-2025"]), ["2024-12-25", "2025-01-01"])
        self.assertEqual(iso(["25.12.24", "01.01.25"]), ["2024-12-25", "2025-01-01"])
        self.assertEqual(iso(["25/12/2024 10:30", "01/01/2025 08:00"]), ["2024-12-25", "2025-01-01"])
        self.assertEqual(iso(["2024-01-05", "2024-12-31"]), ["2024-01-05", "2024-12-31"])
        self.assertEqual(iso(["Jan 5, 2024", "Dec 31, 2024"]), ["2024-01-05", "2024-12-31"])

    def test_blanks_stay_blank_and_text_is_not_a_date(self):
        self.assertEqual(iso(["25/12/2024", None, "", "01/01/2025"]), ["2024-12-25", "NaT", "NaT", "2025-01-01"])
        self.assertFalse(looks_like_dates(pd.Series(["Card", "Wire"] * 10)))
        self.assertFalse(looks_like_dates(pd.Series([1, 2, 3])))
        self.assertTrue(looks_like_dates(pd.Series(["13/06/2024", "14/06/2024", "05/06/2024"])))

    def test_detect_day_first(self):
        self.assertTrue(detect_day_first(["13/01/2024", "02/02/2024"]))
        self.assertFalse(detect_day_first(["01/13/2024"]))
        self.assertFalse(detect_day_first(["01/02/2024"]))
        self.assertIsNone(detect_day_first(["abc"]))

    def test_it_is_fast_and_loses_nothing_on_large_day_first_data(self):
        days = pd.date_range("2020-01-01", periods=1500).strftime("%d/%m/%Y")
        big = pd.Series(np.random.default_rng(1).choice(days, 100_000))
        t = time.time()
        out = parse_dates(big)
        self.assertLess(time.time() - t, 3.0)
        self.assertEqual(int(out.isna().sum()), 0)


class TestCleanerKeepsDates(unittest.TestCase):
    def test_automated_clean_does_not_corrupt_day_first_dates(self):
        n = 60
        dates = pd.date_range("2024-01-01", periods=n)
        df = pd.DataFrame({"order_date": dates.strftime("%d/%m/%Y"), "amount": np.arange(n, dtype=float)})
        cleaned, report = DataCleaner.clean_automated(df)
        self.assertEqual(int(cleaned["order_date"].isna().sum()), 0, report["audit_log"])
        self.assertEqual(list(pd.to_datetime(cleaned["order_date"]).dt.strftime("%d/%m/%Y")), list(df["order_date"]))

    def test_customized_clean_does_not_corrupt_day_first_dates_either(self):
        n = 60
        dates = pd.date_range("2024-01-01", periods=n)
        df = pd.DataFrame({"order_date": dates.strftime("%d/%m/%Y"), "amount": np.arange(n, dtype=float)})
        cleaned, _ = DataCleaner.clean_customized(df, {"datetime_handling": {"extract_features": [], "drop_original": False}})
        self.assertEqual(int(cleaned["order_date"].isna().sum()), 0)


class TestForecastKeepsEveryRow(unittest.TestCase):
    def _day_first_orders(self):
        days = pd.date_range("2024-01-01", periods=200)  # 28 full weeks
        return pd.DataFrame({"order_date": days.strftime("%d/%m/%Y"), "sales": 10.0})

    def test_no_rows_are_silently_dropped_for_day_first_dates(self):
        df = self._day_first_orders()
        r = ForecastingEngine.forecast(df, "sales", "order_date", aggregation="sum", resample="W", forecast_horizon=2)
        self.assertEqual(r["unreadable_date_rows"], 0)
        self.assertTrue(all(abs(h["value"] - 70.0) < 1e-6 for h in r["historical_points"]))  # 7 days x 10 each week

    def test_unreadable_dates_are_counted_not_hidden(self):
        df = self._day_first_orders()
        df.loc[[3, 9, 15], "order_date"] = "sometime in march"
        r = ForecastingEngine.forecast(df, "sales", "order_date", aggregation="sum", resample="W", forecast_horizon=2)
        self.assertEqual(r["unreadable_date_rows"], 3)

    def test_blank_dates_are_not_reported_as_unreadable(self):
        df = self._day_first_orders()
        df.loc[[3, 9], "order_date"] = None
        r = ForecastingEngine.forecast(df, "sales", "order_date", aggregation="sum", resample="W", forecast_horizon=2)
        self.assertEqual(r["unreadable_date_rows"], 0)

    def test_candidates_see_day_first_columns_and_the_right_history_length(self):
        c = describe_forecast_candidates(self._day_first_orders())
        self.assertTrue(c["has_dates"])
        self.assertEqual(c["history_days"], 200)


class TestFrequencyAliases(unittest.TestCase):
    def test_aliases_are_accepted_by_this_pandas_without_warnings(self):
        for code in ("D", "W", "M", "MS", "H", "Q"):
            with self.subTest(code), warnings.catch_warnings():
                warnings.simplefilter("error")  # a FutureWarning today is a crash on pandas 3
                pd.date_range("2024-01-31", periods=3, freq=to_pandas_freq(code))

    def test_monthly_data_forecasts_without_deprecation_warnings(self):
        months = pd.date_range("2021-01-31", periods=40, freq="ME")
        df = pd.DataFrame({"day": months.strftime("%Y-%m-%d"), "revenue": 100 + np.arange(40) * 3.0})
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            r = ForecastingEngine.forecast(df, "revenue", "day", forecast_horizon=4, model_type="random_forest")
        self.assertEqual(len(r["forecast_points"]), 4)

    def test_hourly_data_forecasts_without_deprecation_warnings(self):
        hours = pd.date_range("2024-01-01", periods=240, freq="h")
        df = pd.DataFrame({"ts": hours.strftime("%Y-%m-%d %H:%M:%S"), "load": np.sin(np.arange(240) / 5) + 5})
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            r = ForecastingEngine.forecast(df, "load", "ts", forecast_horizon=6, model_type="random_forest")
        self.assertEqual(len(r["forecast_points"]), 6)


if __name__ == "__main__":
    unittest.main()
