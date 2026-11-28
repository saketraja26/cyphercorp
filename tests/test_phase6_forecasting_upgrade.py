import os
import sys
import unittest
import pandas as pd
import numpy as np

backend_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend"))
if backend_path not in sys.path:
    sys.path.insert(0, backend_path)

from app.ml.forecaster import ForecastingEngine, run_gradient_boosted_backtest
from app.ml.agentic_forecaster import fact_check_narrative


class TestPhase6ForecastingUpgrade(unittest.TestCase):
    def setUp(self):
        dates = pd.date_range(start="2024-01-01", periods=60, freq="D")
        sales = [100 + i * 2.5 + np.random.normal(0, 3) for i in range(60)]
        self.df = pd.DataFrame({"date": dates, "sales": sales})

    def test_forecasting_engine_multi_model(self):
        res = ForecastingEngine.forecast(
            df=self.df,
            target_column="sales",
            date_column="date",
            forecast_horizon=14,
            frequency="D",
            model_type="auto",
        )
        self.assertIn("forecast_points", res)
        self.assertEqual(len(res["forecast_points"]), 14)
        self.assertIn("metrics", res)
        self.assertIn("mape", res["metrics"])

    def test_gradient_boosted_backtest(self):
        series = self.df.set_index("date")
        res = run_gradient_boosted_backtest(series, "sales", horizon=5, n_splits=3)
        self.assertEqual(res["status"], "completed")
        self.assertEqual(res["n_folds"], 3)
        self.assertIn("mean_rmse", res)

    def test_narrative_fact_checker_catches_hallucinations(self):
        metrics = {
            "average_pct_variance": 12.5,
            "cumulative_delta": 4500.0,
        }
        # Intentionally wrong percentage in mock LLM text
        hallucinated_text = "The scenario projects an incredible increase of 85.0% over baseline predictions."
        checked = fact_check_narrative(hallucinated_text, metrics)
        self.assertIn("12.5% (fact-checked)", checked)


if __name__ == "__main__":
    unittest.main()

