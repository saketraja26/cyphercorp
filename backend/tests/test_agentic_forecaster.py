import numpy as np
import pandas as pd
import pytest

from app.ml.agentic_forecaster import (
    AgenticForecastingOrchestrator,
    extract_scenario_intent,
    generate_analyst_narrative,
    run_dual_inference,
)


@pytest.fixture
def sample_multivariate_df():
    dates = pd.date_range("2023-01-01", periods=60, freq="D")
    marketing = np.linspace(100, 200, 60) + np.random.normal(0, 5, 60)
    # Sales driven by trend + marketing spend
    sales = 500 + 2.5 * marketing + np.sin(np.linspace(0, 10, 60)) * 50
    return pd.DataFrame({
        "order_date": dates,
        "revenue": sales,
        "marketing_spend": marketing,
        "ad_clicks": marketing * 10,
    })


def test_extract_scenario_intent():
    columns = ["order_date", "revenue", "marketing_spend", "ad_clicks"]
    num_cols = ["revenue", "marketing_spend", "ad_clicks"]
    date_cols = ["order_date"]

    intent = extract_scenario_intent(
        query="If we increase marketing spend by 15% next quarter, how will it impact revenue?",
        columns=columns,
        numeric_columns=num_cols,
        date_columns=date_cols,
        default_target="revenue",
        default_date="order_date",
    )

    assert intent["target_metric"] == "revenue"
    assert intent["date_column"] == "order_date"
    assert len(intent["adjustments"]) > 0
    adj = intent["adjustments"][0]
    assert adj["column"] in ["marketing_spend", "revenue"]
    assert adj["operator"] == "multiply"
    assert pytest.approx(adj["value"], 0.05) == 1.15


def test_dual_inference_computation(sample_multivariate_df):
    adjustments = [{
        "column": "marketing_spend",
        "operator": "multiply",
        "value": 1.20,
    }]

    result = run_dual_inference(
        df=sample_multivariate_df,
        target_column="revenue",
        date_column="order_date",
        forecast_horizon=14,
        adjustments=adjustments,
        model_type="random_forest",
    )

    assert len(result["historical_points"]) == 60
    assert len(result["baseline_forecast"]) == 14
    assert len(result["scenario_forecast"]) == 14
    assert len(result["timeline_comparison"]) == 14
    assert "metrics" in result
    assert "cumulative_delta" in result["metrics"]
    assert "average_pct_variance" in result["metrics"]
    assert "peak_divergence_date" in result["metrics"]


def test_reporter_narrative():
    metrics = {
        "cumulative_baseline": 100000.0,
        "cumulative_scenario": 115000.0,
        "cumulative_delta": 15000.0,
        "average_pct_variance": 15.0,
        "peak_divergence_date": "2023-03-15",
        "peak_divergence_delta": 1200.0,
        "model_type": "Random Forest Regressor",
    }
    adjustments = [{"column": "marketing_spend", "operator": "multiply", "value": 1.15}]

    narrative = generate_analyst_narrative(
        user_query="Increase marketing spend by 15%",
        scenario_name="+15% Marketing Spend",
        target_metric="revenue",
        metrics=metrics,
        adjustments=adjustments,
    )

    assert "executive_report" in narrative
    assert len(narrative["executive_report"]) > 50
    assert "EXECUTIVE" in narrative["executive_report"].upper()


def test_orchestrator_end_to_end(sample_multivariate_df):
    output = AgenticForecastingOrchestrator.execute(
        df=sample_multivariate_df,
        query="What happens if marketing spend increases by 10% next month?",
        target_column="revenue",
        date_column="order_date",
        forecast_horizon=30,
        model_type="auto",
    )

    assert output["target_column"] == "revenue"
    assert output["date_column"] == "order_date"
    assert len(output["baseline_forecast"]) == 30
    assert len(output["scenario_forecast"]) == 30
    assert "analyst_narrative" in output
    assert output["metrics"]["cumulative_delta"] is not None
