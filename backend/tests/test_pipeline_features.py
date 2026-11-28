import io
import json
import numpy as np
import pandas as pd
import pytest

from app.datasets.data_ingestion import (
    clean_column_names,
    dataframe_to_preview,
    ingest_file_stream,
    parse_csv_stream,
    parse_excel_stream,
    parse_json_stream,
    parse_parquet_stream,
)
from app.ml.data_cleaner import DataCleaner, compute_data_quality_score
from app.ml.forecaster import ForecastingEngine
from app.datasets.exporter import export_dataframe_to_stream


def test_clean_column_names():
    df = pd.DataFrame(columns=["  Name  ", "Unnamed: 1", "Total Sales\n", "Name  "])
    df = clean_column_names(df)
    assert df.columns[0] == "Name"
    assert df.columns[1] == "column_2"
    assert df.columns[2] == "Total Sales"
    assert df.columns[3] == "Name_1"


def test_multi_format_ingestion():
    # CSV
    csv_bytes = b"id,val\n1,10\n2,20\n"
    df_csv, meta_csv = ingest_file_stream(csv_bytes, "test.csv")
    assert meta_csv["format"] == "csv"
    assert len(df_csv) == 2

    # JSON
    json_bytes = json.dumps([{"id": 1, "val": 10}, {"id": 2, "val": 20}]).encode("utf-8")
    df_json, meta_json = ingest_file_stream(json_bytes, "test.json")
    assert meta_json["format"] == "json"
    assert len(df_json) == 2

    # Excel
    buf = io.BytesIO()
    pd.DataFrame({"id": [1, 2], "val": [10, 20]}).to_excel(buf, index=False, engine="openpyxl")
    df_excel, meta_excel = ingest_file_stream(buf.getvalue(), "test.xlsx")
    assert meta_excel["format"] == "excel"
    assert len(df_excel) == 2

    # Parquet
    pq_buf = io.BytesIO()
    pd.DataFrame({"id": [1, 2], "val": [10, 20]}).to_parquet(pq_buf, index=False, engine="pyarrow")
    df_pq, meta_pq = ingest_file_stream(pq_buf.getvalue(), "test.parquet")
    assert meta_pq["format"] == "parquet"
    assert len(df_pq) == 2


def test_automated_data_cleaning():
    raw_data = pd.DataFrame({
        "order_date": ["2023-01-01", "2023-01-02", "2023-01-03", "2023-01-03", "2023-01-04", "2023-01-05"] * 5,
        "revenue": [100.0, None, 150.0, 150.0, 200.0, 99999.0] * 5,
        "category": ["Electronics", "Electronics", None, None, "Home", "Fashion"] * 5,
    })

    cleaned_df, report = DataCleaner.clean_automated(raw_data)
    assert report["mode"] == "automated"
    assert cleaned_df["revenue"].isna().sum() == 0
    assert cleaned_df["category"].isna().sum() == 0
    assert report["rows_removed"] > 0  # Duplicates removed
    assert len(report["audit_log"]) > 0


def test_customized_data_cleaning():
    raw_data = pd.DataFrame({
        "date": ["2023-01-01", "2023-01-02", "2023-01-03", "2023-01-04"],
        "metric_a": [10.0, None, 30.0, 1000.0],
        "formatted_num": ["$100.0", "$200.0", None, "$400.0"],
        "category": ["A", "B", "A", None],
    })

    custom_config = {
        "missing_values": {
            "strategy": "median",
            "column_strategies": {"category": "constant"},
            "constant_value": "Unknown",
        },
        "deduplication": {"enabled": True},
        "type_conversion": {"datetime_columns": ["date"]},
        "outliers": {
            "enabled": True,
            "method": "z_score",
            "z_threshold": 1.5,
            "action": "cap",
        },
    }

    cleaned_df, report = DataCleaner.clean_customized(raw_data, custom_config)
    assert report["mode"] == "customized"
    assert cleaned_df["metric_a"].isna().sum() == 0
    assert cleaned_df["formatted_num"].isna().sum() == 0
    assert pd.api.types.is_numeric_dtype(cleaned_df["formatted_num"])
    assert cleaned_df["category"].isna().sum() == 0
    assert cleaned_df.loc[3, "category"] == "Unknown"
    assert pd.api.types.is_datetime64_any_dtype(cleaned_df["date"])


def test_forecasting_engine():
    dates = pd.date_range("2023-01-01", periods=40, freq="D")
    df = pd.DataFrame({
        "timestamp": dates,
        "sales": [50 + 2 * i + (i % 7) * 5 for i in range(40)],
    })

    forecast_res = ForecastingEngine.forecast(
        df=df,
        target_column="sales",
        date_column="timestamp",
        forecast_horizon=10,
        model_type="auto",
    )

    assert forecast_res["target_column"] == "sales"
    assert len(forecast_res["historical_points"]) == 40
    assert len(forecast_res["forecast_points"]) == 10
    assert "metrics" in forecast_res
    assert "insights" in forecast_res
    assert forecast_res["forecast_points"][0]["predicted"] is not None
    assert forecast_res["forecast_points"][0]["lower_bound"] <= forecast_res["forecast_points"][0]["upper_bound"]


def test_streaming_exporter():
    df = pd.DataFrame({"col_a": [1, 2, 3], "col_b": ["x", "y", "z"]})

    for fmt in ["csv", "xlsx", "parquet", "json"]:
        stream_resp = export_dataframe_to_stream(df, export_format=fmt, filename="unit_test")
        assert stream_resp.status_code == 200
        assert "Content-Disposition" in stream_resp.headers
        assert fmt in stream_resp.headers["Content-Disposition"]
