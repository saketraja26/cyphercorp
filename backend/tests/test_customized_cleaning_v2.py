import numpy as np
import pandas as pd
import pytest
from app.ml.data_cleaner import DataCleaner, detect_column_role


def test_profile_dataset_for_cleaning():
    df = pd.DataFrame({
        "customer_id": ["C101", "C102", "C103", "C104", "C105"],
        "age": [25.0, 30.0, np.nan, 45.0, 150.0],
        "gender": ["Male", "female", "MALE", "Male", "Female"],
        "signup_date": ["2023-01-01", "2023-02-15", "2023-03-20", "2023-04-10", "2023-05-01"],
        "constant_col": [1, 1, 1, 1, 1],
    })

    profile = DataCleaner.profile_dataset_for_cleaning(df)
    assert profile["total_rows"] == 5
    assert profile["total_columns"] == 5
    assert profile["numeric_count"] >= 1
    assert profile["total_missing_cells"] == 1

    col_dict = {c["name"]: c for c in profile["columns"]}
    assert col_dict["customer_id"]["detected_role"] == "identifier"
    assert col_dict["constant_col"]["detected_role"] == "constant"
    assert "Constant Column Detected" in col_dict["constant_col"]["recommendation"]


def test_validate_cleaning_config():
    df = pd.DataFrame({
        "income": [-10, 500, 1000],
        "category": ["A", "B", "C"],
    })

    # Test invalid log transform on negative numbers
    config_invalid = {
        "column_rules": {
            "income": {"transformation": "log1p"},
            "category": {"outlier_treatment": "cap"},
        }
    }
    is_valid, errors, warnings = DataCleaner.validate_cleaning_config(df, config_invalid)
    assert not is_valid
    assert len(errors) == 1
    assert len(warnings) == 1
    assert "Log transformation cannot be applied to 'income'" in errors[0]
    assert "Outlier remediation on non-numeric column 'category' will be safely ignored" in warnings[0]


def test_clean_customized_separated_outliers_and_scaling():
    df = pd.DataFrame({
        "user_id": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        "score": [10.0, 12.0, 11.0, 13.0, 10.0, 12.0, 11.0, 14.0, 12.0, 500.0],
        "city": [" New York ", "new york", "London", "LONDON", "Paris", "paris", "London", "New York", "Paris", "London"],
        "created_at": ["2023-01-01", "2023-01-02", "2023-01-03", "2023-01-04", "2023-01-05", "2023-01-06", "2023-01-07", "2023-01-08", "2023-01-09", "2023-01-10"],
    })

    config = {
        "deduplication": {"strategy": "keep_first"},
        "datetime_handling": {
            "extract_features": ["year", "month", "day_of_week", "is_weekend"],
            "drop_original": False,
        },
        "categorical_normalization": {
            "trim_whitespace": True,
            "case_normalization": "lowercase",
        },
        "numerical_handling": {"strategy": "median"},
        "outliers": {
            "detection_method": "iqr",
            "treatment_method": "cap",
            "iqr_multiplier": 1.5,
        },
        "categorical_handling": {
            "strategy": "mode",
            "encoding": "one_hot",
        },
    }

    cleaned_df, report = DataCleaner.clean_customized(df, config)
    
    # Check outlier capping
    assert cleaned_df["score"].max() < 500.0
    
    # Check category normalization
    assert "created_at_year" in cleaned_df.columns
    assert "created_at_is_weekend" in cleaned_df.columns
    
    # Check audit log & tabbed diff structures
    assert len(report["audit_log"]) > 0
    assert "changed_values" in report
    assert "encoding_info" in report
