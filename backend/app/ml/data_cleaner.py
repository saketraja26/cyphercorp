import math
import re
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


def compute_data_quality_score(df: pd.DataFrame) -> Dict[str, Any]:
    """Calculate an objective Data Quality Health Score (0-100)."""
    if df.empty:
        return {"overall_score": 0, "completeness": 0, "uniqueness": 0, "validity": 0}

    total_cells = df.shape[0] * df.shape[1]
    if total_cells == 0:
        return {"overall_score": 0, "completeness": 0, "uniqueness": 0, "validity": 0}

    # 1. Completeness (% of non-null cells)
    missing_cells = df.isna().sum().sum()
    completeness = max(0.0, min(100.0, (1.0 - (missing_cells / total_cells)) * 100))

    # 2. Uniqueness (% of unique rows)
    duplicate_rows = df.duplicated().sum()
    uniqueness = max(0.0, min(100.0, (1.0 - (duplicate_rows / len(df))) * 100)) if len(df) > 0 else 100.0

    # 3. Validity (absence of infinite or blank strings)
    invalid_cells = 0
    for col in df.columns:
        if df[col].dtype == object or str(df[col].dtype) == "string":
            invalid_cells += int((df[col].astype(str).str.strip() == "").sum())
        elif pd.api.types.is_numeric_dtype(df[col]):
            invalid_cells += int(np.isinf(df[col]).sum())

    validity = max(0.0, min(100.0, (1.0 - (invalid_cells / total_cells)) * 100))

    # Weighted Overall Score
    overall_score = round(0.50 * completeness + 0.30 * uniqueness + 0.20 * validity, 1)

    return {
        "overall_score": overall_score,
        "completeness": round(completeness, 1),
        "uniqueness": round(uniqueness, 1),
        "validity": round(validity, 1),
        "total_rows": int(len(df)),
        "total_columns": int(df.shape[1]),
        "missing_cells": int(missing_cells),
        "duplicate_rows": int(duplicate_rows),
    }


def coerce_numeric_string(val: Any) -> Any:
    """Strip currency symbols, commas, and formatting from potential numeric strings."""
    if pd.isna(val):
        return val
    if isinstance(val, (int, float)):
        return val
    if isinstance(val, str):
        cleaned = re.sub(r"[^\d.\-+eE]", "", val)
        try:
            return float(cleaned)
        except ValueError:
            return val
    return val


from app.profiling.identifiers import is_identifier_column as _canonical_is_id


def is_identifier_column(col: str, df: pd.DataFrame) -> bool:
    """Check if a column is an identifier using the canonical profiling function."""
    if col not in df.columns or df.empty:
        return False
    return _canonical_is_id(df[col], col, len(df))



def detect_column_role(col: str, df: pd.DataFrame) -> str:
    """Detect the logical role of a column within the dataset."""
    if df[col].nunique() <= 1 and len(df) > 1:
        return "constant"
    if is_identifier_column(col, df):
        return "identifier"
    if pd.api.types.is_datetime64_any_dtype(df[col]):
        return "datetime"
    
    # Check if boolean-like
    vals = set(df[col].dropna().astype(str).str.strip().str.lower().unique())
    if vals and vals.issubset({"true", "false", "yes", "no", "y", "n", "1", "0", "1.0", "0.0"}):
        return "boolean"

    if pd.api.types.is_numeric_dtype(df[col]):
        if df[col].nunique() <= 5 and len(df) > 20:
            return "categorical"
        return "continuous"

    # String / Object checks
    sample = df[col].dropna()
    if len(sample) > 0:
        avg_len = sample.astype(str).str.len().mean()
        uniq_ratio = df[col].nunique() / max(1, len(sample))
        if avg_len > 40 or (uniq_ratio > 0.8 and len(sample) > 50):
            return "free_text"

    return "categorical"


def auto_detect_datetime_columns(df: pd.DataFrame) -> List[str]:
    """Identify columns that contain predominantly date/time values."""
    datetime_cols = []
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            datetime_cols.append(col)
            continue

        if df[col].dtype == object or str(df[col].dtype) == "string":
            sample = df[col].dropna().head(30)
            if len(sample) < 3:
                continue

            col_lower = str(col).lower()
            is_date_name = any(k in col_lower for k in ["date", "time", "year", "month", "timestamp", "dt"])

            parsed_count = 0
            for val in sample:
                val_str = str(val).strip()
                if len(val_str) < 4:
                    continue
                try:
                    pd.to_datetime(val_str, errors="raise")
                    parsed_count += 1
                except Exception:
                    pass

            ratio = parsed_count / len(sample)
            if ratio >= 0.75 or (is_date_name and ratio >= 0.50):
                datetime_cols.append(col)

    return datetime_cols


class DataCleaner:
    """Comprehensive data cleaning engine supporting Automated & Customized pipelines."""

    @staticmethod
    def profile_dataset_for_cleaning(df: pd.DataFrame) -> Dict[str, Any]:
        """
        Perform deep dataset profiling for cleaning workspace.
        """
        if df.empty:
            return {
                "total_rows": 0,
                "total_columns": 0,
                "numeric_count": 0,
                "categorical_count": 0,
                "datetime_count": 0,
                "boolean_count": 0,
                "text_count": 0,
                "total_missing_cells": 0,
                "duplicate_rows": 0,
                "total_outliers": 0,
                "columns": [],
            }

        total_rows = len(df)
        total_cols = df.shape[1]
        total_missing = int(df.isna().sum().sum())
        duplicate_rows = int(df.duplicated().sum())

        numeric_cols = []
        categorical_cols = []
        datetime_cols = []
        boolean_cols = []
        text_cols = []
        column_profiles = []
        total_outliers = 0

        for col in df.columns:
            role = detect_column_role(col, df)
            missing_cnt = int(df[col].isna().sum())
            missing_pct = round(missing_cnt / total_rows * 100, 1)
            uniq_cnt = int(df[col].nunique())
            uniq_pct = round(uniq_cnt / max(1, total_rows) * 100, 1)

            col_prof = {
                "name": col,
                "data_type": str(df[col].dtype),
                "detected_role": role,
                "missing_count": missing_cnt,
                "missing_pct": missing_pct,
                "unique_count": uniq_cnt,
                "unique_pct": uniq_pct,
                "outliers_count": 0,
                "recommendation": "",
            }

            if role == "continuous":
                numeric_cols.append(col)
                series = df[col].dropna()
                if len(series) > 0:
                    q1 = series.quantile(0.25)
                    q3 = series.quantile(0.75)
                    iqr = q3 - q1
                    outliers_cnt = int(((series < (q1 - 1.5 * iqr)) | (series > (q3 + 1.5 * iqr))).sum())
                    col_prof["outliers_count"] = outliers_cnt
                    total_outliers += outliers_cnt
                    col_prof["min"] = float(series.min())
                    col_prof["max"] = float(series.max())
                    col_prof["mean"] = round(float(series.mean()), 2)
                    col_prof["median"] = round(float(series.median()), 2)

            elif role == "datetime":
                datetime_cols.append(col)
            elif role == "boolean":
                boolean_cols.append(col)
            elif role == "free_text":
                text_cols.append(col)
                col_prof["recommendation"] = "Detected as free text. Encoding is disabled by default."
            elif role == "identifier":
                text_cols.append(col)
                if uniq_pct > 90:
                    col_prof["recommendation"] = f"High Cardinality ({uniq_pct}% unique). Recommended: Exclude from categorical encoding."
            elif role == "constant":
                col_prof["recommendation"] = "Constant Column Detected (1 unique value). Recommended: Remove column."

            if role == "categorical":
                categorical_cols.append(col)
                top_counts = df[col].value_counts().head(5).to_dict()
                col_prof["sample_counts"] = {str(k): int(v) for k, v in top_counts.items()}

            column_profiles.append(col_prof)

        return {
            "total_rows": total_rows,
            "total_columns": total_cols,
            "numeric_count": len(numeric_cols),
            "categorical_count": len(categorical_cols),
            "datetime_count": len(datetime_cols),
            "boolean_count": len(boolean_cols),
            "text_count": len(text_cols),
            "total_missing_cells": total_missing,
            "duplicate_rows": duplicate_rows,
            "total_outliers": total_outliers,
            "columns": column_profiles,
        }

    @staticmethod
    def validate_cleaning_config(df: pd.DataFrame, config: Dict[str, Any]) -> Tuple[bool, List[str], List[str]]:
        """
        Validate data cleaning rules before execution to prevent unsafe transformations.
        """
        errors = []
        warnings = []

        column_rules = config.get("column_rules", {})
        cat_conf = config.get("categorical_handling", {})
        num_conf = config.get("numerical_handling", {})

        for col, rule in column_rules.items():
            if col not in df.columns:
                continue

            role = detect_column_role(col, df)
            trans = rule.get("transformation", "none")
            enc = rule.get("encoding", "none")
            outlier_treat = rule.get("outlier_treatment", "none")

            # Check Log transform on non-positive numeric data
            if trans == "log1p" and pd.api.types.is_numeric_dtype(df[col]):
                min_val = df[col].min()
                if pd.notna(min_val) and min_val <= -1:
                    errors.append(f"Log transformation cannot be applied to '{col}' because values are <= -1 (min: {min_val}).")

            # Check One-Hot on High Cardinality / Text
            if enc == "one_hot":
                if role in ["free_text", "identifier"] and df[col].nunique() > 30:
                    warnings.append(f"One-Hot encoding on high-cardinality column '{col}' ({df[col].nunique()} unique) will create excessive dummy columns.")

            # Check Outliers on Categorical
            if outlier_treat != "none" and (role in ["categorical", "free_text", "identifier"] or not pd.api.types.is_numeric_dtype(df[col])):
                warnings.append(f"Outlier remediation on non-numeric column '{col}' will be safely ignored.")

        return len(errors) == 0, errors, warnings

    @staticmethod
    def clean_automated(df_in: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Execute Smart 1-Click Automated Cleaning Pipeline."""
        df = df_in.copy()
        audit_log: List[str] = []
        initial_score = compute_data_quality_score(df)
        orig_shape = df.shape
        missing_resolved = 0
        outliers_treated = 0

        for col in df.columns:
            if df[col].dtype == object or str(df[col].dtype) == "string":
                df[col] = df[col].apply(lambda x: x.strip() if isinstance(x, str) else x)
                df[col] = df[col].replace(r"^\s*$", np.nan, regex=True)

        dt_cols = auto_detect_datetime_columns(df)
        for col in dt_cols:
            try:
                converted = pd.to_datetime(df[col], errors="coerce")
                if converted.notna().sum() > 0:
                    df[col] = converted
                    audit_log.append(f"Converted '{col}' to proper dates.")
            except Exception:
                pass

        dup_count = int(df.duplicated().sum())
        duplicates_removed = dup_count
        if dup_count > 0:
            df = df.drop_duplicates().reset_index(drop=True)
            audit_log.append(f"Removed {dup_count} repeated rows (exact copies of another row).")

        for col in df.columns:
            missing_count = int(df[col].isna().sum())
            if missing_count == 0:
                continue
            missing_resolved += missing_count

            if pd.api.types.is_datetime64_any_dtype(df[col]):
                df[col] = df[col].ffill().bfill()
                audit_log.append(f"Filled {missing_count} blank dates in '{col}' using the nearest known date.")
            elif pd.api.types.is_numeric_dtype(df[col]) and not is_identifier_column(col, df):
                skewness = df[col].skew()
                if pd.notna(skewness) and abs(skewness) > 1.0:
                    median_val = df[col].median()
                    df[col] = df[col].fillna(median_val)
                    audit_log.append(f"Filled {missing_count} blanks in '{col}' with the typical value, {median_val:.2f} (the median, which ignores extreme values).")
                else:
                    mean_val = df[col].mean()
                    df[col] = df[col].fillna(mean_val)
                    audit_log.append(f"Filled {missing_count} blanks in '{col}' with the average, {mean_val:.2f}.")
            else:
                mode_series = df[col].mode()
                if not mode_series.empty and pd.notna(mode_series.iloc[0]):
                    mode_val = mode_series.iloc[0]
                    df[col] = df[col].fillna(mode_val)
                    audit_log.append(f"Filled {missing_count} blanks in '{col}' with the most common value, '{mode_val}'.")
                else:
                    df[col] = df[col].fillna("Unknown")
                    audit_log.append(f"Filled {missing_count} blanks in '{col}' with 'Unknown'.")

        numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not is_identifier_column(c, df)]
        for col in numeric_cols:
            if df[col].nunique() < 10:
                continue

            series = df[col].dropna()
            if len(series) < 10:
                continue

            std_val = series.std()
            if std_val == 0 or np.isnan(std_val):
                continue

            mean_val = series.mean()
            z_scores = np.abs((series - mean_val) / std_val)
            outliers = z_scores > 3.0
            outlier_count = int(outliers.sum())

            if outlier_count > 0:
                outliers_treated += outlier_count
                lower_p = series.quantile(0.01)
                upper_p = series.quantile(0.99)
                df[col] = df[col].clip(lower=lower_p, upper=upper_p)
                audit_log.append(
                    f"Pulled {outlier_count} unusually high or low values in '{col}' back into the normal range ({lower_p:.2f} to {upper_p:.2f})."
                )

        final_score = compute_data_quality_score(df)

        report = {
            "mode": "automated",
            "original_shape": list(orig_shape),
            "cleaned_shape": list(df.shape),
            "rows_removed": orig_shape[0] - df.shape[0],
            "missing_values_resolved": missing_resolved,
            "duplicates_removed": duplicates_removed,
            "outliers_treated": outliers_treated,
            "initial_quality_score": initial_score,
            "final_quality_score": final_score,
            "quality_gain": round(final_score["overall_score"] - initial_score["overall_score"], 1),
            "audit_log": audit_log,
        }

        return df, report

    @staticmethod
    def clean_customized(df_in: pd.DataFrame, config: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Execute Production-Grade Customized Data Cleaning Pipeline with full audit, safety checks, and tabbed diff statistics.
        """
        df_orig = df_in.copy()
        df = df_in.copy()
        audit_log: List[str] = []
        changed_values: List[Dict[str, Any]] = []
        removed_rows_sample: List[Dict[str, Any]] = []
        changed_columns_info: List[Dict[str, Any]] = []
        encoding_info: List[Dict[str, Any]] = []

        initial_score = compute_data_quality_score(df)
        orig_shape = df.shape

        missing_resolved = 0
        duplicates_removed = 0
        outliers_treated = 0

        # --- 1. Deduplication ---
        dedup_conf = config.get("deduplication", {})
        strategy = dedup_conf.get("strategy", "keep_first" if dedup_conf.get("enabled", True) else "none")
        if strategy != "none":
            dup_mask = df.duplicated(keep=False if strategy == "remove_all" else ("last" if strategy == "keep_last" else "first"))
            dup_count = int(dup_mask.sum())
            if dup_count > 0:
                dropped_df = df[dup_mask].head(10)
                removed_rows_sample.extend(dropped_df.to_dict(orient="records"))
                df = df.drop_duplicates(keep=False if strategy == "remove_all" else ("last" if strategy == "keep_last" else "first")).reset_index(drop=True)
                duplicates_removed += dup_count
                audit_log.append(f"Removed {dup_count} repeated rows.")

        # --- 2. Datetime Parsing & Feature Extraction ---
        dt_conf = config.get("datetime_handling", {})
        dt_cols = auto_detect_datetime_columns(df)
        extract_opts = dt_conf.get("extract_features", [])  # ["year", "month", "day", "day_of_week", "hour", "is_weekend"]
        drop_orig_dt = dt_conf.get("drop_original", False)

        for col in dt_cols:
            if col in df.columns:
                try:
                    converted = pd.to_datetime(df[col], errors="coerce")
                    if converted.notna().sum() > 0:
                        df[col] = converted
                        audit_log.append(f"Converted '{col}' to proper dates.")
                        
                        if extract_opts:
                            new_cols_created = []
                            if "year" in extract_opts:
                                df[f"{col}_year"] = converted.dt.year
                                new_cols_created.append(f"{col}_year")
                            if "month" in extract_opts:
                                df[f"{col}_month"] = converted.dt.month
                                new_cols_created.append(f"{col}_month")
                            if "day" in extract_opts:
                                df[f"{col}_day"] = converted.dt.day
                                new_cols_created.append(f"{col}_day")
                            if "day_of_week" in extract_opts:
                                df[f"{col}_dayofweek"] = converted.dt.dayofweek
                                new_cols_created.append(f"{col}_dayofweek")
                            if "is_weekend" in extract_opts:
                                df[f"{col}_is_weekend"] = converted.dt.dayofweek.isin([5, 6]).astype(int)
                                new_cols_created.append(f"{col}_is_weekend")

                            changed_columns_info.append({
                                "column": col,
                                "type": "datetime_extraction",
                                "created_columns": new_cols_created,
                            })
                            audit_log.append(f"Added date columns from '{col}': {', '.join(new_cols_created)}.")

                        if drop_orig_dt:
                            df = df.drop(columns=[col])
                            audit_log.append(f"Removed the original date column '{col}'.")
                except Exception as e:
                    audit_log.append(f"Failed datetime extraction on '{col}': {str(e)}")

        # --- 3. Category Normalization & Numeric Coercion ---
        cat_norm = config.get("categorical_normalization", {})
        trim_str = cat_norm.get("trim_whitespace", True)
        c_case = cat_norm.get("case_normalization", "none")  # lowercase, uppercase, titlecase, none

        for col in df.columns:
            if df[col].dtype == object or str(df[col].dtype) == "string":
                if trim_str:
                    df[col] = df[col].apply(lambda x: x.strip() if isinstance(x, str) else x)
                if c_case == "lowercase":
                    df[col] = df[col].apply(lambda x: x.lower() if isinstance(x, str) else x)
                elif c_case == "uppercase":
                    df[col] = df[col].apply(lambda x: x.upper() if isinstance(x, str) else x)
                elif c_case == "titlecase":
                    df[col] = df[col].apply(lambda x: x.title() if isinstance(x, str) else x)
                df[col] = df[col].replace(r"^\s*$", np.nan, regex=True)

        for col in df.columns:
            if not is_identifier_column(col, df) and (df[col].dtype == object or str(df[col].dtype) == "string"):
                sample = df[col].dropna()
                if len(sample) >= 3:
                    coerced = sample.apply(coerce_numeric_string)
                    num_converted = pd.to_numeric(coerced, errors="coerce")
                    if num_converted.notna().sum() / len(sample) >= 0.7:
                        df[col] = df[col].apply(coerce_numeric_string)
                        df[col] = pd.to_numeric(df[col], errors="coerce")
                        audit_log.append(f"Cleaned up numbers written with symbols or commas in '{col}'.")

        # --- 4. Missing Values Imputation ---
        num_conf = config.get("numerical_handling", {})
        cat_conf = config.get("categorical_handling", {})
        missing_conf = config.get("missing_values", {})
        column_rules = config.get("column_rules", {})

        global_num_strat = num_conf.get("strategy", missing_conf.get("strategy", "median"))
        global_cat_strat = cat_conf.get("strategy", "mode")
        constant_val = cat_conf.get("constant_value", missing_conf.get("constant_value", "Unknown"))
        column_strategies = missing_conf.get("column_strategies", {})

        for col in list(df.columns):
            if col not in df.columns:
                continue

            missing_cnt = int(df[col].isna().sum())
            if missing_cnt == 0:
                continue

            role = detect_column_role(col, df)
            col_rule = column_rules.get(col, {})
            col_strat = col_rule.get("missing_strategy") or column_strategies.get(col) or (global_num_strat if role == "continuous" else global_cat_strat)

            if col_strat == "no_action" or col_strat == "none":
                continue

            if col_strat == "drop_col":
                df = df.drop(columns=[col])
                changed_columns_info.append({"column": col, "type": "dropped", "reason": "missing_values"})
                audit_log.append(f"Removed column '{col}' (your rule: drop columns with blanks).")
                continue

            if col_strat == "drop_rows":
                before_len = len(df)
                df = df.dropna(subset=[col]).reset_index(drop=True)
                dropped = before_len - len(df)
                missing_resolved += missing_cnt
                audit_log.append(f"Removed {dropped} rows that were blank in '{col}'.")
                continue

            # Compute Imputation Values
            fill_val = None
            if col_strat == "median" and pd.api.types.is_numeric_dtype(df[col]):
                fill_val = float(df[col].median())
            elif col_strat == "mean" and pd.api.types.is_numeric_dtype(df[col]):
                fill_val = float(df[col].mean())
            elif col_strat == "mode":
                m = df[col].mode()
                fill_val = m.iloc[0] if not m.empty else constant_val
            elif col_strat == "constant":
                fill_val = constant_val
            elif col_strat == "forward_fill":
                df[col] = df[col].ffill().bfill()
                missing_resolved += missing_cnt
                audit_log.append(f"Filled {missing_cnt} blanks in '{col}' with the last known value above.")
                continue
            elif col_strat == "backward_fill":
                df[col] = df[col].bfill().ffill()
                missing_resolved += missing_cnt
                audit_log.append(f"Filled {missing_cnt} blanks in '{col}' with the next known value below.")
                continue
            elif col_strat == "interpolate" and pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].interpolate(method="linear").ffill().bfill()
                missing_resolved += missing_cnt
                audit_log.append(f"Filled {missing_cnt} blanks in '{col}' by estimating between the values around them.")
                continue

            if fill_val is not None:
                # Track sample diff
                missing_idx = df[df[col].isna()].index[:5]
                for idx in missing_idx:
                    changed_values.append({
                        "column": col,
                        "row_index": int(idx),
                        "issue": "Missing Value",
                        "rule": f"Impute ({col_strat})",
                        "before": "null",
                        "after": str(fill_val),
                        "impact": "Data Completeness Restored",
                    })
                df[col] = df[col].fillna(fill_val)
                missing_resolved += missing_cnt
                audit_log.append(f"Filled {missing_cnt} blanks in '{col}' with {fill_val} ({col_strat}).")

        # --- 5. Outlier Remediation ---
        outlier_conf = config.get("outliers", {})
        global_detect = outlier_conf.get("detection_method", outlier_conf.get("method", "iqr"))
        global_treat = outlier_conf.get("treatment_method", outlier_conf.get("action", "cap"))
        iqr_mult = float(outlier_conf.get("iqr_multiplier", 1.5))
        z_thresh = float(outlier_conf.get("z_threshold", 3.0))

        numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not is_identifier_column(c, df)]

        for col in numeric_cols:
            if df[col].nunique() < 5:
                continue

            col_rule = column_rules.get(col, {})
            det_method = col_rule.get("outlier_detection", global_detect)
            treat_method = col_rule.get("outlier_treatment", global_treat)

            if det_method == "none" or treat_method == "none":
                continue

            series = df[col].dropna()
            mask = pd.Series(False, index=df.index)
            lower_bound, upper_bound = None, None

            if det_method == "iqr":
                q1 = series.quantile(0.25)
                q3 = series.quantile(0.75)
                iqr = q3 - q1
                if iqr > 0:
                    lower_bound = float(q1 - iqr_mult * iqr)
                    upper_bound = float(q3 + iqr_mult * iqr)
                    mask = (df[col] < lower_bound) | (df[col] > upper_bound)
            elif det_method == "z_score":
                mean_val = series.mean()
                std_val = series.std()
                if std_val > 0:
                    lower_bound = float(mean_val - z_thresh * std_val)
                    upper_bound = float(mean_val + z_thresh * std_val)
                    mask = np.abs((df[col] - mean_val) / std_val) > z_thresh
            elif det_method == "modified_z_score":
                med_val = series.median()
                mad = (series - med_val).abs().median()
                if mad > 0:
                    mod_z = 0.6745 * (df[col] - med_val).abs() / mad
                    mask = mod_z > 3.5
                    lower_bound = float(med_val - 3.5 * mad / 0.6745)
                    upper_bound = float(med_val + 3.5 * mad / 0.6745)

            outlier_cnt = int(mask.sum())
            if outlier_cnt > 0:
                outliers_treated += outlier_cnt
                if treat_method == "cap" and lower_bound is not None and upper_bound is not None:
                    outlier_indices = df[mask].index[:5]
                    for idx in outlier_indices:
                        changed_values.append({
                            "column": col,
                            "row_index": int(idx),
                            "issue": "Outlier",
                            "rule": f"{det_method.upper()} Cap",
                            "before": str(df.loc[idx, col]),
                            "after": str(round(upper_bound if df.loc[idx, col] > upper_bound else lower_bound, 2)),
                            "impact": "Variance Stabilized",
                        })
                    df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
                    audit_log.append(f"Pulled {outlier_cnt} unusual values in '{col}' back into the range {lower_bound:.2f} to {upper_bound:.2f}.")
                elif treat_method == "remove_rows":
                    df = df[~mask].reset_index(drop=True)
                    audit_log.append(f"Removed {outlier_cnt} rows with unusual values in '{col}'.")
                elif treat_method == "replace_median":
                    df.loc[mask, col] = df[col].median()
                    audit_log.append(f"Replaced {outlier_cnt} unusual values in '{col}' with the typical (median) value.")
                elif treat_method == "replace_mean":
                    df.loc[mask, col] = df[col].mean()
                    audit_log.append(f"Replaced {outlier_cnt} unusual values in '{col}' with the average.")
                elif treat_method == "flag_only":
                    df[f"is_outlier_{col}"] = mask.astype(int)
                    changed_columns_info.append({"column": f"is_outlier_{col}", "type": "outlier_flag"})
                    audit_log.append(f"Marked {outlier_cnt} unusual values in '{col}' in a new column 'is_outlier_{col}'.")

        # --- 6. Mathematical Scaling & Transformations ---
        for col in numeric_cols:
            if col not in df.columns:
                continue
            col_rule = column_rules.get(col, {})
            trans = col_rule.get("transformation", "none")

            if trans == "log1p":
                if (df[col] > -1).all():
                    df[col] = np.log1p(df[col])
                    audit_log.append(f"Compressed large values in '{col}' with a log transform so big and small numbers are comparable.")
            elif trans == "standard":
                std_val = df[col].std()
                if std_val > 0:
                    df[col] = (df[col] - df[col].mean()) / std_val
                    audit_log.append(f"Rescaled '{col}' to a common scale (standard scaling).")
            elif trans == "minmax":
                rng = df[col].max() - df[col].min()
                if rng > 0:
                    df[col] = (df[col] - df[col].min()) / rng
                    audit_log.append(f"Rescaled '{col}' to a 0 to 1 scale.")
            elif trans == "robust":
                q1 = df[col].quantile(0.25)
                q3 = df[col].quantile(0.75)
                iqr = q3 - q1
                if iqr > 0:
                    df[col] = (df[col] - df[col].median()) / iqr
                    audit_log.append(f"Rescaled '{col}' to a common scale that ignores extreme values.")

        # --- 7. Categorical Encoding ---
        global_enc = cat_conf.get("encoding", "none")
        cat_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_datetime64_any_dtype(df[c]) and not is_identifier_column(c, df)]

        for col in list(cat_cols):
            if col not in df.columns:
                continue
            col_rule = column_rules.get(col, {})
            enc = col_rule.get("encoding") or global_enc

            if enc == "none":
                continue

            if enc == "one_hot" and df[col].nunique() <= 30:
                dummies = pd.get_dummies(df[col], prefix=col, drop_first=False)
                df = pd.concat([df.drop(columns=[col]), dummies], axis=1)
                encoding_info.append({"column": col, "method": "One-Hot Encoding", "created_features": list(dummies.columns)})
                audit_log.append(f"Turned the text categories in '{col}' into {dummies.shape[1]} yes/no columns (one-hot encoding).")
            elif enc == "ordinal" or enc == "label":
                codes, _ = pd.factorize(df[col])
                df[col] = codes
                encoding_info.append({"column": col, "method": "Ordinal Encoding", "created_features": [col]})
                audit_log.append(f"Turned the text categories in '{col}' into numbered codes.")
            elif enc == "frequency":
                freqs = df[col].value_counts(normalize=True)
                df[col] = df[col].map(freqs).fillna(0.0)
                encoding_info.append({"column": col, "method": "Frequency Encoding", "created_features": [col]})
                audit_log.append(f"Replaced each category in '{col}' with how often it appears.")

        # --- 8. Constant Column Removal ---
        if config.get("remove_constant_columns", False):
            for col in list(df.columns):
                if df[col].nunique() <= 1:
                    df = df.drop(columns=[col])
                    changed_columns_info.append({"column": col, "type": "dropped", "reason": "constant_column"})
                    audit_log.append(f"Removed '{col}' because every row has the same value.")

        final_score = compute_data_quality_score(df)

        report = {
            "mode": "customized",
            "original_shape": list(orig_shape),
            "cleaned_shape": list(df.shape),
            "rows_removed": orig_shape[0] - df.shape[0],
            "missing_values_resolved": missing_resolved,
            "duplicates_removed": duplicates_removed,
            "outliers_treated": outliers_treated,
            "initial_quality_score": initial_score,
            "final_quality_score": final_score,
            "quality_gain": round(final_score["overall_score"] - initial_score["overall_score"], 1),
            "audit_log": audit_log,
            "changed_values": changed_values,
            "removed_rows_sample": removed_rows_sample,
            "changed_columns_info": changed_columns_info,
            "encoding_info": encoding_info,
        }

        return df, report
