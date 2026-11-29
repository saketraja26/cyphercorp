import math
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy import stats

from app.profiling.dates import parse_dates

try:
    from prophet import Prophet  # type: ignore
    PROPHET_AVAILABLE = True
except Exception:
    PROPHET_AVAILABLE = False


def to_pandas_freq(freq: str) -> str:
    """Translate our frequency codes to ones the installed pandas accepts.

    pandas 2.2 renamed month-end "M" to "ME" and hourly "H" to "h", and pandas 3 removed the old names,
    so passing "M" or "H" straight through crashes on a current install.
    """
    modern = {"M": "ME", "H": "h", "Q": "QE", "A": "YE", "Y": "YE"}.get(freq)
    for candidate in (modern, freq):
        if not candidate:
            continue
        try:
            pd.tseries.frequencies.to_offset(candidate)
            return candidate
        except Exception:
            continue
    return freq


def detect_series_frequency(dates: pd.Series) -> str:
    """Infer the temporal frequency of a datetime series."""
    if len(dates) < 3:
        return "D"

    sorted_dates = dates.sort_values().drop_duplicates()
    diffs = sorted_dates.diff().dropna()
    median_diff = diffs.median()

    if isinstance(median_diff, pd.Timedelta):
        secs = median_diff.total_seconds()
        if secs <= 3600:  # <= 1 hour
            return "H"
        elif secs <= 86400 * 3:  # 1 to 3 days -> Daily
            return "D"
        elif secs <= 86400 * 10:  # 7 days -> Weekly
            return "W"
        elif secs <= 86400 * 35:  # 30 days -> Monthly
            return "M"
        else:
            return "D"
    return "D"


def create_time_series_features(df: pd.DataFrame, target_col: str, max_lags: int = 7) -> Tuple[pd.DataFrame, List[str]]:
    """Generate lag, rolling window, and calendar features for machine learning regressors."""
    ts_df = df.copy()
    feature_cols: List[str] = []

    # Time trend index
    ts_df["trend_idx"] = np.arange(len(ts_df))
    feature_cols.append("trend_idx")

    # Calendar features
    dt = ts_df.index
    ts_df["day_of_week"] = dt.dayofweek
    ts_df["month"] = dt.month
    ts_df["quarter"] = dt.quarter
    ts_df["day_of_month"] = dt.day
    ts_df["is_weekend"] = dt.dayofweek.isin([5, 6]).astype(int)
    feature_cols.extend(["day_of_week", "month", "quarter", "day_of_month", "is_weekend"])

    # Fourier terms for periodic seasonality
    ts_df["sin_dow"] = np.sin(2 * np.pi * ts_df["day_of_week"] / 7.0)
    ts_df["cos_dow"] = np.cos(2 * np.pi * ts_df["day_of_week"] / 7.0)
    ts_df["sin_month"] = np.sin(2 * np.pi * ts_df["month"] / 12.0)
    ts_df["cos_month"] = np.cos(2 * np.pi * ts_df["month"] / 12.0)
    feature_cols.extend(["sin_dow", "cos_dow", "sin_month", "cos_month"])

    # Lag features
    actual_lags = min(max_lags, max(1, len(ts_df) // 5))
    for lag in range(1, actual_lags + 1):
        col_name = f"lag_{lag}"
        ts_df[col_name] = ts_df[target_col].shift(lag)
        feature_cols.append(col_name)

    # Rolling window features
    if len(ts_df) >= 7:
        ts_df["rolling_mean_7"] = ts_df[target_col].shift(1).rolling(window=min(7, len(ts_df) // 2), min_periods=1).mean()
        ts_df["rolling_std_7"] = ts_df[target_col].shift(1).rolling(window=min(7, len(ts_df) // 2), min_periods=1).std().fillna(0)
        feature_cols.extend(["rolling_mean_7", "rolling_std_7"])

    return ts_df, feature_cols


def run_sklearn_forecaster(
    series_df: pd.DataFrame,
    target_col: str,
    horizon: int,
    frequency: str,
    model_type: str = "random_forest",
    confidence_level: float = 0.95,
) -> Dict[str, Any]:
    """Execute recursive time-series forecasting using RandomForest or GradientBoosting Regressor."""
    ts_df, feature_cols = create_time_series_features(series_df, target_col)
    clean_ts = ts_df.dropna().copy()

    if len(clean_ts) < 5:
        raise ValueError("Insufficient historical observations to fit time-series regressor.")

    X = clean_ts[feature_cols]
    y = clean_ts[target_col]

    # Holdout validation split for metrics (last 20% or max 30 steps)
    val_size = max(2, min(horizon, int(len(X) * 0.20)))
    if len(X) > val_size + 3:
        X_train, X_val = X.iloc[:-val_size], X.iloc[-val_size:]
        y_train, y_val = y.iloc[:-val_size], y.iloc[-val_size:]
    else:
        X_train, X_val = X, X
        y_train, y_val = y, y

    if model_type == "gradient_boosting":
        model = GradientBoostingRegressor(
            n_estimators=120,
            learning_rate=0.08,
            max_depth=4,
            random_state=42,
        )
    else:
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=8,
            random_state=42,
            n_jobs=-1,
        )

    # Fit model on training slice for validation metrics
    model.fit(X_train, y_train)
    val_preds = model.predict(X_val)

    mae = float(mean_absolute_error(y_val, val_preds))
    rmse = float(np.sqrt(mean_squared_error(y_val, val_preds)))
    # Safe MAPE
    non_zero_mask = y_val != 0
    if non_zero_mask.sum() > 0:
        mape = float(np.mean(np.abs((y_val[non_zero_mask] - val_preds[non_zero_mask]) / y_val[non_zero_mask])) * 100)
    else:
        mape = 0.0
    r2 = float(r2_score(y_val, val_preds)) if len(y_val) > 2 else 0.0

    # Fit final model on full dataset
    model.fit(X, y)
    residuals = y - model.predict(X)
    res_std = float(residuals.std()) if len(residuals) > 1 and residuals.std() > 0 else float(np.std(y) * 0.1)

    z_score = float(stats.norm.ppf((1 + confidence_level) / 2))

    # Multi-step recursive future prediction
    last_date = series_df.index[-1]
    future_dates = pd.date_range(start=last_date, periods=horizon + 1, freq=to_pandas_freq(frequency))[1:]

    # Working buffer of target values to compute future lags
    history_vals = list(series_df[target_col].values)
    future_predictions: List[Dict[str, Any]] = []

    for step_i, f_date in enumerate(future_dates):
        current_trend = len(series_df) + step_i
        dow = f_date.dayofweek
        month = f_date.month
        quarter = f_date.quarter
        dom = f_date.day
        is_wknd = 1 if dow in [5, 6] else 0

        feat_dict: Dict[str, float] = {
            "trend_idx": current_trend,
            "day_of_week": dow,
            "month": month,
            "quarter": quarter,
            "day_of_month": dom,
            "is_weekend": is_wknd,
            "sin_dow": np.sin(2 * np.pi * dow / 7.0),
            "cos_dow": np.cos(2 * np.pi * dow / 7.0),
            "sin_month": np.sin(2 * np.pi * month / 12.0),
            "cos_month": np.cos(2 * np.pi * month / 12.0),
        }

        # Lag features from buffer
        for lag in range(1, 8):
            lag_name = f"lag_{lag}"
            if lag_name in feature_cols:
                feat_dict[lag_name] = history_vals[-lag] if len(history_vals) >= lag else history_vals[0]

        # Rolling features
        if "rolling_mean_7" in feature_cols:
            w_slice = history_vals[-min(7, len(history_vals)):]
            feat_dict["rolling_mean_7"] = float(np.mean(w_slice))
            feat_dict["rolling_std_7"] = float(np.std(w_slice)) if len(w_slice) > 1 else 0.0

        row_df = pd.DataFrame([feat_dict])[feature_cols]
        pred_val = float(model.predict(row_df)[0])
        history_vals.append(pred_val)

        # Uncertainty fan-out growth factor over time
        uncertainty_step = res_std * z_score * math.sqrt(1.0 + (step_i + 1) / max(1, len(clean_ts)))
        lower_b = pred_val - uncertainty_step
        upper_b = pred_val + uncertainty_step

        future_predictions.append({
            "date": f_date.strftime("%Y-%m-%d" if frequency != "H" else "%Y-%m-%d %H:%M:%S"),
            "predicted": round(pred_val, 2),
            "lower_bound": round(lower_b, 2),
            "upper_bound": round(upper_b, 2),
        })

    model_display_name = "Gradient Boosting Regressor" if model_type == "gradient_boosting" else "Random Forest Regressor"

    return {
        "model_name": model_display_name,
        "metrics": {
            "mae": round(mae, 3),
            "rmse": round(rmse, 3),
            "mape": round(mape, 2),
            "r2": round(max(-1.0, r2), 3),
        },
        "forecast_points": future_predictions,
    }


def run_prophet_forecaster(
    series_df: pd.DataFrame,
    target_col: str,
    horizon: int,
    frequency: str,
    confidence_level: float = 0.95,
) -> Dict[str, Any]:
    """Execute time-series forecasting using Facebook Prophet."""
    if not PROPHET_AVAILABLE:
        raise RuntimeError("Prophet library is not installed or available.")

    prophet_df = pd.DataFrame({
        "ds": series_df.index,
        "y": series_df[target_col].values,
    }).dropna()

    if len(prophet_df) < 5:
        raise ValueError("Insufficient historical observations for Prophet.")

    # Fit Prophet
    model = Prophet(
        interval_width=confidence_level,
        yearly_seasonality="auto",
        weekly_seasonality="auto",
        daily_seasonality=True if frequency == "H" else False,
    )
    model.fit(prophet_df)

    # In-sample validation metrics (last 20% or max horizon)
    val_size = max(2, min(horizon, int(len(prophet_df) * 0.20)))
    train_slice = prophet_df.iloc[:-val_size] if len(prophet_df) > val_size + 3 else prophet_df
    val_slice = prophet_df.iloc[-val_size:] if len(prophet_df) > val_size + 3 else prophet_df

    val_model = Prophet(interval_width=confidence_level)
    val_model.fit(train_slice)
    val_future = val_model.make_future_dataframe(periods=len(val_slice), freq=to_pandas_freq(frequency))
    val_forecast = val_model.predict(val_future)
    val_preds = val_forecast.iloc[-len(val_slice):]["yhat"].values

    mae = float(mean_absolute_error(val_slice["y"], val_preds))
    rmse = float(np.sqrt(mean_squared_error(val_slice["y"], val_preds)))
    non_zero = val_slice["y"] != 0
    mape = float(np.mean(np.abs((val_slice["y"][non_zero] - val_preds[non_zero]) / val_slice["y"][non_zero])) * 100) if non_zero.sum() > 0 else 0.0
    r2 = float(r2_score(val_slice["y"], val_preds)) if len(val_slice) > 2 else 0.0

    # Full forecast
    future = model.make_future_dataframe(periods=horizon, freq=to_pandas_freq(frequency))
    forecast = model.predict(future)

    future_rows = forecast.iloc[-horizon:]
    future_predictions: List[Dict[str, Any]] = []

    for _, row in future_rows.iterrows():
        d_val = pd.to_datetime(row["ds"])
        future_predictions.append({
            "date": d_val.strftime("%Y-%m-%d" if frequency != "H" else "%Y-%m-%d %H:%M:%S"),
            "predicted": round(float(row["yhat"]), 2),
            "lower_bound": round(float(row["yhat_lower"]), 2),
            "upper_bound": round(float(row["yhat_upper"]), 2),
        })

    return {
        "model_name": "Prophet",
        "metrics": {
            "mae": round(mae, 3),
            "rmse": round(rmse, 3),
            "mape": round(mape, 2),
            "r2": round(max(-1.0, r2), 3),
        },
        "forecast_points": future_predictions,
    }


PERIOD_NAMES = {"D": "day", "W": "week", "MS": "month", "H": "hour"}


def _rollup_complete_periods(series: pd.Series, rule: str, agg: str) -> pd.Series:
    """Roll a dated series up to weeks ("W") or months ("MS"), dropping partial first/last periods.

    A partial period (for example only 3 days of the last week) would look like a sudden drop
    in a sum, so it is excluded when it is clearly incomplete.
    """
    res = series.resample(rule).agg(agg)
    if len(res) < 3:
        return res
    first_date, last_date = series.index.min(), series.index.max()
    if rule == "W":  # weeks end on Sunday; the label is the week's last day
        start = res.index[0] - pd.Timedelta(days=6)
        end = res.index[-1]
        tol = pd.Timedelta(days=2)
    else:  # "MS": the label is the first day of the month
        start = res.index[0]
        end = res.index[-1] + pd.offsets.MonthEnd(0)
        tol = pd.Timedelta(days=3)
    keep_first = first_date <= start + tol
    keep_last = last_date.normalize() >= end.normalize() - tol
    res = res.iloc[(0 if keep_first else 1) : (len(res) if keep_last else -1)]
    if agg == "mean":
        res = res.interpolate(limit_direction="both")
    return res


MIN_PERIODS_FOR_CONFIDENCE = 20
Z_80 = 1.2816  # an 80% "likely range"


def _reliability(metrics: Dict[str, Any], history_periods: int, period: str) -> Dict[str, Any]:
    """Translate the hold-out error into a label a non-technical user can act on."""
    mape = metrics.get("mape")
    if history_periods < MIN_PERIODS_FOR_CONFIDENCE:
        # A hold-out of a couple of points says almost nothing, so never claim Good/Fair.
        return {
            "label": "Rough guide",
            "mape": mape or None,
            "note": f"There are only {history_periods} {period}s of history, so treat this as a rough direction.",
        }
    if not mape:  # 0.0 means it could not be measured (all-zero actuals)
        return {"label": "Unknown", "mape": None, "note": "Not enough history to measure how reliable this is."}
    if mape < 15:
        return {"label": "Good", "mape": mape, "note": "Past predictions on held-back data were usually close."}
    if mape < 30:
        return {"label": "Fair", "mape": mape, "note": "Treat this as a sensible estimate, not an exact number."}
    return {"label": "Rough guide", "mape": mape, "note": "Your numbers swing a lot, so use this as a rough direction only."}


class ForecastingEngine:
    """Orchestrates time-series forecasting across Prophet, Random Forest, and Gradient Boosting."""

    @classmethod
    def forecast(
        cls,
        df: pd.DataFrame,
        target_column: str,
        date_column: str,
        forecast_horizon: int = 30,
        frequency: str = "auto",
        model_type: str = "auto",  # prophet, random_forest, gradient_boosting, auto
        confidence_interval: float = 0.95,
        aggregation: str = "mean",  # "sum" for amounts you add up (revenue), "mean" for rates/prices
        resample: Optional[str] = None,  # None | "W" (weekly) | "MS" (monthly) roll-up before forecasting
    ) -> Dict[str, Any]:
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' does not exist in dataset.")
        if date_column not in df.columns:
            raise ValueError(f"Date column '{date_column}' does not exist in dataset.")

        # 1. Clean and prepare time-series DataFrame
        ts_data = df[[date_column, target_column]].copy()
        blank_dates = int(ts_data[date_column].isna().sum())
        ts_data[date_column] = parse_dates(ts_data[date_column])
        unreadable_dates = int(ts_data[date_column].isna().sum()) - blank_dates  # had text, but not a readable date
        ts_data[target_column] = pd.to_numeric(ts_data[target_column], errors="coerce")
        ts_data = ts_data.dropna().sort_values(by=date_column)

        if len(ts_data) < 5:
            raise ValueError("Dataset must contain at least 5 valid time-series observations.")

        # 2. Inferred frequency if auto
        inferred_freq = detect_series_frequency(ts_data[date_column]) if frequency == "auto" else frequency

        # Aggregate duplicate timestamps (sum for amounts such as revenue, mean otherwise)
        agg_mode = "sum" if str(aggregation).lower() == "sum" else "mean"
        ts_data = ts_data.groupby(date_column)[target_column].agg(agg_mode).reset_index()
        ts_data = ts_data.set_index(date_column)

        if resample in ("W", "MS"):
            rolled = _rollup_complete_periods(ts_data[target_column], resample, agg_mode)
            if len(rolled) < 5:
                raise ValueError(
                    "There are not enough weeks or months of history to forecast. Try a shorter time step or add more data."
                )
            ts_data = rolled.to_frame(target_column)
            ts_data.index.name = date_column
            inferred_freq = resample

        # 3. Model execution
        selected_model = model_type.lower().strip()
        forecast_result: Optional[Dict[str, Any]] = None

        if selected_model == "prophet":
            if PROPHET_AVAILABLE:
                try:
                    forecast_result = run_prophet_forecaster(ts_data, target_column, forecast_horizon, inferred_freq, confidence_interval)
                except Exception as e:
                    # Fallback to Random Forest
                    forecast_result = run_sklearn_forecaster(ts_data, target_column, forecast_horizon, inferred_freq, "random_forest", confidence_interval)
                    forecast_result["model_name"] += " (Prophet fallback)"
            else:
                forecast_result = run_sklearn_forecaster(ts_data, target_column, forecast_horizon, inferred_freq, "random_forest", confidence_interval)
                forecast_result["model_name"] += " (Prophet unavailable)"

        elif selected_model in ["random_forest", "rf"]:
            forecast_result = run_sklearn_forecaster(ts_data, target_column, forecast_horizon, inferred_freq, "random_forest", confidence_interval)

        elif selected_model in ["gradient_boosting", "gbr"]:
            forecast_result = run_sklearn_forecaster(ts_data, target_column, forecast_horizon, inferred_freq, "gradient_boosting", confidence_interval)

        else:  # AUTO selection: Evaluate candidate models and choose best RMSE
            candidates: List[Dict[str, Any]] = []

            # 1. Random Forest
            try:
                rf_res = run_sklearn_forecaster(ts_data, target_column, forecast_horizon, inferred_freq, "random_forest", confidence_interval)
                candidates.append(rf_res)
            except Exception:
                pass

            # 2. Gradient Boosting
            try:
                gb_res = run_sklearn_forecaster(ts_data, target_column, forecast_horizon, inferred_freq, "gradient_boosting", confidence_interval)
                candidates.append(gb_res)
            except Exception:
                pass

            # 3. Prophet (if available)
            if PROPHET_AVAILABLE:
                try:
                    p_res = run_prophet_forecaster(ts_data, target_column, forecast_horizon, inferred_freq, confidence_interval)
                    candidates.append(p_res)
                except Exception:
                    pass

            if not candidates:
                raise RuntimeError("Failed to generate forecast with any time-series model.")

            # Pick model with lowest RMSE
            candidates.sort(key=lambda x: x["metrics"]["rmse"])
            forecast_result = candidates[0]
            forecast_result["model_name"] = f"{forecast_result['model_name']} (Auto-Selected Best)"

        # 4. Format historical points
        historical_points = []
        for dt_idx, val in ts_data[target_column].items():
            dt_str = dt_idx.strftime("%Y-%m-%d" if inferred_freq != "H" else "%Y-%m-%d %H:%M:%S")
            historical_points.append({
                "date": dt_str,
                "value": round(float(val), 2),
            })

        # Calculate trend insights
        forecast_pts = forecast_result["forecast_points"]
        last_hist_val = historical_points[-1]["value"]
        mean_forecast_val = np.mean([p["predicted"] for p in forecast_pts])
        change_pct = round(((mean_forecast_val - last_hist_val) / abs(last_hist_val)) * 100, 1) if last_hist_val != 0 else 0.0
        
        peak_point = max(forecast_pts, key=lambda p: p["predicted"])
        low_point = min(forecast_pts, key=lambda p: p["predicted"])

        insights = {
            "trend_direction": "Upward" if change_pct > 2 else ("Downward" if change_pct < -2 else "Stable"),
            "growth_percentage": change_pct,
            "peak_forecast": peak_point,
            "lowest_forecast": low_point,
            "historical_mean": round(float(ts_data[target_column].mean()), 2),
            "forecast_mean": round(float(mean_forecast_val), 2),
        }

        # Combined timeline for direct charting
        combined_series = []
        for h in historical_points:
            combined_series.append({
                "date": h["date"],
                "actual": h["value"],
                "predicted": None,
                "lower_bound": None,
                "upper_bound": None,
                "is_forecast": False,
            })
        for f in forecast_pts:
            combined_series.append({
                "date": f["date"],
                "actual": None,
                "predicted": f["predicted"],
                "lower_bound": f["lower_bound"],
                "upper_bound": f["upper_bound"],
                "is_forecast": True,
            })

        # Plain-language comparison: the next N periods versus the last N periods
        window = max(1, min(forecast_horizon, len(historical_points) // 2))
        reduce = np.sum if agg_mode == "sum" else np.mean
        recent_value = float(reduce([h["value"] for h in historical_points[-window:]]))
        forecast_value = float(reduce([p["predicted"] for p in forecast_pts[:window]]))
        window_change = (
            round((forecast_value - recent_value) / abs(recent_value) * 100, 1) if recent_value else 0.0
        )
        # "Likely range": tree models fit the past almost perfectly, so their own band is far too
        # narrow. Use the error measured on held-back data instead (never narrower than the model's).
        rmse = float(forecast_result["metrics"].get("rmse") or 0.0)
        non_negative = all(h["value"] >= 0 for h in historical_points)
        floor = (lambda v: max(0.0, v)) if non_negative else (lambda v: v)
        for p in forecast_pts:
            half = max((p["upper_bound"] - p["lower_bound"]) / 2.0, Z_80 * rmse)
            p["likely_low"] = round(floor(p["predicted"] - half), 2)
            p["likely_high"] = round(p["predicted"] + half, 2)
        span = math.sqrt(window)
        window_half = Z_80 * rmse * (span if agg_mode == "sum" else 1.0 / span)
        period_name = PERIOD_NAMES.get(inferred_freq, "period")
        summary = {
            "aggregation": agg_mode,
            "period": period_name,
            "periods": window,
            "recent_value": round(recent_value, 2),
            "forecast_value": round(forecast_value, 2),
            "forecast_low": round(floor(forecast_value - window_half), 2),
            "forecast_high": round(forecast_value + window_half, 2),
            "change_pct": window_change,
            "direction": "up" if window_change > 2 else ("down" if window_change < -2 else "flat"),
            "history_periods": len(historical_points),
            "reliability": _reliability(forecast_result["metrics"], len(historical_points), period_name),
        }

        return {
            "target_column": target_column,
            "date_column": date_column,
            "summary": summary,
            "unreadable_date_rows": max(0, unreadable_dates),
            "frequency": inferred_freq,
            "forecast_horizon": forecast_horizon,
            "model_used": forecast_result["model_name"],
            "metrics": forecast_result["metrics"],
            "insights": insights,
            "historical_points": historical_points,
            "forecast_points": forecast_pts,
            "combined_series": combined_series,
        }


def run_gradient_boosted_backtest(
    series_df: pd.DataFrame,
    target_col: str,
    horizon: int = 5,
    n_splits: int = 3,
) -> Dict[str, Any]:
    """
    Perform rolling TimeSeriesSplit backtesting using GradientBoostingRegressor.
    Evaluates rolling historical horizon error metrics across temporal folds.
    """
    from sklearn.model_selection import TimeSeriesSplit

    ts_df, feature_cols = create_time_series_features(series_df, target_col)
    clean_ts = ts_df.dropna().copy()

    X = clean_ts[feature_cols]
    y = clean_ts[target_col]

    if len(X) < 10:
        return {"status": "skipped", "reason": "Insufficient observations for backtesting"}

    test_size = max(2, min(horizon, len(X) // 4))
    n_splits = max(2, min(n_splits, (len(X) - test_size) // test_size))

    try:
        tss = TimeSeriesSplit(n_splits=n_splits, test_size=test_size)
        fold_metrics = []

        for fold_idx, (train_idx, val_idx) in enumerate(tss.split(X)):
            X_tr, X_va = X.iloc[train_idx], X.iloc[val_idx]
            y_tr, y_va = y.iloc[train_idx], y.iloc[val_idx]

            gbr = GradientBoostingRegressor(n_estimators=80, learning_rate=0.08, max_depth=4, random_state=42)
            gbr.fit(X_tr, y_tr)
            preds = gbr.predict(X_va)

            mae = float(mean_absolute_error(y_va, preds))
            rmse = float(np.sqrt(mean_squared_error(y_va, preds)))
            fold_metrics.append({"fold": fold_idx + 1, "mae": round(mae, 4), "rmse": round(rmse, 4)})

        avg_mae = float(np.mean([f["mae"] for f in fold_metrics]))
        avg_rmse = float(np.mean([f["rmse"] for f in fold_metrics]))

        return {
            "status": "completed",
            "model_name": "Gradient Boosting Regressor Backtest",
            "n_folds": len(fold_metrics),
            "mean_mae": round(avg_mae, 4),
            "mean_rmse": round(avg_rmse, 4),
            "fold_details": fold_metrics,
        }
    except Exception as exc:
        return {"status": "failed", "reason": str(exc)}

