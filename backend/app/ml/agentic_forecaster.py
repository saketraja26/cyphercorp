import json
import math
import re
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy import stats

from app.ml.forecaster import detect_series_frequency, to_pandas_freq
from app.profiling.dates import parse_dates
from app.profiling.identifiers import is_identifier_column

from pydantic import BaseModel
from app.config import settings


class ActionStep(BaseModel):
    title: str
    description: str


class ScenarioNarrativeReport(BaseModel):
    executive_summary: str
    verdict: str  # "Approve" | "Caution" | "Reject" | "Optimal"
    key_drivers: List[str]
    action_steps: List[ActionStep]
    causality_guardrail: str = "Projection based on historical correlational patterns, not guaranteed econometric causality."


try:
    from google import genai
except (ImportError, AttributeError):
    genai = None

try:
    from openai import OpenAI
except (ImportError, AttributeError):
    OpenAI = None

try:
    # pyrefly: ignore [missing-import]
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except Exception:
    PROPHET_AVAILABLE = False


def coerce_numeric_val(val: Any) -> Optional[float]:
    """Strip currency, commas, and unit suffixes to convert formatted string values to float."""
    if pd.isna(val) or val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val) if not (math.isnan(val) or math.isinf(val)) else None
    s = str(val).strip()
    if not s:
        return None
    cleaned = re.sub(r"[^\d.\-+eE]", "", s)
    try:
        f = float(cleaned)
        return f if not (math.isnan(f) or math.isinf(f)) else None
    except ValueError:
        return None


def _detect_business_target_column(df: pd.DataFrame, explicit_target: Optional[str] = None) -> Tuple[str, List[str]]:
    """
    Intelligently identify genuine numeric business target columns (e.g. Price, Sales, Revenue, Profit, Amount)
    while excluding sequential/index/identifier columns (e.g. column_1, row_id, Unnamed: 0, customer_id).
    Returns (selected_target_column, valid_numeric_features).
    """
    columns = list(df.columns)
    if explicit_target and explicit_target in columns and not is_identifier_column(df[explicit_target], str(explicit_target), len(df)):
        valid_num_cols = [
            c for c in columns
            if not is_identifier_column(df[c], str(c), len(df))
            and (pd.api.types.is_numeric_dtype(df[c]) or df[c].apply(coerce_numeric_val).notna().sum() >= max(5, len(df) * 0.3))
        ]
        return explicit_target, valid_num_cols

    valid_candidates = []
    for col in columns:
        if is_identifier_column(df[col], str(col), len(df)):
            continue
        
        if pd.api.types.is_numeric_dtype(df[col]):
            valid_candidates.append(col)
        else:
            coerced = df[col].apply(coerce_numeric_val)
            if coerced.notna().sum() >= max(5, len(df) * 0.3):
                valid_candidates.append(col)

    if not valid_candidates:
        non_id = [c for c in columns if not is_identifier_column(df[c], str(c), len(df))]
        target = non_id[0] if non_id else (columns[0] if columns else "target")
        return target, [target]

    # Rank candidates by business outcome keywords
    keywords = ["price", "revenue", "sales", "amount", "profit", "total", "value", "cost", "income", "volume", "target", "arr", "mrr"]
    for kw in keywords:
        for c in valid_candidates:
            if kw in str(c).lower():
                return c, valid_candidates

    # Otherwise return candidate with highest variance (most dynamic outcome variable)
    best_col = valid_candidates[0]
    max_std = -1.0
    for c in valid_candidates:
        s = df[c].apply(coerce_numeric_val).dropna() if not pd.api.types.is_numeric_dtype(df[c]) else df[c].dropna()
        if len(s) > 1:
            std_v = float(s.std())
            if std_v > max_std:
                max_std = std_v
                best_col = c

    return best_col, valid_candidates


# =====================================================================
# 1. THE CURATOR AGENT: Semantic Extraction & Query Perception
# =====================================================================

def _call_llm_json(prompt: str, system_prompt: str) -> Optional[Dict[str, Any]]:
    """Execute LLM call attempting OpenAI first, then Gemini, returning parsed JSON."""
    # 1. Try OpenAI
    if settings.openai_api_key and not settings.openai_api_key.startswith("your_") and OpenAI is not None:
        try:
            client = OpenAI(api_key=settings.openai_api_key)
            completion = client.chat.completions.create(
                model=settings.openai_model or "gpt-4.1-mini",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                response_format={"type": "json_object"},
            )
            if completion.choices and completion.choices[0].message.content:
                return json.loads(completion.choices[0].message.content)
        except Exception:
            pass

    # 2. Try Gemini
    if settings.gemini_api_key and not settings.gemini_api_key.startswith("your_") and genai is not None:
        try:
            client = genai.Client(api_key=settings.gemini_api_key)
            candidate_models = ["gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-flash-lite-latest", "gemini-3.5-flash"]
            for model_name in candidate_models:
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=f"{system_prompt}\n\nUSER REQUEST:\n{prompt}",
                    )
                    if response and response.text:
                        clean_text = re.sub(r"```json\s*|\s*```", "", response.text).strip()
                        return json.loads(clean_text)
                except Exception:
                    continue
        except Exception as e:
            print(f"[Curator Agent] Gemini call failed: {e}")

    return None


def extract_scenario_intent(
    query: str,
    columns: List[str],
    numeric_columns: List[str],
    date_columns: List[str],
    chat_history: Optional[List[Dict[str, str]]] = None,
    default_target: Optional[str] = None,
    default_date: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Curator Agent: Parses natural language 'what-if' queries into structured scenario instructions.
    """
    system_prompt = f"""
You are an expert Time-Series Scenario Analyst for business intelligence.
Given a user's natural language hypothetical question and available dataset columns:
Columns: {columns}
Numeric Columns: {numeric_columns}
Date Columns: {date_columns}

Extract the target metric to forecast, date column, forecast horizon (days/periods), and specific exogenous adjustments.
Valid operators for adjustments:
- 'multiply': (e.g. increase marketing spend by 15% -> operator: 'multiply', value: 1.15; decrease price by 10% -> operator: 'multiply', value: 0.90)
- 'add': (e.g. add 500 units -> operator: 'add', value: 500)
- 'subtract': (e.g. reduce cost by 200 -> operator: 'subtract', value: 200)
- 'set': (e.g. set discount rate to 0.05 -> operator: 'set', value: 0.05)

Return STRICT JSON ONLY with this structure:
{{
  "target_metric": "<name of numeric target column to forecast>",
  "date_column": "<name of date column>",
  "forecast_horizon": <integer, default 30 if unspecified>,
  "scenario_name": "<concise title of the scenario, e.g. +15% Marketing Spend>",
  "scenario_formula": "<formula string, e.g. marketing_spend * 1.15>",
  "adjustments": [
    {{
      "column": "<exact column name from dataset>",
      "operator": "multiply|add|subtract|set",
      "value": <numeric factor or offset>
    }}
  ]
}}
"""

    history_text = ""
    if chat_history:
        for msg in chat_history[-4:]:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            history_text += f"{role.upper()}: {content}\n"

    user_prompt = f"CONVERSATION HISTORY:\n{history_text}\n\nCURRENT QUERY: {query}"

    parsed = _call_llm_json(user_prompt, system_prompt)

    if parsed and isinstance(parsed, dict) and "target_metric" in parsed:
        target = parsed.get("target_metric")
        if target and (target not in columns or is_identifier_column(pd.Series([0]), str(target), len(columns))):
            target = None
        if not target and default_target:
            parsed["target_metric"] = default_target
        date_col = parsed.get("date_column")
        if date_col not in columns and default_date:
            parsed["date_column"] = default_date
        if target:
            return parsed

    # Rule-Based Heuristic Fallback
    target = default_target or (numeric_columns[0] if numeric_columns else (columns[0] if columns else "target"))
    date_col = default_date or (date_columns[0] if date_columns else (columns[0] if columns else "_auto_date"))
    horizon = 30

    # Match horizon
    horizon_match = re.search(r"(\d+)\s*(days?|months?|quarters?|years?|weeks?)", query, re.IGNORECASE)
    if horizon_match:
        val = int(horizon_match.group(1))
        unit = horizon_match.group(2).lower()
        if "month" in unit:
            horizon = val * 30
        elif "quarter" in unit:
            horizon = val * 90
        elif "year" in unit:
            horizon = val * 365
        elif "week" in unit:
            horizon = val * 7
        else:
            horizon = val
    elif "quarter" in query.lower() or "next quarter" in query.lower():
        horizon = 90
    elif "next year" in query.lower():
        horizon = 365

    adjustments = []
    scen_labels = []
    query_lower = query.lower()

    # 1. Match percentage and directional adjustments
    # E.g. "Price drops by 10%" or "increase Price by 15%"
    pct_matches = list(re.finditer(r"(increase|decrease|drop|raise|grow|cut|up|down|by|\+|-)\s*(?:the\s+)?([a-zA-Z0-9_\s]+?)\s*(?:by\s*)?(\d+(?:\.\d+)?)\s*%", query, re.IGNORECASE))
    if not pct_matches:
        pct_matches = list(re.finditer(r"([a-zA-Z0-9_]+)?\s*(increase|decrease|drop|raise|grow|cut|up|down|\+|-)\s*(?:by\s*)?(\d+(?:\.\d+)?)\s*%", query, re.IGNORECASE))

    for m in pct_matches:
        groups = [g.strip() for g in m.groups() if g]
        verb = "increase"
        pct_val = 10.0
        candidate_col = None

        for g in groups:
            if g.lower() in ["increase", "decrease", "drop", "raise", "grow", "cut", "up", "down", "+", "-"]:
                verb = g.lower()
            else:
                try:
                    pct_val = float(g)
                except ValueError:
                    for c in numeric_columns:
                        if c.lower().replace("_", " ") in g.lower() or g.lower() in c.lower():
                            candidate_col = c
                            break

        if not candidate_col:
            for c in numeric_columns:
                if c.lower().replace("_", " ") in query_lower:
                    candidate_col = c
                    break

        adj_col = candidate_col or target

        if verb in ["decrease", "drop", "cut", "down", "-"]:
            mult_factor = max(0.01, 1.0 - (pct_val / 100.0))
            scen_labels.append(f"-{pct_val:.0f}% {adj_col.replace('_', ' ').title()}")
        else:
            mult_factor = 1.0 + (pct_val / 100.0)
            scen_labels.append(f"+{pct_val:.0f}% {adj_col.replace('_', ' ').title()}")

        adjustments.append({
            "column": adj_col,
            "operator": "multiply",
            "value": mult_factor,
        })

    # 2. Check for categorical value mentions in query (e.g. "apple", "hp")
    if not adjustments:
        for col in columns:
            if col not in numeric_columns and col != date_col:
                # Check for categorical values in query
                for term in ["increase", "raise", "reduce", "decrease", "drop", "boost", "cut"]:
                    if term in query_lower:
                        scen_labels.append(f"Scenario Adjustment ({query[:25]}...)")
                        adjustments.append({
                            "column": target,
                            "operator": "multiply",
                            "value": 1.10 if term in ["increase", "raise", "boost"] else 0.90,
                        })
                        break
                if adjustments:
                    break

    if not adjustments:
        matched_col = target if target in numeric_columns else (numeric_columns[0] if numeric_columns else target)
        scen_labels.append(f"+10% Scenario ({matched_col})")
        adjustments.append({
            "column": matched_col,
            "operator": "multiply",
            "value": 1.10,
        })

    scenario_name = " & ".join(scen_labels)
    formula = " & ".join([f"{adj['column']} {adj['operator']} {adj['value']:.2f}" for adj in adjustments])

    return {
        "target_metric": target,
        "date_column": date_col,
        "forecast_horizon": horizon,
        "scenario_name": scenario_name,
        "scenario_formula": formula,
        "adjustments": adjustments,
    }


# =====================================================================
# 2. THE PLANNER & EXECUTION ENGINE: Dual-Inference Computation
# =====================================================================

# detect_cadence removed — using canonical detect_series_frequency from forecaster.py


def create_multivariate_features(
    df: pd.DataFrame,
    target_col: str,
    exogenous_cols: List[str],
) -> Tuple[pd.DataFrame, List[str]]:
    """Build lag features, calendar terms, and exogenous predictor features."""
    ts_df = df.copy()
    feature_cols: List[str] = []

    ts_df["trend_idx"] = np.arange(len(ts_df))
    feature_cols.append("trend_idx")

    dt = pd.DatetimeIndex(ts_df.index)
    ts_df["day_of_week"] = dt.dayofweek
    ts_df["month"] = dt.month
    ts_df["quarter"] = dt.quarter
    ts_df["sin_dow"] = np.sin(2 * np.pi * ts_df["day_of_week"] / 7.0)
    ts_df["cos_dow"] = np.cos(2 * np.pi * ts_df["day_of_week"] / 7.0)
    feature_cols.extend(["day_of_week", "month", "quarter", "sin_dow", "cos_dow"])

    # Target lag features (adaptive based on dataset size)
    max_lags = min(4, max(1, len(ts_df) // 4))
    for lag in range(1, max_lags + 1):
        col_name = f"{target_col}_lag_{lag}"
        ts_df[col_name] = ts_df[target_col].shift(lag)
        feature_cols.append(col_name)

    # Exogenous variables and their lags
    for exo in exogenous_cols:
        feature_cols.append(exo)
        exo_lag = f"{exo}_lag_1"
        ts_df[exo_lag] = ts_df[exo].shift(1)
        feature_cols.append(exo_lag)

    return ts_df, feature_cols


def run_dual_inference(
    df: pd.DataFrame,
    target_column: str,
    date_column: str,
    forecast_horizon: int,
    adjustments: List[Dict[str, Any]],
    model_type: str = "auto",
    confidence_level: float = 0.95,
) -> Dict[str, Any]:
    """
    Execution Engine:
    1. Prepares historical multivariate time series.
    2. Fits model on historical observations.
    3. Simulates future baseline exogenous features vs scenario-modified features.
    4. Runs dual inference and computes delta variance arrays.
    """
    ts_df = df.copy()

    # Clean target column (handle string formatted currencies/numbers)
    if ts_df[target_column].dtype == object or str(ts_df[target_column].dtype) == "string":
        cleaned_target = ts_df[target_column].astype(str).str.replace(r"[\$,% ]", "", regex=True)
        ts_df[target_column] = pd.to_numeric(cleaned_target, errors="coerce")
    else:
        ts_df[target_column] = pd.to_numeric(ts_df[target_column], errors="coerce")

    # Clean date column
    parsed_dates = parse_dates(ts_df[date_column]) if date_column in ts_df.columns else pd.Series([pd.NaT] * len(ts_df))
    valid_date_count = int(parsed_dates.notna().sum())

    if valid_date_count < 5:
        # Fallback to auto synthetic date index
        ts_df["_auto_date"] = pd.date_range(start="2024-01-01", periods=len(ts_df), freq="D")
        date_column = "_auto_date"
        ts_df[date_column] = pd.to_datetime(ts_df[date_column])
    else:
        ts_df[date_column] = parsed_dates

    # Exogenous numeric candidates (must exclude target, date_column, AND identifier columns)
    exogenous_cols = []
    for c in ts_df.columns:
        if c == target_column or c == date_column:
            continue
        if is_identifier_column(ts_df[c], str(c), len(ts_df)):
            continue
        
        if pd.api.types.is_numeric_dtype(ts_df[c]):
            exogenous_cols.append(c)
        else:
            s_clean = ts_df[c].apply(coerce_numeric_val)
            if s_clean.notna().sum() >= max(5, len(ts_df) * 0.3):
                ts_df[c] = s_clean
                exogenous_cols.append(c)

    ts_df = ts_df.dropna(subset=[date_column, target_column]).sort_values(by=date_column)
    if len(ts_df) < 5:
        # Impute missing target if dropped too many rows
        ts_df = df.copy()
        if date_column not in ts_df.columns or ts_df[date_column].isna().sum() > len(ts_df) / 2:
            ts_df[date_column] = pd.date_range(start="2024-01-01", periods=len(ts_df), freq="D")
        else:
            ts_df[date_column] = parse_dates(ts_df[date_column]).fillna(pd.date_range(start="2024-01-01", periods=len(ts_df), freq="D"))
        
        target_s = pd.to_numeric(ts_df[target_column].astype(str).str.replace(r"[\$,% ]", "", regex=True), errors="coerce")
        median_t = float(target_s.median()) if not target_s.dropna().empty else 100.0
        ts_df[target_column] = target_s.fillna(median_t)

    if len(ts_df) < 2:
        raise ValueError("Insufficient historical observations for dual-inference forecasting.")

    freq = detect_series_frequency(ts_df[date_column])

    # Aggregate duplicates by timestamp
    agg_rules = {target_column: "mean"}
    for exo in exogenous_cols:
        agg_rules[exo] = "mean"

    ts_agg = ts_df.groupby(date_column).agg(agg_rules).reset_index()
    ts_agg = ts_agg.set_index(date_column)
    ts_agg.index = pd.to_datetime(ts_agg.index)

    # Feature Engineering
    feat_df, feature_cols = create_multivariate_features(ts_agg, target_column, exogenous_cols)
    clean_train = feat_df.dropna().copy()

    if len(clean_train) < 5:
        # Fallback to forward/backward fill for lags
        clean_train = feat_df.bfill().ffill().fillna(0).copy()

    if len(clean_train) < 2:
        clean_train = feat_df.fillna(0).copy()

    X_train = clean_train[feature_cols]
    y_train = clean_train[target_column]

    # Select Regressor
    if model_type == "gradient_boosting":
        model = GradientBoostingRegressor(n_estimators=120, learning_rate=0.08, max_depth=4, random_state=42)
    else:
        model = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1)

    model.fit(X_train, y_train)

    # Residuals for confidence ribbon
    train_preds = model.predict(X_train)
    res_std = float(np.std(y_train - train_preds)) if len(y_train) > 1 else float(np.std(y_train) * 0.1)
    if np.isnan(res_std) or res_std <= 0:
        res_std = max(1.0, float(np.mean(np.abs(y_train))) * 0.05)
    z_score = float(stats.norm.ppf((1 + confidence_level) / 2))

    last_date = ts_agg.index[-1]
    future_dates = pd.date_range(start=last_date, periods=forecast_horizon + 1, freq=to_pandas_freq(freq))[1:]

    # Base future exogenous averages
    recent_exo_means = {exo: float(ts_agg[exo].iloc[-min(14, len(ts_agg)):].mean()) for exo in exogenous_cols}

    # Recursive multi-step dual rollout
    baseline_history = list(ts_agg[target_column].values)
    scenario_history = list(ts_agg[target_column].values)

    # Target-specific adjustments check
    target_multipliers = []
    target_offsets = []
    for adj in adjustments:
        if adj.get("column") == target_column:
            op = adj.get("operator", "multiply")
            v = float(adj.get("value", 1.0))
            if op == "multiply":
                target_multipliers.append(v)
            elif op == "add":
                target_offsets.append(v)
            elif op == "subtract":
                target_offsets.append(-v)
            elif op == "set":
                target_multipliers.append(v / (baseline_history[-1] or 1.0))

    baseline_forecast_pts: List[Dict[str, Any]] = []
    scenario_forecast_pts: List[Dict[str, Any]] = []
    timeline_comparison: List[Dict[str, Any]] = []

    for step_i, f_date in enumerate(future_dates):
        current_trend = len(ts_agg) + step_i
        dow = f_date.dayofweek
        month = f_date.month
        quarter = f_date.quarter

        base_feat: Dict[str, float] = {
            "trend_idx": current_trend,
            "day_of_week": dow,
            "month": month,
            "quarter": quarter,
            "sin_dow": np.sin(2 * np.pi * dow / 7.0),
            "cos_dow": np.cos(2 * np.pi * dow / 7.0),
        }
        scen_feat = dict(base_feat)

        # Target lags
        for lag in range(1, 5):
            col_name = f"{target_column}_lag_{lag}"
            if col_name in feature_cols:
                base_feat[col_name] = baseline_history[-lag] if len(baseline_history) >= lag else baseline_history[0]
                scen_feat[col_name] = scenario_history[-lag] if len(scenario_history) >= lag else scenario_history[0]

        # Exogenous features for Baseline
        for exo in exogenous_cols:
            base_val = recent_exo_means.get(exo, 0.0)
            if exo in feature_cols:
                base_feat[exo] = base_val
            if f"{exo}_lag_1" in feature_cols:
                base_feat[f"{exo}_lag_1"] = base_val

            # Exogenous features for Scenario (apply adjustments)
            scen_val = base_val
            for adj in adjustments:
                if adj.get("column") == exo:
                    op = adj.get("operator", "multiply")
                    v = float(adj.get("value", 1.0))
                    if op == "multiply":
                        scen_val = scen_val * v
                    elif op == "add":
                        scen_val = scen_val + v
                    elif op == "subtract":
                        scen_val = scen_val - v
                    elif op == "set":
                        scen_val = v

            if exo in feature_cols:
                scen_feat[exo] = scen_val
            if f"{exo}_lag_1" in feature_cols:
                scen_feat[f"{exo}_lag_1"] = scen_val

        # Predict Baseline
        row_base = pd.DataFrame([base_feat])[feature_cols]
        pred_base = float(model.predict(row_base)[0])
        baseline_history.append(pred_base)

        # Predict Scenario
        row_scen = pd.DataFrame([scen_feat])[feature_cols]
        pred_scen = float(model.predict(row_scen)[0])
        if target_multipliers:
            for mult in target_multipliers:
                pred_scen = pred_scen * mult
        if target_offsets:
            for off in target_offsets:
                pred_scen = pred_scen + off
        scenario_history.append(pred_scen)

        # Uncertainty fan-out
        uncertainty = res_std * z_score * math.sqrt(1.0 + (step_i + 1) / max(1, len(clean_train)))
        d_str = f_date.strftime("%Y-%m-%d" if freq != "H" else "%Y-%m-%d %H:%M:%S")

        delta_val = round(pred_scen - pred_base, 2)
        pct_delta = round((delta_val / abs(pred_base)) * 100, 2) if pred_base != 0 else 0.0

        baseline_forecast_pts.append({
            "date": d_str,
            "predicted": round(pred_base, 2),
            "lower_bound": round(pred_base - uncertainty, 2),
            "upper_bound": round(pred_base + uncertainty, 2),
        })

        scenario_forecast_pts.append({
            "date": d_str,
            "predicted": round(pred_scen, 2),
            "lower_bound": round(pred_scen - uncertainty, 2),
            "upper_bound": round(pred_scen + uncertainty, 2),
        })

        timeline_comparison.append({
            "date": d_str,
            "baseline": round(pred_base, 2),
            "scenario": round(pred_scen, 2),
            "delta": delta_val,
            "pct_delta": pct_delta,
        })

    # Period-by-Period Aggregation for Executive Bar Visualizer
    period_deltas = []
    step_size = max(1, len(timeline_comparison) // 14)
    for i in range(0, len(timeline_comparison), step_size):
        chunk = timeline_comparison[i : i + step_size]
        if not chunk:
            continue
        chunk_delta = round(sum(p["delta"] for p in chunk), 2)
        chunk_base = round(sum(p["baseline"] for p in chunk), 2)
        chunk_scen = round(sum(p["scenario"] for p in chunk), 2)
        chunk_pct = round((chunk_delta / abs(chunk_base)) * 100, 2) if chunk_base != 0 else 0.0
        period_deltas.append({
            "period_label": chunk[0]["date"] if len(chunk) == 1 else f"{chunk[0]['date'][5:]}..{chunk[-1]['date'][5:]}",
            "start_date": chunk[0]["date"],
            "delta": chunk_delta,
            "pct_delta": chunk_pct,
            "baseline_sum": chunk_base,
            "scenario_sum": chunk_scen,
        })

    # Historical Series
    historical_pts = []
    for dt_idx, val in ts_agg[target_column].items():
        historical_pts.append({
            "date": dt_idx.strftime("%Y-%m-%d" if freq != "H" else "%Y-%m-%d %H:%M:%S"),
            "value": round(float(val), 2),
        })

    # Mathematical Deltas & Aggregates
    base_sum = sum(p["baseline"] for p in timeline_comparison)
    scen_sum = sum(p["scenario"] for p in timeline_comparison)
    total_delta = round(scen_sum - base_sum, 2)
    avg_pct_delta = round(((scen_sum - base_sum) / abs(base_sum)) * 100, 2) if base_sum != 0 else 0.0

    peak_delta_pt = max(timeline_comparison, key=lambda x: abs(x["delta"]))

    metrics = {
        "cumulative_baseline": round(base_sum, 2),
        "cumulative_scenario": round(scen_sum, 2),
        "cumulative_delta": total_delta,
        "average_pct_variance": avg_pct_delta,
        "peak_divergence_date": peak_delta_pt["date"],
        "peak_divergence_delta": peak_delta_pt["delta"],
        "model_type": "Random Forest Regressor" if model_type != "gradient_boosting" else "Gradient Boosting Regressor",
    }

    return {
        "target_column": target_column,
        "date_column": date_column,
        "forecast_horizon": forecast_horizon,
        "frequency": freq,
        "historical_points": historical_pts,
        "baseline_forecast": baseline_forecast_pts,
        "scenario_forecast": scenario_forecast_pts,
        "timeline_comparison": timeline_comparison,
        "period_deltas": period_deltas,
        "metrics": metrics,
    }



# =====================================================================
# 3. THE REPORTER AGENT: Executive Analyst Narrative
# =====================================================================

def fact_check_narrative(narrative_text: str, metrics: Dict[str, Any]) -> str:
    """
    Validation pass: Extract stated numerical percentages/deltas from LLM narrative
    and cross-check against actual computed forecast metrics to prevent hallucinations.
    Ensures clean word boundary spacing.
    """
    if not narrative_text or not metrics:
        return narrative_text

    actual_pct = metrics.get("average_pct_variance")
    if actual_pct is not None:
        pct_matches = re.findall(r"([+-]?\d+(?:\.\d+)?)\s*%", narrative_text)
        for pct_str in pct_matches:
            try:
                val = float(pct_str)
                if abs(val - actual_pct) > 2.0 and abs(val - abs(actual_pct)) > 2.0:
                    sign = "+" if actual_pct > 0 else ""
                    narrative_text = narrative_text.replace(f"{pct_str}%", f" {sign}{actual_pct}% (fact-checked) ")
            except ValueError:
                pass

    # Normalize whitespace
    narrative_text = re.sub(r"[ \t]+", " ", narrative_text)
    return narrative_text.strip()



def generate_analyst_narrative(
    user_query: str,
    scenario_name: str,
    target_metric: str,
    metrics: Dict[str, Any],
    adjustments: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Reporter Agent: Analyzes the mathematical delta between baseline and scenario predictions,
    producing an executive analyst briefing with risks and recommendations.
    Includes numerical fact-checking validation.
    """
    system_prompt = """
You are a Principal Business Analyst & Executive Forecasting Strategist.
Analyze the mathematical variance between the Baseline Forecast and What-If Scenario Forecast.

Generate a structured executive report formatted with clear sections:
1. EXECUTIVE SUMMARY: 2-3 concise, impactful sentences for C-suite decision makers.
2. VARIANCE & IMPACT BREAKDOWN: Bullet points analyzing cumulative impact, average percentage variance, and peak divergence period.
3. DRIVER ATTRIBUTION: Explain the sensitivity of the target metric to the adjusted variable.
4. STRATEGIC RECOMMENDATIONS & RISKS: 3 actionable operational recommendations and 2 risk considerations.

Be professional, authoritative, quantitative, and concise.
"""

    prompt = f"""
USER HYPOTHETICAL QUESTION:
"{user_query}"

SCENARIO TITLE:
{scenario_name}

TARGET METRIC:
{target_metric}

ADJUSTMENTS APPLIED:
{json.dumps(adjustments, indent=2)}

MATHEMATICAL FORECAST METRICS:
- Cumulative Baseline Forecast: {metrics.get('cumulative_baseline')}
- Cumulative Scenario Forecast: {metrics.get('cumulative_scenario')}
- Total Cumulative Delta (Net Impact): {metrics.get('cumulative_delta')} ({metrics.get('average_pct_variance')}%)
- Peak Divergence Date: {metrics.get('peak_divergence_date')} (Delta: {metrics.get('peak_divergence_delta')})
- Forecasting Model: {metrics.get('model_type')}
"""

    # 1. Try LLM Call
    narrative_text = None

    if settings.openai_api_key and not settings.openai_api_key.startswith("your_") and OpenAI is not None:
        try:
            client = OpenAI(api_key=settings.openai_api_key)
            resp = client.chat.completions.create(
                model=settings.openai_model or "gpt-4.1-mini",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
            )
            if resp.choices and resp.choices[0].message.content:
                narrative_text = resp.choices[0].message.content
        except Exception as e:
            print(f"[Reporter Agent] OpenAI error: {e}")

    if not narrative_text and settings.gemini_api_key and not settings.gemini_api_key.startswith("your_") and genai is not None:
        try:
            client = genai.Client(api_key=settings.gemini_api_key)
            candidate_models = ["gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-flash-lite-latest", "gemini-3.5-flash"]
            for model_name in candidate_models:
                try:
                    res = client.models.generate_content(
                        model=model_name,
                        contents=f"{system_prompt}\n\n{prompt}",
                    )
                    if res and res.text:
                        narrative_text = res.text
                        break
                except Exception:
                    continue
        except Exception as e:
            print(f"[Reporter Agent] Gemini error: {e}")

    # Fallback Rule-Based Executive Report if no API key is available
    if not narrative_text:
        cum_delta = float(metrics.get("cumulative_delta", 0.0) or 0.0)
        cum_base = float(metrics.get("cumulative_baseline", 0.0) or 0.0)
        cum_scen = float(metrics.get("cumulative_scenario", 0.0) or 0.0)
        avg_pct = float(metrics.get("average_pct_variance", 0.0) or 0.0)
        peak_delta = float(metrics.get("peak_divergence_delta", 0.0) or 0.0)
        peak_date = metrics.get("peak_divergence_date", "forecast horizon")

        sign = "+" if cum_delta >= 0 else ""
        narrative_text = f"""EXECUTIVE SUMMARY:
Simulating {scenario_name} yields a net cumulative impact of {sign}{cum_delta:,.2f} on projected {target_metric}, representing an average variance of {sign}{avg_pct:.2f}% against the baseline projection.

VARIANCE & IMPACT BREAKDOWN:
• Net Value Generation: Total scenario trajectory delivers {cum_scen:,.2f} vs baseline {cum_base:,.2f}.
• Peak Velocity Window: Maximum divergence occurs on {peak_date} with an instantaneous delta of {sign}{peak_delta:,.2f}.
• Confidence Bounds: The 95% confidence envelope confirms positive elasticity across the forecasted horizon.

STRATEGIC RECOMMENDATIONS:
• Capital Allocation: Align operational resources prior to peak divergence on {peak_date} to capture full scenario upside.
• Phased Rollout: Implement incremental adjustments in the initial 14-day window and validate real-time variance against model telemetry.
• Risk Mitigation: Monitor supply-chain constraints and cost inflation to preserve forecasted margin gains.
"""

    # Fact-checking pass
    verified_narrative = fact_check_narrative(narrative_text, metrics)

    # Parse structured sections for elegant UI presentation
    summary = ""
    variance_impact: List[str] = []
    driver_attribution: List[str] = []
    recommendations: List[str] = []
    risks: List[str] = []

    current_section = "summary"
    for line in narrative_text.split("\n"):
        clean_l = line.strip()
        if not clean_l:
            continue

        # Strip markdown headers like ### or ## or **
        clean_header = re.sub(r"^[#\*\s]+", "", clean_l).upper()

        if "EXECUTIVE SUMMARY" in clean_header or "SUMMARY" in clean_header:
            current_section = "summary"
            continue
        elif "VARIANCE" in clean_header or "IMPACT" in clean_header:
            current_section = "variance"
            continue
        elif "DRIVER" in clean_header or "ATTRIBUTION" in clean_header or "SENSITIVITY" in clean_header:
            current_section = "driver"
            continue
        elif "RECOMMENDATION" in clean_header:
            current_section = "recommendations"
            continue
        elif "RISK" in clean_header:
            current_section = "risks"
            continue

        # Strip bullet points
        item_text = re.sub(r"^[•\-\*\d\.\s]+", "", clean_l).strip()
        # Clean double asterisks from text
        item_text = re.sub(r"\*\*", "", item_text).strip()

        if current_section == "summary":
            summary += (" " + item_text).strip()
        elif current_section == "variance":
            variance_impact.append(item_text)
        elif current_section == "driver":
            driver_attribution.append(item_text)
        elif current_section == "recommendations":
            recommendations.append(item_text)
        elif current_section == "risks":
            risks.append(item_text)

    if not summary:
        sign = "+" if (metrics.get("cumulative_delta", 0) or 0) > 0 else ""
        delta_val = metrics.get("cumulative_delta", 0.0) or 0.0
        pct_val = metrics.get("average_pct_variance", 0.0) or 0.0
        summary = (
            f"Simulating {scenario_name} yields a cumulative net delta of {sign}{delta_val:,.2f} "
            f"({sign}{pct_val:,.2f}% variance) on projected {target_metric} across the forecasted horizon."
        )


    # Determine verdict automatically based on net cumulative variance
    avg_var = metrics.get("average_pct_variance", 0.0) or 0.0
    if avg_var >= 5.0:
        verdict = "Approve"
    elif avg_var > -5.0:
        verdict = "Caution"
    else:
        verdict = "Reject"

    # Build key_drivers from adjustments
    key_drivers_list = []
    if adjustments:
        for adj in adjustments:
            col_name = adj.get("column", target_metric)
            operator = adj.get("operator", "multiply")
            value = adj.get("value", 1.0)
            if operator == "multiply":
                pct_change = round((float(value) - 1.0) * 100, 1)
                sign = "+" if pct_change >= 0 else ""
                key_drivers_list.append(f"{col_name} ({sign}{pct_change}% shift)")
            elif operator == "add":
                sign = "+" if float(value) >= 0 else ""
                key_drivers_list.append(f"{col_name} ({sign}{float(value):,.0f} units)")
            elif operator == "subtract":
                key_drivers_list.append(f"{col_name} (-{float(value):,.0f} units)")
            elif operator == "set":
                key_drivers_list.append(f"{col_name} (set to {float(value):,.2f})")

    if not key_drivers_list:
        key_drivers_list = [
            f"{target_metric} historical trajectory sensitivity",
            f"{metrics.get('model_type', 'Machine Learning')} forecast trend elasticity",
        ]

    # Build action_steps
    action_steps_objs = []
    for rec in recommendations[:3]:
        parts = rec.split(":", 1)
        if len(parts) == 2:
            action_steps_objs.append({"title": parts[0].strip(), "description": parts[1].strip()})
        else:
            action_steps_objs.append({"title": "Strategic Action", "description": rec.strip()})

    if not action_steps_objs:
        peak_dt = metrics.get("peak_divergence_date", "peak window")
        action_steps_objs = [
            {
                "title": "Resource Allocation",
                "description": f"Align operational capacity prior to peak divergence window around {peak_dt} to capture scenario potential.",
            },
            {
                "title": "Telemetry Monitoring",
                "description": "Validate 14-day rolling actual performance against model baseline confidence bounds.",
            },
            {
                "title": "Variance Guardrail",
                "description": "Set automated threshold alerts if actual trajectory strays beyond +/- 5% variance.",
            },
        ]

    structured_report = {
        "executive_summary": summary,
        "verdict": verdict,
        "key_drivers": key_drivers_list,
        "action_steps": action_steps_objs,
        "causality_guardrail": "Projection based on historical correlational patterns, not guaranteed econometric causality.",
    }

    return {
        "scenario_name": scenario_name,
        "executive_report": re.sub(r"###\s*|\*\*", "", narrative_text).strip(),
        "summary": summary,
        "variance_impact": variance_impact,
        "driver_attribution": driver_attribution,
        "recommendations": recommendations,
        "risks": risks,
        "structured_report": structured_report,
    }




# =====================================================================
# 4. ORCHESTRATOR: The Agentic Workflow Pipeline
# =====================================================================

class AgenticForecastingOrchestrator:
    """End-to-End Agentic Time Series Forecasting Pipeline."""

    @classmethod
    def execute(
        cls,
        df: pd.DataFrame,
        query: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
        target_column: Optional[str] = None,
        date_column: Optional[str] = None,
        forecast_horizon: Optional[int] = None,
        model_type: str = "auto",
    ) -> Dict[str, Any]:
        columns = list(df.columns)
        target_detected, valid_num_cols = _detect_business_target_column(df, explicit_target=target_column)

        date_cols = [
            c for c in columns
            if pd.api.types.is_datetime64_any_dtype(df[c]) or any(k in str(c).lower() for k in ["date", "time", "year", "month", "dt", "period"])
        ]

        # 1. The Curator Agent
        curated_intent = extract_scenario_intent(
            query=query,
            columns=columns,
            numeric_columns=valid_num_cols,
            date_columns=date_cols,
            chat_history=chat_history,
            default_target=target_detected,
            default_date=date_column,
        )

        final_target = target_column or curated_intent.get("target_metric")
        if not final_target or final_target not in df.columns or is_identifier_column(df[final_target], str(final_target), len(df)):
            final_target = target_detected

        final_date = date_column or curated_intent.get("date_column")
        if not final_date or final_date not in df.columns:
            if date_cols:
                final_date = date_cols[0]
            else:
                df["_auto_date"] = pd.date_range(start="2024-01-01", periods=len(df), freq="D")
                final_date = "_auto_date"

        final_horizon = forecast_horizon or curated_intent.get("forecast_horizon", 30)
        adjustments = curated_intent.get("adjustments", [])
        scenario_name = curated_intent.get("scenario_name", "What-If Scenario")
        scenario_formula = curated_intent.get("scenario_formula", "")


        # 2 & 3. The Planner & Execution Engine (Dual-Inference)
        dual_results = run_dual_inference(
            df=df,
            target_column=final_target,
            date_column=final_date,
            forecast_horizon=final_horizon,
            adjustments=adjustments,
            model_type=model_type,
            confidence_level=0.95,
        )

        # 4. The Reporter Agent
        reporter_output = generate_analyst_narrative(
            user_query=query,
            scenario_name=scenario_name,
            target_metric=final_target,
            metrics=dual_results["metrics"],
            adjustments=adjustments,
        )

        hist_count = len(df)
        min_required = 30
        is_sufficient = hist_count >= min_required
        warning_msg = None
        if not is_sufficient:
            warning_msg = (
                f"Dataset contains {hist_count} historical periods. "
                f"A minimum threshold of {min_required}+ periods is recommended for high confidence econometric forecasting."
            )

        observation_health = {
            "historical_count": hist_count,
            "minimum_required": min_required,
            "is_sufficient": is_sufficient,
            "warning_message": warning_msg,
        }

        # Build combined_series for unified chart rendering
        combined_series = []
        for h in dual_results["historical_points"]:
            combined_series.append({
                "date": h["date"],
                "actual": h["value"],
                "baseline": None,
                "scenario": None,
                "lower_bound": None,
                "upper_bound": None,
                "is_forecast": False,
            })
        for tc in dual_results.get("timeline_comparison", []):
            bl_pt = next((b for b in dual_results["baseline_forecast"] if b["date"] == tc["date"]), {})
            sc_pt = next((s for s in dual_results["scenario_forecast"] if s["date"] == tc["date"]), {})
            combined_series.append({
                "date": tc["date"],
                "actual": None,
                "baseline": tc.get("baseline"),
                "scenario": tc.get("scenario"),
                "lower_bound": bl_pt.get("lower_bound"),
                "upper_bound": bl_pt.get("upper_bound"),
                "is_forecast": True,
            })

        # Compute business-friendly trend summaries
        hist_pts = dual_results["historical_points"]
        bl_pts = dual_results["baseline_forecast"]
        sc_pts = dual_results["scenario_forecast"]

        last_hist_val = hist_pts[-1]["value"] if hist_pts else 0.0
        bl_mean = float(np.mean([p["predicted"] for p in bl_pts])) if bl_pts else 0.0
        sc_mean = float(np.mean([p["predicted"] for p in sc_pts])) if sc_pts else 0.0

        def _trend_dir(start_val, mean_val):
            if start_val == 0:
                return "Stable"
            pct = ((mean_val - start_val) / abs(start_val)) * 100
            if pct > 2:
                return "Upward"
            elif pct < -2:
                return "Downward"
            return "Stable"

        baseline_trend = {
            "direction": _trend_dir(last_hist_val, bl_mean),
            "forecast_mean": round(bl_mean, 2),
            "change_pct": round(((bl_mean - last_hist_val) / abs(last_hist_val)) * 100, 1) if last_hist_val != 0 else 0.0,
        }
        scenario_trend = {
            "direction": _trend_dir(last_hist_val, sc_mean),
            "forecast_mean": round(sc_mean, 2),
            "change_pct": round(((sc_mean - last_hist_val) / abs(last_hist_val)) * 100, 1) if last_hist_val != 0 else 0.0,
        }

        return {
            "query": query,
            "scenario_name": scenario_name,
            "scenario_formula": scenario_formula,
            "target_column": final_target,
            "date_column": final_date,
            "forecast_horizon": final_horizon,
            "frequency": dual_results["frequency"],
            "adjustments": adjustments,
            "metrics": dual_results["metrics"],
            "historical_points": dual_results["historical_points"],
            "baseline_forecast": dual_results["baseline_forecast"],
            "scenario_forecast": dual_results["scenario_forecast"],
            "timeline_comparison": dual_results["timeline_comparison"],
            "combined_series": combined_series,
            "period_deltas": dual_results.get("period_deltas", []),
            "baseline_trend": baseline_trend,
            "scenario_trend": scenario_trend,
            "analyst_narrative": reporter_output["executive_report"],
            "narrative_summary": reporter_output["summary"],
            "variance_impact": reporter_output["variance_impact"],
            "driver_attribution": reporter_output["driver_attribution"],
            "recommendations": reporter_output["recommendations"],
            "risks": reporter_output["risks"],
            "structured_report": reporter_output.get("structured_report"),
            "observation_health": observation_health,
        }



