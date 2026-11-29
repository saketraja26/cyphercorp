"""Choose sensible defaults for the forecast screen.

A first-time user should not have to know which column is the date or which number to
predict. This ranks the columns, skips identifiers (order_id, customer_id ...), and says
whether numbers should be added up per period (revenue) or averaged (price).
"""
import warnings
from typing import Any

import pandas as pd

from app.profiling.identifiers import is_identifier_column

# Names that read like amounts you add up, in the order we would offer them first.
TARGET_PRIORITY = (
    "revenue", "sales", "profit", "income", "amount", "units", "quantity", "qty",
    "orders", "spend", "cost", "visits", "sessions", "leads", "signups", "total",
)
# Names that are rates or per-item values: averaging them is right, adding them up is not.
MEAN_HINTS = (
    "price", "rate", "score", "avg", "average", "ratio", "percent", "pct", "age",
    "rating", "temperature", "margin", "discount", "per_", "_per",
)


def _is_date_column(df: pd.DataFrame, col: str) -> bool:
    s = df[col]
    if pd.api.types.is_datetime64_any_dtype(s):
        return True
    if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        return False
    sample = s.dropna().head(30)
    if len(sample) == 0:
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # pandas warns while probing non-date text columns
        parsed = pd.to_datetime(sample, errors="coerce")
    return bool(parsed.notna().mean() >= 0.9)


def default_aggregation(col: str) -> str:
    """"sum" for amounts, "mean" for rates, prices and scores (and anything unclear)."""
    name = str(col).lower()
    if any(h in name for h in MEAN_HINTS):
        return "mean"
    if any(h in name for h in TARGET_PRIORITY):
        return "sum"
    return "mean"


def _priority(col: str) -> int:
    name = str(col).lower()
    for i, hint in enumerate(TARGET_PRIORITY):
        if hint in name:
            return i
    return len(TARGET_PRIORITY)


def describe_forecast_candidates(df: pd.DataFrame) -> dict[str, Any]:
    date_cols = [c for c in df.columns if _is_date_column(df, c)]
    numeric = [
        c
        for c in df.columns
        if c not in date_cols
        and pd.api.types.is_numeric_dtype(df[c])
        and not pd.api.types.is_bool_dtype(df[c])
        and not is_identifier_column(df[c], c, len(df))
        and df[c].nunique(dropna=True) > 1
    ]
    # stable sort: business-named columns first, otherwise keep the file's own order
    numeric.sort(key=_priority)

    recommended_date = date_cols[0] if date_cols else None
    history_days = None
    if recommended_date:
        dates = pd.to_datetime(df[recommended_date], errors="coerce").dropna()
        if len(dates):
            history_days = int((dates.max() - dates.min()).days) + 1

    return {
        "has_dates": bool(date_cols),
        "date_columns": date_cols,
        "numeric_columns": numeric,
        "recommended_date": recommended_date,
        "recommended_target": numeric[0] if numeric else None,
        "default_aggregation": {c: default_aggregation(c) for c in numeric},
        "history_days": history_days,
    }
