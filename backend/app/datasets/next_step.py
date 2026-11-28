"""Dashboard "next best step": one concrete recommendation for the user's latest dataset.

The journey is understand (fix data issues) -> ask (SQL) -> predict (AutoML) -> explore.
`build_next_step` is a pure function over the dataframe and a few facts so it is easy to test.
"""
import logging
from typing import Any, Optional

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.dependencies import get_current_user
from app.database.database import get_db
from app.datasets.samples import SAMPLES
from app.datasets.storage import ensure_dataset_file, load_dataset_df
from app.models.dataset import Dataset
from app.models.experiment import Experiment
from app.models.query_history import QueryHistory
from app.models.user import User
from app.profiling.data_quality import analyze_data_quality

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/datasets", tags=["Next step"])

MISSING_THRESHOLD_PCT = 5.0
TARGET_HINTS = (
    "churn", "target", "label", "attrition", "left", "outcome",
    "revenue", "sales", "price", "amount", "salary", "profit",
)


def _pretty(col: str) -> str:
    return str(col).replace("_", " ")


def _is_id_like(series: pd.Series) -> bool:
    """All-unique integer/text columns look like identifiers; continuous floats do not."""
    if len(series) == 0 or pd.api.types.is_float_dtype(series):
        return False
    return series.nunique(dropna=True) == len(series)


def suggest_target(df: pd.DataFrame, preferred: Optional[str] = None) -> Optional[str]:
    if preferred and preferred in df.columns:
        return preferred
    candidates = [c for c in df.columns if not _is_id_like(df[c])]
    for col in candidates:
        if any(h in str(col).lower() for h in TARGET_HINTS):
            return col
    numeric = [c for c in candidates if pd.api.types.is_numeric_dtype(df[c])]
    return numeric[-1] if numeric else (candidates[-1] if candidates else None)


def suggest_question(df: pd.DataFrame, preferred: Optional[list[str]] = None) -> str:
    if preferred:
        return preferred[0]
    cols = [c for c in df.columns if not _is_id_like(df[c])]
    num = next((c for c in cols if pd.api.types.is_numeric_dtype(df[c])), None)
    cat = next(
        (c for c in cols if not pd.api.types.is_numeric_dtype(df[c]) and 1 < df[c].nunique() <= 20),
        None,
    )
    if num and cat:
        return f"What is the average {_pretty(num)} by {_pretty(cat)}?"
    return "How many rows are there?"


def has_date_column(df: pd.DataFrame) -> bool:
    for col in df.columns:
        name = str(col).lower()
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return True
        if df[col].dtype == object and any(k in name for k in ("date", "time", "month", "day")):
            sample = df[col].dropna().head(50)
            if len(sample) and pd.to_datetime(sample, errors="coerce").notna().mean() >= 0.9:
                return True
    return False


def issue_columns(df: pd.DataFrame) -> list[tuple[str, float]]:
    """Columns missing at least MISSING_THRESHOLD_PCT of values, worst first."""
    if len(df) == 0:
        return []
    pct = (df.isna().mean() * 100).round(1)
    bad = [(c, float(p)) for c, p in pct.items() if p >= MISSING_THRESHOLD_PCT]
    return sorted(bad, key=lambda x: -x[1])


def build_next_step(
    df: pd.DataFrame,
    *,
    dataset_id: int,
    dataset_name: str,
    health_score: float,
    asked: bool,
    trained: bool,
    sample_key: Optional[str] = None,
) -> dict[str, Any]:
    sample = SAMPLES.get(sample_key) if sample_key else None
    bad_cols = issue_columns(df)
    dup_rows = int(df.duplicated().sum()) if len(df) else 0
    needs_cleaning = bool(bad_cols) or dup_rows > 0 or health_score < 80

    target = suggest_target(df, sample["suggested_target"] if sample else None)
    question = suggest_question(df, sample["questions"] if sample else None)
    goal = f"predicting {_pretty(target)}" if target else "training a model"

    journey = [
        {"key": "clean", "label": "Clean", "done": not needs_cleaning},
        {"key": "ask", "label": "Ask", "done": asked},
        {"key": "predict", "label": "Predict", "done": trained},
    ]
    base = {
        "dataset_id": dataset_id,
        "dataset_name": dataset_name,
        "health_score": round(float(health_score), 1),
        "journey": journey,
        "question": question,
        "target": target,
    }
    score_txt = f"{health_score:.0f}"

    if needs_cleaning:
        parts = [f"{_pretty(c)} ({p:g}% missing)" for c, p in bad_cols[:3]]
        if dup_rows:
            parts.append(f"{dup_rows} duplicate row{'s' if dup_rows != 1 else ''}")
        n = len(bad_cols)
        lead = f"Your data health is {score_txt}." if health_score < 85 else f"Health is {score_txt}, but there are gaps."
        if n:
            title = f"{lead} Fix {n} column{'s' if n != 1 else ''}, then try {goal}."
        else:
            title = f"{lead} Tidy it up, then try {goal}."
        return {
            **base,
            "step": "clean",
            "title": title,
            "detail": "Spotted: " + ", ".join(parts) + "." if parts else "A quick cleanup will make results more reliable.",
            "cta_label": "Clean this data",
            "cta_path": f"/studio/{dataset_id}",
        }

    if not asked:
        return {
            **base,
            "step": "ask",
            "title": f"Your data looks healthy ({score_txt}). Ask it a question.",
            "detail": f"Try: “{question}” No SQL needed.",
            "cta_label": "Ask in plain English",
            "cta_path": f"/sql/{dataset_id}",
        }

    if not trained:
        return {
            **base,
            "step": "predict",
            "title": f"Ready to predict? Try {goal}." if target else "Ready to train a model?",
            "detail": "AutoML will compare several models and show which one wins.",
            "cta_label": "Train models",
            "cta_path": f"/ml/{dataset_id}",
        }

    forecastable = has_date_column(df)
    return {
        **base,
        "step": "explore",
        "title": "You have covered the basics. Dig deeper.",
        "detail": (
            "This dataset has dates, so you can forecast what happens next."
            if forecastable
            else "Re-open the analysis for correlations and outliers, or try another dataset."
        ),
        "cta_label": "Forecast next" if forecastable else "Review analysis",
        "cta_path": f"/forecast/{dataset_id}" if forecastable else f"/analysis/{dataset_id}",
    }


def empty_next_step() -> dict[str, Any]:
    return {
        "step": "start",
        "dataset_id": None,
        "dataset_name": None,
        "health_score": None,
        "journey": [
            {"key": "clean", "label": "Clean", "done": False},
            {"key": "ask", "label": "Ask", "done": False},
            {"key": "predict", "label": "Predict", "done": False},
        ],
        "title": "Start with a dataset. Sample or your own.",
        "detail": "Load a sample to see the full journey in a minute, or upload a CSV.",
        "cta_label": "Choose a dataset",
        "cta_path": "/datasets",
        "question": None,
        "target": None,
    }


@router.get("/next-step")
async def get_next_step(
    dataset_id: Optional[int] = Query(None),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Recommend the next action for the given dataset, or the user's latest one."""
    query = select(Dataset).where(Dataset.user_id == current_user.id)
    if dataset_id is not None:
        query = query.where(Dataset.id == dataset_id)
    dataset = (await db.execute(query.order_by(Dataset.id.desc()).limit(1))).scalar_one_or_none()
    if dataset is None:
        if dataset_id is not None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found.")
        return empty_next_step()

    file_path = ensure_dataset_file(dataset)
    try:
        df = load_dataset_df(file_path)
        health = float(analyze_data_quality(str(file_path)).get("health_score", 0.0))
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unable to evaluate dataset: {exc}")

    asked = bool(
        await db.scalar(
            select(func.count(QueryHistory.id)).where(
                QueryHistory.user_id == current_user.id,
                QueryHistory.dataset_id == dataset.id,
            )
        )
    )
    trained = bool(
        await db.scalar(select(func.count(Experiment.id)).where(Experiment.dataset_id == dataset.id))
    )
    sample_key = next((k for k, m in SAMPLES.items() if m["name"] == dataset.name), None)

    return build_next_step(
        df,
        dataset_id=dataset.id,
        dataset_name=dataset.name,
        health_score=health,
        asked=asked,
        trained=trained,
        sample_key=sample_key,
    )
