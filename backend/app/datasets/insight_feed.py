"""Dashboard insights feed: plain-language findings auto-generated from a dataset.

Business findings (which segments drive the outcome, seasonality) lead; data-quality
and correlation findings follow. Every finding has a significance guard so the feed does
not report noise. `build_insights` is a pure function over a dataframe.
"""
import asyncio
import logging
import math
from typing import Any, Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.dependencies import get_current_user
from app.database.database import get_db
from app.datasets.next_step import (
    _is_id_like,
    _pretty,
    has_date_column,
    issue_columns,
    suggest_target,
)
from app.datasets.samples import SAMPLES
from app.datasets.storage import ensure_dataset_file, load_dataset_df
from app.models.dataset import Dataset
from app.models.user import User

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/datasets", tags=["Insights feed"])

MIN_ROWS = 30
MIN_LIFT = 1.4  # segment must be at least 1.4x as likely (or 1/1.8 as likely)
MIN_Z = 3.0
MAX_LEVELS = 12
POSITIVE_WORDS = {"yes", "true", "1", "y", "churned", "left", "positive"}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _fmt(x: float) -> str:
    return f"{x:,.0f}" if abs(x) >= 100 else f"{x:.3g}"


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def _date_column(df: pd.DataFrame) -> Optional[str]:
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
        if df[col].dtype == object and any(k in str(col).lower() for k in ("date", "time")):
            sample = df[col].dropna().head(50)
            if len(sample) and pd.to_datetime(sample, errors="coerce").notna().mean() >= 0.9:
                return col
    return None


def _target_kind(series: pd.Series) -> Optional[str]:
    clean = series.dropna()
    if clean.nunique() == 2:
        return "binary"
    if pd.api.types.is_numeric_dtype(clean) and clean.nunique() > 10:
        return "numeric"
    return None


def _positive_class(series: pd.Series):
    counts = series.dropna().value_counts()
    for value in counts.index:
        if str(value).strip().lower() in POSITIVE_WORDS:
            return value
    return counts.index[-1]  # minority class


def _feature_columns(df: pd.DataFrame, target: str, date_col: Optional[str]) -> list[str]:
    out = []
    for col in df.columns:
        if col == target or col == date_col or _is_id_like(df[col]):
            continue
        s = df[col]
        if pd.api.types.is_numeric_dtype(s) or (s.dtype == object and s.nunique() <= MAX_LEVELS):
            if s.nunique(dropna=True) >= 2:
                out.append(col)
    return out


def _level_label(level) -> str:
    if isinstance(level, (float, np.floating)):
        return str(int(level)) if float(level).is_integer() else _fmt(float(level))
    return str(level)


def _levels(df: pd.DataFrame, col: str):
    """Yield (label, boolean mask) candidate segments for a feature column.

    Categorical and low-cardinality columns give one segment per level. Continuous columns
    give "above T" / "T or below" splits at many thresholds, so the real breakpoint
    (e.g. inactive for more than 60 days) can be found instead of coarse fixed bins.
    """
    s = df[col]
    if pd.api.types.is_numeric_dtype(s) and s.nunique() > 8:
        qs = s.quantile(np.arange(0.05, 0.951, 0.025)).dropna()
        if (s.dropna() % 1 == 0).all():
            qs = np.floor(qs)  # whole-number columns get whole-number thresholds
        thresholds = sorted({float(t) for t in qs})
        for t in thresholds:
            yield f"above {_fmt(t)}", s > t
            yield f"{_fmt(t)} or below", s <= t
    else:
        for level in s.dropna().unique():
            yield _level_label(level), s == level


def _binary_segments(df, target, features, insights, dataset_id):
    pos = _positive_class(df[target])
    y = (df[target] == pos) & df[target].notna()
    valid = df[target].notna()
    overall = float(y[valid].mean())
    if not 0.01 < overall < 0.99:
        return
    n_min = max(30, int(0.03 * valid.sum()))
    tname = _cap(_pretty(target))
    for col in features:
        best_hi, best_lo = None, None
        for label, mask in _levels(df, col):
            m = mask & valid
            r = (~mask) & valid
            n, n_rest = int(m.sum()), int(r.sum())
            if n < n_min or n_rest < n_min:
                continue
            rate, rest = float(y[m].mean()), float(y[r].mean())
            pooled = (y[m].sum() + y[r].sum()) / (n + n_rest)
            se = math.sqrt(pooled * (1 - pooled) * (1 / n + 1 / n_rest))
            if se == 0:
                continue
            z = (rate - rest) / se
            if rest > 0 and rate / rest >= MIN_LIFT and z >= MIN_Z and rate - rest >= 0.04:
                if best_hi is None or z > best_hi[4]:
                    best_hi = (rate / rest, label, rate, n, z, rest)
            if rate > 0 and rest / rate >= 1.8 and -z >= MIN_Z:
                if best_lo is None or -z > best_lo[4]:
                    best_lo = (rest / rate, label, rate, n, -z, rest)
        col_p = _pretty(col)
        # "above T" more likely and "T or below" less likely are the same finding: keep the stronger
        if best_hi and best_lo:
            if best_hi[4] >= best_lo[4]:
                best_lo = None
            else:
                best_hi = None
        if best_hi:
            lift, label, rate, n, _, rest = best_hi
            insights.append({
                "kind": "segment", "severity": "opportunity", "score": 100 + min(lift, 6) * 10,
                "title": f"{tname} ({pos}) is {lift:.1f}× more likely when {col_p} is {label}",
                "detail": f"{rate:.0%} vs {rest:.0%} for everyone else, across {n:,} rows.",
                "metric": f"{lift:.1f}×",
                "question": f"What is the {_pretty(target)} rate by {col_p}?",
                "cta_label": "Predict this", "cta_path": f"/ml/{dataset_id}",
            })
        if best_lo:
            ratio, label, rate, n, _, rest = best_lo
            insights.append({
                "kind": "segment", "severity": "info", "score": 90 + min(ratio, 6) * 8, "protective": True,
                "title": f"{tname} ({pos}) is {ratio:.1f}× less likely when {col_p} is {label}",
                "detail": f"{rate:.0%} vs {rest:.0%} for everyone else, across {n:,} rows.",
                "metric": f"{ratio:.1f}× lower",
                "question": f"What is the {_pretty(target)} rate by {col_p}?",
                "cta_label": "Ask why", "cta_path": f"/sql/{dataset_id}",
            })


def _numeric_groups(df, target, features, insights, dataset_id):
    y = pd.to_numeric(df[target], errors="coerce")
    y = y.clip(y.quantile(0.01), y.quantile(0.99))  # winsorize: robust to a few extreme rows
    n_min = max(30, int(0.03 * len(df)))
    tname = _pretty(target)
    for col in features:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s) and s.nunique() > 8:
            continue  # numeric features are covered by correlation
        best = None
        for label, mask in _levels(df, col):
            g, rest = y[mask].dropna(), y[~mask].dropna()
            if len(g) < n_min or len(rest) < n_min or rest.mean() == 0:
                continue
            se = math.sqrt(g.var() / len(g) + rest.var() / len(rest))
            if se == 0:
                continue
            t = (g.mean() - rest.mean()) / se
            pct = (g.mean() - rest.mean()) / abs(rest.mean()) * 100
            if abs(pct) >= 10 and abs(t) >= MIN_Z and (best is None or abs(t) > best[3]):
                best = (pct, label, len(g), abs(t))
        if best:
            pct, label, n, _ = best
            word = "higher" if pct > 0 else "lower"
            insights.append({
                "kind": "group", "severity": "opportunity" if pct < 0 else "info",
                "score": 90 + min(abs(pct), 100) / 5,
                "title": f"Average {tname} is {abs(pct):.0f}% {word} when {_pretty(col)} is {label}",
                "detail": f"Compared with all other {_pretty(col)} values, across {n:,} rows.",
                "metric": f"{pct:+.0f}%",
                "question": f"What is the average {tname} by {_pretty(col)}?",
                "cta_label": "Ask why", "cta_path": f"/sql/{dataset_id}",
            })


def _seasonality(df, target, date_col, insights, dataset_id):
    y = pd.to_numeric(df[target], errors="coerce")
    dates = pd.to_datetime(df[date_col], errors="coerce")
    ok = y.notna() & dates.notna()
    if ok.sum() < MIN_ROWS:
        return
    monthly = y[ok].groupby(dates[ok].dt.to_period("M")).sum()
    if len(monthly) < 4 or monthly.mean() <= 0:
        return
    peak = monthly.idxmax()
    lift = monthly.max() / monthly.mean() - 1
    if lift >= 0.25:
        # Is it a single month or a run (e.g. Q4)? Say the run when the next months stay high.
        high = monthly[monthly >= monthly.mean() * 1.2]
        months = sorted({p.month for p in high.index})
        if len(months) >= 2 and months == list(range(months[0], months[0] + len(months))):
            span = f"{MONTHS[months[0] - 1]}–{MONTHS[months[-1] - 1]}"
            avg_high = high.mean() / monthly.mean() - 1
            title = f"{_cap(_pretty(target))} runs {avg_high:.0%} above average in {span}"
            metric = f"+{avg_high:.0%}"
        else:
            title = f"{_cap(_pretty(target))} peaks in {MONTHS[peak.month - 1]}: {lift:.0%} above the monthly average"
            metric = f"+{lift:.0%}"
        insights.append({
            "kind": "trend", "severity": "opportunity", "score": 95,
            "title": title,
            "detail": "Plan stock, staffing and campaigns around it.",
            "metric": metric,
            "question": f"How does {_pretty(target)} change by month?",
            "cta_label": "Forecast next", "cta_path": f"/forecast/{dataset_id}",
        })


def _correlation(df, features_numeric, insights, dataset_id):
    cols = [c for c in features_numeric if df[c].nunique() > 8][:30]
    if len(cols) < 2:
        return
    corr = df[cols].corr().abs()
    np.fill_diagonal(corr.values, 0)
    a, b = np.unravel_index(np.argmax(corr.values), corr.shape)
    r = float(corr.values[a, b])
    if r >= 0.6:
        c1, c2 = cols[a], cols[b]
        sign = "move together" if df[c1].corr(df[c2]) > 0 else "move in opposite directions"
        insights.append({
            "kind": "correlation", "severity": "info", "score": 70 + r * 10,
            "title": f"{_cap(_pretty(c1))} and {_pretty(c2)} {sign} (r = {r:.2f})",
            "detail": "A strong relationship worth checking before you model or forecast.",
            "metric": f"r {r:.2f}",
            "question": f"What is the average {_pretty(c2)} by {_pretty(c1)}?",
            "cta_label": "See correlations", "cta_path": f"/analysis/{dataset_id}",
        })


def _quality(df, numeric_cols, insights, dataset_id):
    bad = issue_columns(df)
    fix = {"cta_label": "Fix it", "cta_path": f"/studio/{dataset_id}", "question": None, "kind": "quality"}
    if bad:
        col, pct = bad[0]
        more = f" (and {len(bad) - 1} more column{'s' if len(bad) > 2 else ''})" if len(bad) > 1 else ""
        insights.append({
            **fix, "severity": "warning", "score": 65 + pct / 2,
            "title": f"{_cap(_pretty(col))} is missing {pct:g}% of its values{more}",
            "detail": "Gaps can bias results. Fill or drop them before training a model.",
            "metric": f"{pct:g}%",
        })
    dups = int(df.duplicated().sum())
    if dups:
        insights.append({
            **fix, "severity": "warning", "score": 62,
            "title": f"{dups} duplicate row{'s' if dups != 1 else ''} found",
            "detail": "Duplicates double-count records and inflate totals.",
            "metric": str(dups),
        })
    worst = None
    for col in numeric_cols:
        s = df[col].dropna()
        if len(s) < 20 or s.nunique() < 10:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if iqr <= 0:
            continue
        out = int(((s < q1 - 3 * iqr) | (s > q3 + 3 * iqr)).sum())
        if out / len(s) >= 0.005 and (worst is None or out > worst[1]):
            worst = (col, out, out / len(s))
    if worst:
        col, out, frac = worst
        insights.append({
            **fix, "severity": "info", "score": 60,
            "title": f"{out} extreme value{'s' if out != 1 else ''} in {_pretty(col)}",
            "detail": f"{frac:.1%} of rows sit far outside the normal range. Check them for errors or special cases.",
            "metric": str(out),
        })


def build_insights(
    df: pd.DataFrame,
    *,
    dataset_id: int,
    preferred_target: Optional[str] = None,
    limit: int = 6,
) -> list[dict[str, Any]]:
    insights: list[dict[str, Any]] = []
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not _is_id_like(df[c])]

    if len(df) >= MIN_ROWS:
        target = suggest_target(df, preferred_target)
        date_col = _date_column(df)
        kind = _target_kind(df[target]) if target else None
        if target and kind:
            features = _feature_columns(df, target, date_col)
            if kind == "binary":
                _binary_segments(df, target, features, insights, dataset_id)
            else:
                _numeric_groups(df, target, features, insights, dataset_id)
                if date_col:
                    _seasonality(df, target, date_col, insights, dataset_id)
        _correlation(df, numeric_cols, insights, dataset_id)
        _quality(df, numeric_cols, insights, dataset_id)
    else:
        _quality(df, numeric_cols, insights, dataset_id)

    insights.sort(key=lambda i: -i["score"])
    # Business findings lead; keep data-quality items to two so they don't crowd the feed.
    out, quality, protective = [], 0, 0
    for item in insights:
        if item["kind"] == "quality":
            if quality >= 2:
                continue
            quality += 1
        if item.get("protective"):
            if protective >= 1:  # one "what protects you" finding is plenty
                continue
            protective += 1
        out.append(item)
        if len(out) >= limit:
            break
    for i, item in enumerate(out):
        item["id"] = f"{item['kind']}-{i}"
        item.pop("score", None)
        item.pop("protective", None)
    return out


@router.get("/insights-feed")
async def get_insights_feed(
    dataset_id: Optional[int] = Query(None),
    limit: int = Query(6, ge=1, le=12),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Auto-generated findings for the given dataset, or the user's latest one."""
    query = select(Dataset).where(Dataset.user_id == current_user.id)
    if dataset_id is not None:
        query = query.where(Dataset.id == dataset_id)
    dataset = (await db.execute(query.order_by(Dataset.id.desc()).limit(1))).scalar_one_or_none()
    if dataset is None:
        if dataset_id is not None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found.")
        return {"dataset_id": None, "dataset_name": None, "insights": []}

    file_path = ensure_dataset_file(dataset)
    sample = next((m for m in SAMPLES.values() if m["name"] == dataset.name), None)
    try:
        df = load_dataset_df(file_path)
        insights = await asyncio.to_thread(
            build_insights,
            df,
            dataset_id=dataset.id,
            preferred_target=sample["suggested_target"] if sample else None,
            limit=limit,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Insight generation failed")
        raise HTTPException(status_code=400, detail=f"Unable to generate insights: {exc}")

    return {"dataset_id": dataset.id, "dataset_name": dataset.name, "insights": insights}
