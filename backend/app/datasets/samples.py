"""Built-in sample datasets so a new or guest user has something to explore immediately.

Each sample is generated deterministically (seeded) and carries a few realistic flaws
(missing values, outliers, duplicates) plus a real pattern, so analysis, SQL and ML all
have a story to tell. Loading a sample twice returns the existing dataset (no duplicates).
"""
import logging
from datetime import datetime, timezone
from functools import lru_cache

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.dependencies import get_current_user
from app.database.database import get_db
from app.datasets.storage import get_upload_dir
from app.models.dataset import Dataset
from app.models.user import User

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/datasets", tags=["Sample datasets"])


def _sales() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    n = 1200
    dates = pd.to_datetime("2024-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D")
    region = rng.choice(["North", "South", "East", "West"], n, p=[0.3, 0.25, 0.25, 0.2])
    category = rng.choice(["Electronics", "Furniture", "Office Supplies", "Apparel"], n, p=[0.3, 0.2, 0.3, 0.2])
    base_price = {"Electronics": 320, "Furniture": 210, "Office Supplies": 35, "Apparel": 60}
    unit_price = np.array([base_price[c] for c in category]) * rng.normal(1, 0.08, n)
    units = rng.integers(1, 9, n)
    # Q4 holiday spike, and the West region trails the rest
    month = dates.month
    units = np.where(month >= 10, units + rng.integers(1, 5, n), units)
    units = np.where(region == "West", np.maximum(1, np.round(units * 0.7)), units)
    discount = rng.choice([0, 0.05, 0.1, 0.2, 0.3], n, p=[0.4, 0.2, 0.2, 0.12, 0.08])
    revenue = units * unit_price * (1 - discount)
    # a handful of oversized bulk orders (outliers)
    bulk = rng.choice(n, 8, replace=False)
    revenue[bulk] *= rng.uniform(8, 15, 8)
    df = pd.DataFrame(
        {
            "order_id": np.arange(10001, 10001 + n),
            "order_date": dates.strftime("%Y-%m-%d"),
            "region": region,
            "category": category,
            "customer_segment": rng.choice(["Consumer", "Small Business", "Enterprise"], n, p=[0.5, 0.35, 0.15]),
            "channel": rng.choice(["Online", "Retail Store", "Partner"], n, p=[0.55, 0.3, 0.15]),
            "units": units,
            "unit_price": unit_price.round(2),
            "discount": discount,
            "revenue": revenue.round(2),
        }
    )
    df.loc[rng.choice(n, int(n * 0.04), replace=False), "discount"] = np.nan
    return df


def _churn() -> pd.DataFrame:
    rng = np.random.default_rng(23)
    n = 1500
    tenure = rng.integers(1, 73, n)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.2])
    monthly = np.clip(rng.normal(70, 25, n), 20, 130).round(2)
    tickets = rng.poisson(1.6, n)
    # activity: inactive customers are the ones about to leave
    inactive = rng.random(n) < 0.28
    last_login = np.where(inactive, rng.integers(61, 160, n), rng.integers(0, 60, n))
    # Strong enough structure that AutoML finds a real signal (~25% churn, inactive ~3x as likely)
    logit = (
        -2.2
        + 2.1 * inactive
        + 1.2 * (contract == "Month-to-month")
        + 0.30 * tickets
        - 0.035 * tenure
        + 0.012 * (monthly - 70)
    )
    churned = rng.random(n) < 1 / (1 + np.exp(-logit))
    df = pd.DataFrame(
        {
            "customer_id": [f"C{100000 + i}" for i in range(n)],
            "age": rng.integers(19, 76, n).astype(float),
            "tenure_months": tenure,
            "contract_type": contract,
            "payment_method": rng.choice(["Card", "Bank transfer", "Invoice", "Wallet"], n),
            "monthly_charges": monthly,
            "support_tickets": tickets,
            "days_since_last_login": last_login,
            "churned": np.where(churned, "Yes", "No"),
        }
    )
    # ~14% of ages are missing
    df.loc[rng.choice(n, int(n * 0.14), replace=False), "age"] = np.nan
    return df


def _hr() -> pd.DataFrame:
    rng = np.random.default_rng(37)
    n = 800
    dept = rng.choice(["Engineering", "Sales", "Support", "Finance", "HR"], n, p=[0.3, 0.25, 0.2, 0.15, 0.1])
    level = rng.choice([1, 2, 3, 4, 5], n, p=[0.3, 0.3, 0.2, 0.15, 0.05])
    age = np.clip(rng.normal(25 + level * 4, 5, n), 21, 64).round().astype(int)
    tenure = np.clip(rng.normal(level * 1.6, 1.8, n), 0, 30).round(1)
    salary = (38000 + level * 17000 + tenure * 1200) * rng.normal(1, 0.07, n)
    overtime = np.clip(rng.normal(6, 5, n), 0, 30).round(1)
    satisfaction = np.clip(rng.normal(3.7, 0.9, n) - overtime * 0.05, 1, 5).round(1)
    perf = np.clip(np.round(rng.normal(3.2, 0.8, n) + (satisfaction - 3.5) * 0.3), 1, 5).astype(int)
    logit = -2.0 + 0.09 * overtime - 0.55 * (satisfaction - 3.5) - 0.12 * tenure
    left = rng.random(n) < 1 / (1 + np.exp(-logit))
    df = pd.DataFrame(
        {
            "employee_id": np.arange(5001, 5001 + n),
            "department": dept,
            "job_level": level,
            "age": age,
            "tenure_years": tenure,
            "salary": salary.round(0),
            "overtime_hours": overtime,
            "satisfaction_score": satisfaction,
            "performance_rating": perf,
            "left_company": np.where(left, "Yes", "No"),
        }
    )
    df.loc[rng.choice(n, int(n * 0.08), replace=False), "satisfaction_score"] = np.nan
    # a few accidental duplicate rows, as in a real HR export
    df = pd.concat([df, df.sample(10, random_state=3)], ignore_index=True)
    return df


SAMPLES = {
    "sales": {
        "name": "sample_retail_sales",
        "title": "Retail sales",
        "tagline": "A year of orders across four regions. Find what drives revenue.",
        "build": _sales,
        "questions": [
            "Which region earns the least revenue?",
            "How does revenue change by month?",
            "Do bigger discounts bring in more revenue?",
        ],
        "suggested_target": "revenue",
    },
    "churn": {
        "name": "sample_customer_churn",
        "title": "Customer churn",
        "tagline": "Who is leaving and why? Predict churn from usage and contract.",
        "build": _churn,
        "questions": [
            "What share of customers churned?",
            "Is churn higher for customers inactive 60+ days?",
            "Which contract type churns the most?",
        ],
        "suggested_target": "churned",
    },
    "hr": {
        "name": "sample_hr_employees",
        "title": "HR attrition",
        "tagline": "Employees, pay and satisfaction. Spot the signals behind attrition.",
        "build": _hr,
        "questions": [
            "What is the average salary by department?",
            "Do people who work more overtime leave more often?",
            "How many employees have a missing satisfaction score?",
        ],
        "suggested_target": "left_company",
    },
}


@lru_cache(maxsize=None)
def build_sample(key: str) -> pd.DataFrame:
    return SAMPLES[key]["build"]()


def _info(key: str, existing: dict[str, int]) -> dict:
    meta = SAMPLES[key]
    df = build_sample(key)
    return {
        "key": key,
        "title": meta["title"],
        "tagline": meta["tagline"],
        "dataset_name": meta["name"],
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "questions": meta["questions"],
        "suggested_target": meta["suggested_target"],
        "dataset_id": existing.get(meta["name"]),
    }


async def _existing_sample_ids(db: AsyncSession, user_id: int) -> dict[str, int]:
    names = [m["name"] for m in SAMPLES.values()]
    res = await db.execute(
        select(Dataset.name, Dataset.id)
        .where(Dataset.user_id == user_id, Dataset.name.in_(names))
        .order_by(Dataset.id)
    )
    out: dict[str, int] = {}
    for name, ds_id in res.all():
        out.setdefault(name, ds_id)  # keep the oldest if duplicates exist
    return out


@router.get("/samples")
async def list_samples(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    existing = await _existing_sample_ids(db, current_user.id)
    return [_info(key, existing) for key in SAMPLES]


@router.post("/samples/{key}")
async def load_sample(
    key: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Add a built-in sample to the caller's workspace (idempotent)."""
    if key not in SAMPLES:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Unknown sample dataset.")

    meta = SAMPLES[key]
    existing = await _existing_sample_ids(db, current_user.id)
    created = meta["name"] not in existing

    if created:
        df = build_sample(key)
        user_dir = get_upload_dir() / str(current_user.id)
        user_dir.mkdir(parents=True, exist_ok=True)
        file_path = user_dir / f"{meta['name']}.csv"
        df.to_csv(file_path, index=False, encoding="utf-8-sig")
        dataset = Dataset(
            name=meta["name"],
            file_path=str(file_path),
            csv_data=file_path.read_text(encoding="utf-8-sig", errors="replace"),
            row_count=int(len(df)),
            column_count=int(df.shape[1]),
            user_id=current_user.id,
            created_at=datetime.now(timezone.utc).replace(tzinfo=None),
        )
        db.add(dataset)
        await db.commit()
        await db.refresh(dataset)
        existing[meta["name"]] = dataset.id

    info = _info(key, existing)
    return {"created": created, "sample": info, "dataset_id": info["dataset_id"]}
