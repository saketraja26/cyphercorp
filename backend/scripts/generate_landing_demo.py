"""Generate the numbers shown by the landing-page scroll stages.

The rule for the landing animations is that every one shows something the product really
does. So instead of hand-writing figures, this script runs the real pipeline (data-quality
analysis, the read-only SQL engine, the AutoML trainer) on the built-in churn sample and
writes the results to frontend/src/data/landingDemo.json.

Usage (from the repo root):
    python backend/scripts/generate_landing_demo.py
Re-run it whenever the sample data or the pipelines change.
"""
import json
import sys
import tempfile
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))

import numpy as np  # noqa: E402

from app.datasets.samples import SAMPLES, build_sample  # noqa: E402
from app.ml import trainer  # noqa: E402
from app.profiling.data_quality import analyze_data_quality  # noqa: E402
from app.sql.sql_engine import execute_sql_query  # noqa: E402

OUT = BACKEND.parent / "frontend" / "src" / "data" / "landingDemo.json"

SQL_QUESTION = "Which contract type churns the most?"
SQL_QUERY = (
    'SELECT contract_type, ROUND(100.0 * AVG(CASE WHEN churned = \'Yes\' THEN 1 ELSE 0 END), 1) '
    "AS churn_rate_pct FROM dataset GROUP BY contract_type ORDER BY churn_rate_pct DESC"
)


AUDIENCES = [
    {
        "key": "founder",
        "label": "Founder",
        "who": "You run the business and live in spreadsheets. You need answers, not a data team.",
        "sample": "sales",
        "question": "Which region earns the least revenue?",
        "sql": (
            "SELECT region, ROUND(SUM(revenue), 0) AS total_revenue FROM dataset "
            "GROUP BY region ORDER BY total_revenue ASC"
        ),
    },
    {
        "key": "analyst",
        "label": "Analyst",
        "who": "You are asked a new question every day and the export is never clean.",
        "sample": "churn",
        "question": "Is churn higher for customers inactive 60+ days?",
        "sql": (
            "SELECT CASE WHEN days_since_last_login >= 60 THEN 'Inactive 60+ days' ELSE 'Active' END AS segment, "
            "ROUND(100.0 * AVG(CASE WHEN churned = 'Yes' THEN 1 ELSE 0 END), 1) AS churn_rate_pct, "
            "COUNT(*) AS customers FROM dataset GROUP BY segment ORDER BY churn_rate_pct DESC"
        ),
    },
    {
        "key": "student",
        "label": "Student",
        "who": "You are learning data work and want to see how an answer is found, not just the answer.",
        "sample": "hr",
        "question": "Do people who work more overtime leave more often?",
        "sql": (
            "SELECT CASE WHEN overtime_hours > 10 THEN 'Over 10 h overtime' ELSE '10 h or less' END AS overtime, "
            "ROUND(100.0 * AVG(CASE WHEN left_company = 'Yes' THEN 1 ELSE 0 END), 1) AS left_pct, "
            "COUNT(*) AS employees FROM dataset GROUP BY overtime ORDER BY left_pct DESC"
        ),
    },
]


def _answer(key: str, rows: list[dict]) -> str:
    """Plain-English answer composed from the real result rows (no AI involved)."""
    if key == "founder":
        low, high = rows[0], rows[-1]
        gap = (1 - low["total_revenue"] / high["total_revenue"]) * 100
        return (
            f"{low['region']} earns the least: ${low['total_revenue']:,.0f}, "
            f"{gap:.0f}% below {high['region']}, the top region."
        )
    if key == "analyst":
        top, other = rows[0], rows[1]
        verdict = "Yes." if top["churn_rate_pct"] > other["churn_rate_pct"] else "No."
        return (
            f"{verdict} {top['segment']} customers churn at {top['churn_rate_pct']}% versus "
            f"{other['churn_rate_pct']}% for the rest, {top['churn_rate_pct'] / other['churn_rate_pct']:.1f}x as often."
        )
    top, other = rows[0], rows[1]
    verdict = "Yes." if top["left_pct"] > other["left_pct"] else "No."
    return (
        f"{verdict} {top['left_pct']}% of people with {top['overtime'].lower()} left, "
        f"versus {other['left_pct']}% of the rest."
    )


def build_audiences(work: Path) -> list[dict]:
    out = []
    for a in AUDIENCES:
        meta = SAMPLES[a["sample"]]
        csv = work / f"{meta['name']}.csv"
        build_sample(a["sample"]).to_csv(csv, index=False)
        res = execute_sql_query(str(csv), a["sql"])
        out.append(
            {
                "key": a["key"],
                "label": a["label"],
                "who": a["who"],
                "sample": a["sample"],
                "dataset": meta["name"],
                "question": a["question"],
                "sql": a["sql"].replace("FROM dataset", f"FROM {meta['name']}"),
                "executed_sql": res["sql"],
                "columns": res["columns"],
                "rows": res["rows"],
                "answer": _answer(a["key"], res["rows"]),
            }
        )
    return out



def main() -> None:
    meta = SAMPLES["churn"]
    df = build_sample("churn")
    work = Path(tempfile.mkdtemp(prefix="cc_landing_"))
    csv = work / f"{meta['name']}.csv"
    df.to_csv(csv, index=False)

    # 1. Analysis: the real health score, missing-data audit and IQR outliers
    quality = analyze_data_quality(str(csv))
    missing = sorted(
        (
            {"column": c["name"] if "name" in c else c.get("column"), "pct": c["missing_percentage"]}
            for c in quality["columns"]
            if c.get("missing_percentage", 0) > 0
        ),
        key=lambda x: -x["pct"],
    )
    # a strip of real values from the column with the most IQR outliers
    best = None
    for col in df.select_dtypes("number").columns:
        s = df[col].dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if iqr <= 0:
            continue
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((s < lo) | (s > hi)).sum())
        if best is None or n_out > best[1]:
            best = (col, n_out, lo, hi)
    col, n_out, lo, hi = best
    rng = np.random.default_rng(4)
    s = df[col].dropna()
    outliers = s[(s < lo) | (s > hi)]
    normal = s[(s >= lo) & (s <= hi)]
    take_out = outliers.sample(min(len(outliers), 7), random_state=1)
    take_norm = normal.sample(53, random_state=1)
    strip = [{"v": float(v), "outlier": False} for v in take_norm] + [
        {"v": float(v), "outlier": True} for v in take_out
    ]
    rng.shuffle(strip)

    analysis = {
        "dataset": meta["name"],
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "health_score": quality["health_score"],
        "missing": missing,
        "strip": {
            "column": col,
            "lower": float(lo),
            "upper": float(hi),
            "outlier_count": n_out,
            "points": strip,
            "min": float(s.min()),
            "max": float(s.max()),
        },
    }

    # 2. SQL: run the question's query through the real read-only engine
    res = execute_sql_query(str(csv), SQL_QUERY)
    sql = {
        "question": SQL_QUESTION,
        "sql": SQL_QUERY.replace("FROM dataset", f"FROM {meta['name']}"),
        "executed_sql": res["sql"],
        "columns": res["columns"],
        "rows": res["rows"],
        "execution_time_ms": res["execution_time_ms"],
    }

    # 3. AutoML: the real leaderboard for predicting churn
    trainer.MODELS_DIR = work / "models"
    trainer.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    result = trainer.train_automl_pipeline(str(csv), meta["suggested_target"], dataset_id=0)
    board = result["leaderboard"]
    print("leaderboard sample entry:", json.dumps(board[0], default=str)[:400], file=sys.stderr)

    automl = {
        "target": meta["suggested_target"],
        "problem_type": result["problem_type"],
        "champion": result["best_model_name"],
        "leaderboard": board,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"analysis": analysis, "sql": sql, "automl": automl, "audiences": build_audiences(work)}, indent=2, default=str), encoding="utf-8")
    print(f"wrote {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
