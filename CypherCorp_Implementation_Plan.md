# CypherCorp — Phase-Wise Implementation Plan
### For execution in Google Antigravity (Gemini 3.7 Flash, high reasoning effort)

This plan turns the architecture review into 10 phases across 3 tracks. Each phase is sized to be **one Antigravity task/project session** — self-contained, verifiable, and low-blast-radius. Don't hand Antigravity this whole document at once; feed it one phase at a time.

---

## How to run this with Antigravity

- **One phase = one task session.** Give Antigravity the specific goal, the exact existing files it touches (paths below, from your own architecture doc), and the acceptance criteria — not the whole roadmap. Smaller, well-defined tasks verify correctly far more often than one large instruction.
- **Scope folder permissions per phase.** Phases 1–7 are backend-only (`backend/app/...`) — scope the agent's write access there. Only open `frontend/src/...` for phases that explicitly need UI changes (2, 5, 8, 9, 10).
- **Make tests part of "done."** Ask for tests alongside every change and a short verification summary before you review the diff. Antigravity is built around artifacts + verification results — use that; don't just accept "it should work."
- **Reasoning effort:** keep it on **high** for phases involving data-model changes, algorithm selection, or security logic (1, 3, 4, 6, 8) — where a wrong tradeoff is expensive to unwind. You can drop to a faster setting for mechanical/boilerplate phases (5's wiring, 9's connector scaffolding) to save time and tokens.
- **Sanity-check library APIs it proposes** (Optuna, SHAP, sqlglot, XGBoost/LightGBM versions, your Celery/RQ choice) against current docs before merging — normal practice with any coding agent, not specific to this one.
- **Do Track A first**, even though Track B (AI accuracy) is more exciting. Phases 4–10 all assume the storage/async foundation from Phases 1–3 is in place; building AutoML upgrades on top of the current synchronous, full-memory-load architecture just means redoing it later.

---

## Track A — Foundation (do this first)

### Phase 1: Object storage + DuckDB query layer
**Goal:** Stop loading full CSVs into memory for every operation; stop relying on local disk (breaks multi-instance deployment).

**Touches:** `backend/app/datasets/storage.py`, `data_ingestion.py`, `exporter.py`; new `backend/app/datasets/query_engine.py`

**Steps:**
1. Add an S3-compatible storage abstraction (works with real S3 or MinIO locally) behind the existing `storage.py` interface, so callers don't change.
2. On ingest, convert the sanitized data to Parquet (in addition to/instead of CSV) and write it to object storage.
3. Introduce DuckDB as the query engine: profiling (Phase 3 EDA), SQL Analyst execution, and AutoML data loading should query Parquet directly via DuckDB rather than `pd.read_csv()` into a full DataFrame.
4. Keep the existing `Dataset` DB metadata model as-is — only the file location and read path change.

**Acceptance criteria:**
- Existing ingestion/export tests pass unmodified against the new storage layer.
- A synthetic ~1–2GB CSV ingests and profiles without OOM on a small instance (test this explicitly — it's the point of the phase).
- No behavior change visible to the frontend.

**Sample Antigravity task brief:**
> Refactor dataset storage in `backend/app/datasets/` to write files to S3-compatible object storage instead of local disk, and store data as Parquet. Add a DuckDB-based query layer (`query_engine.py`) that profiling, SQL execution, and ML training read from instead of loading full Pandas DataFrames. Keep the existing `storage.py` function signatures so callers (`profiling/`, `sql/`, `ml/`) don't need changes yet. Write tests confirming a >1GB file ingests without loading fully into memory. Don't touch the frontend.

---

### Phase 2: Async job queue for heavy compute
**Goal:** AutoML training and ATSF forecasting currently appear to run inside the request/response cycle — this blocks under concurrent load and will time out on real datasets.

**Touches:** `backend/app/ml/trainer.py`, `agentic_forecaster.py`, `router.py`; new job queue infra; `frontend/src/pages/MlStudio.jsx`, `Forecast.jsx`

**Steps:**
1. Add Celery or RQ (pick one — RQ is simpler to operate if you don't already need Celery's full feature set) + Redis.
2. Wrap `trainer.py`'s benchmarking loop and `agentic_forecaster.py`'s execution phase as background jobs.
3. Add a job status model + endpoint (`GET /jobs/{id}`), returning `queued | running | done | failed` and progress if available.
4. Update `MlStudio.jsx` and `Forecast.jsx` to kick off a job and poll (or use a websocket) instead of waiting on the HTTP response.

**Acceptance criteria:**
- Starting a training run returns immediately with a `job_id`.
- 5 concurrent training jobs complete without blocking each other or the API.
- Frontend shows progress instead of a blocking spinner.

---

### Phase 3: Harden the SQL sandbox
**Goal:** Replace the keyword-denylist validator (bypassable) with real AST validation; add a self-correction retry loop.

**Touches:** `backend/app/sql/sql_validator.py`, `sql_generator.py`

**Steps:**
1. Replace string/keyword matching in `sql_validator.py` with `sqlglot`-based AST parsing: allow only `SELECT` statement types, reject any DDL/DML node regardless of casing/comments/encoding tricks.
2. Enforce read-only at the DB connection level (separate read-only role/user), not just in application code.
3. Enforce row limits by rewriting the parsed AST (add `LIMIT`), not by string injection.
4. In `sql_generator.py`, add one retry: execute the generated query, and on failure feed the error back to the LLM for a single correction attempt before surfacing an error to the user.

**Acceptance criteria:**
- A test suite of SQL injection payloads (comment tricks, stacked queries, case variation, encoded keywords) is 100% blocked.
- A set of intentionally malformed test queries resolves correctly via the one-retry self-correction loop.

---

## Track B — AI/ML Accuracy

### Phase 4: AutoML upgrade (biggest accuracy lever)
**Goal:** Add gradient boosting libraries that outperform sklearn's defaults on tabular business data, plus real hyperparameter search, plus correct CV for time-ordered data.

**Touches:** `backend/app/ml/trainer.py`, `evaluator.py`

**Steps:**
1. Add XGBoost and LightGBM to both the classification and regression rosters alongside the existing sklearn models.
2. Wrap the current 3-fold CV benchmarking with Optuna: a real (if bounded — e.g. 20–30 trial) hyperparameter search per candidate model, not just default-config comparison.
3. Detect time-ordered datasets (a datetime column used as index/sort key) and switch to `TimeSeriesSplit` / walk-forward CV instead of standard k-fold for those — plain k-fold leaks future rows into training folds on temporal data.
4. Add class-imbalance handling for classification: `class_weight='balanced'` as the default, with SMOTE as an opt-in.

**Acceptance criteria:**
- Benchmark accuracy on 3–5 representative sample datasets (e.g. churn, sales regression, a fraud-like imbalanced set) before/after — document the lift.
- Time-series-flagged datasets provably use walk-forward CV (add a test asserting no future leakage).

---

### Phase 5: Explainability layer
**Goal:** Business users need "why," not just a prediction — this is what earns trust in model output.

**Touches:** `backend/app/ml/evaluator.py`; new explanation endpoint; `frontend/src/pages/MlStudio.jsx`

**Steps:**
1. Integrate SHAP into `evaluator.py` — compute global feature importance after training, and per-prediction SHAP values on the instant-inference endpoint.
2. Return this as a structured payload (`{feature, importance, direction}[]`) from the training and prediction endpoints.
3. Add a panel in `MlStudio.jsx` visualizing global importance (bar chart) and per-prediction explanation.

**Acceptance criteria:**
- Every trained model returns a SHAP-based explanation artifact.
- UI renders both global importance and a single prediction's explanation.

---

### Phase 6: Forecasting upgrade + narrative fact-check
**Goal:** One fixed regressor doesn't fit every business's seasonality; and the Reporter Agent's prose can misstate numbers even though the underlying math is deterministic.

**Touches:** `backend/app/ml/forecaster.py`, `agentic_forecaster.py`

**Steps:**
1. In the Execution Engine, backtest Prophet, a gradient-boosted regressor (with lag features, as now), and exponential smoothing per dataset using walk-forward validation; select the winner by backtested error (MAPE/RMSE), not a fixed default.
2. In the Reporter Agent step, add a post-generation validation pass: extract every number the LLM states in the executive narrative and cross-check it against the actual computed deltas/values before returning the response. Flag or regenerate on mismatch.

**Acceptance criteria:**
- Backtested error is logged per algorithm choice per dataset (so you can audit why a model was picked).
- A test harness with intentionally-injected wrong numbers in a mock LLM response is caught by the fact-check pass 100% of the time.

---

### Phase 7: Semantic/metrics layer
**Goal:** Stop the LLM from re-guessing business terminology (revenue, churn, MRR) on every request.

**Touches:** new `backend/app/semantics/`; `sql/sql_generator.py`; `ml/agentic_forecaster.py` (Curator Agent)

**Steps:**
1. New model: `Metric(name, expression, synonyms, workspace_id)` — admins define e.g. `"revenue" → SUM(order_total)` once.
2. Before generating SQL or parsing a natural-language forecasting request, resolve any metric names against this glossary and inject the resolved expression into the LLM prompt context.
3. Add a simple admin UI (can piggyback on `Settings.jsx`) to manage the glossary.

**Acceptance criteria:**
- A natural-language query referencing a custom-defined metric resolves to the admin-defined expression, not an LLM guess.

---

## Track C — Enterprise/Business Readiness

### Phase 8: Organization/team multi-tenancy + RBAC
**Goal:** Current isolation is per-user (`user_id == current_user.id`); real businesses need shared workspaces with roles.

**Touches:** `backend/app/auth/`; new `Organization`, `Membership`, `Workspace` models; every router currently checking `user_id`

**Steps:**
1. Add `Organization`, `Workspace`, and `Membership(user_id, workspace_id, role)` models. Migrate `Dataset`/model ownership from `user_id` to `workspace_id`.
2. Replace all `user_id == current_user.id` checks with a workspace-scoped permission check (`Admin | Analyst | Viewer`).
3. Add an invite flow (invite by email into a workspace with a role).
4. Write a migration script for existing single-user data (each existing user gets a default personal workspace).

**Acceptance criteria:**
- A role × action test matrix (can a Viewer export? train a model? invite others?) passes for every endpoint.
- Existing single-user accounts migrate cleanly with no data loss.

**Note:** do this *before* you have real paying customers if at all possible — it's a much bigger migration once there's live production data tied to individual `user_id`s.

---

### Phase 9: Live data connectors
**Goal:** File-upload-only is an adoption ceiling. Businesses want this pointed at where their data already lives.

**Touches:** new `backend/app/connectors/`; `datasets/router.py`

**Steps:**
1. Define a connector interface: `fetch_schema()`, `fetch_data(cursor=None)` returning an incremental cursor for future syncs.
2. Implement a read-only Postgres/MySQL connector first (most universally useful).
3. Implement one SaaS connector as proof of concept (Stripe is a good first choice — clean API, common business use case).
4. Add a scheduler (APScheduler or Celery beat, reusing Phase 2's queue) for periodic incremental sync.

**Acceptance criteria:**
- A connected external Postgres table appears as a "live dataset" and a scheduled sync pulls only new/changed rows.

---

### Phase 10: Governance — PII detection, audit log, alerting
**Goal:** Compliance trust and proactive (not just on-demand) decision support.

**Touches:** `datasets/data_ingestion.py` (PII scan step); new `backend/app/audit/`; new `backend/app/alerts/`

**Steps:**
1. Add a PII scan on ingest: regex-based detection for emails, phone numbers, SSNs, card numbers at minimum; flag columns and offer redaction/masking as an ingest option.
2. Add an `AuditLog` model + middleware logging query execution, exports, and model training with user/workspace/timestamp.
3. Add a simple threshold-based alert rule engine (`if metric X changes by Y% → notify`) with email and/or Slack webhook delivery.

**Acceptance criteria:**
- Seeded test PII (fake emails/SSNs in a test CSV) is flagged on ingest.
- Audit log captures a full test session's query/export/train actions.
- A seeded threshold breach fires exactly one alert to the configured channel.

---

## Suggested sequencing

| Weeks | Phases | Why |
|---|---|---|
| 1–3 | 1, 2 | Nothing else scales without this |
| 3–4 | 3 | Security fix, cheap and isolated — do it early |
| 4–6 | 4, 5 | Highest-visible accuracy + trust win |
| 6–8 | 6, 7 | Forecasting quality + fixes LLM guessing |
| 8–11 | 8 | Bigger migration — start before real customer data piles up |
| 11–13 | 9 | First real adoption unlock |
| 13–14 | 10 | Needed before selling into anything regulated |

Phases within a track can be reordered if something (e.g. a customer conversation) makes one more urgent — the dependency that actually matters is **Track A before everything else**.
