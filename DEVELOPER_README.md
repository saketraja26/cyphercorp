# CypherCorp — Developer Reference Guide

> **Complete internal technical documentation for developers working on the CypherCorp AI Data Intelligence & AutoML Platform.**

---

## Table of Contents

- [1. Project Purpose & Vision](#1-project-purpose--vision)
- [2. High-Level Architecture](#2-high-level-architecture)
- [3. Technology Stack](#3-technology-stack)
- [4. Repository Layout (Full Index)](#4-repository-layout-full-index)
- [5. Backend Deep Dive](#5-backend-deep-dive)
  - [5.1 Application Entrypoint](#51-application-entrypoint)
  - [5.2 Configuration & Environment](#52-configuration--environment)
  - [5.3 Database Layer](#53-database-layer)
  - [5.4 ORM Models](#54-orm-models)
  - [5.5 Authentication & Security](#55-authentication--security)
  - [5.6 Dataset Management](#56-dataset-management)
  - [5.7 Data Profiling & EDA](#57-data-profiling--eda)
  - [5.8 Natural Language SQL Engine](#58-natural-language-sql-engine)
  - [5.9 AutoML Engine](#59-automl-engine)
  - [5.10 Forecasting Engine](#510-forecasting-engine)
  - [5.11 Data Cleaning Pipeline](#511-data-cleaning-pipeline)
  - [5.12 AI/LLM Service](#512-aillm-service)
  - [5.13 Semantic Metrics Layer](#513-semantic-metrics-layer)
  - [5.14 External Database Connectors](#514-external-database-connectors)
  - [5.15 Background Job Queue](#515-background-job-queue)
  - [5.16 Alert Engine](#516-alert-engine)
  - [5.17 Admin Panel](#517-admin-panel)
- [6. Frontend Deep Dive](#6-frontend-deep-dive)
  - [6.1 App Shell & Routing](#61-app-shell--routing)
  - [6.2 Pages](#62-pages)
  - [6.3 Reusable Components](#63-reusable-components)
  - [6.4 API Service Layer](#64-api-service-layer)
  - [6.5 Styling & Design System](#65-styling--design-system)
- [7. API Endpoints Reference](#7-api-endpoints-reference)
- [8. Data Flow Diagrams](#8-data-flow-diagrams)
- [9. Testing](#9-testing)
- [10. Deployment](#10-deployment)
- [11. Environment Variables](#11-environment-variables)
- [12. Development Workflow](#12-development-workflow)

---

## 1. Project Purpose & Vision

**CypherCorp** is an enterprise-grade, AI-powered Data Intelligence & AutoML platform designed to democratize data science for business analysts and data engineers. It provides a unified workspace where users can:

1. **Upload, clean, and prepare datasets** — Multi-format ingestion (CSV, Excel, Parquet, JSON) with production-grade automated & customized data-cleaning pipelines including missing value imputation, outlier remediation, categorical encoding, and column-level overrides.

2. **Perform Automated Exploratory Data Analysis (EDA)** — Instant statistical profiling, correlation matrices, IQR-based anomaly detection, data health scoring, and AI-generated natural language insights.

3. **Query data using natural language** — A Natural Language SQL Analyst that converts plain English business questions into secure, read-only SQL queries. Powered by LLM (OpenAI GPT / Google Gemini) with semantic metrics glossary resolution and query safety validation.

4. **Train and benchmark ML models** — A Multi-Model AutoML Studio that automatically preprocesses features, benchmarks 10+ candidate algorithms (Random Forest, Gradient Boosting, XGBoost, LightGBM, Extra Trees, etc.), produces model leaderboards with cross-validation, and offers a live inference sandbox with SHAP explainability.

5. **Forecast time-series data** — Both classical (Prophet) and ML-based (GradientBoosting, RandomForest) time-series forecasting with an Agentic Forecaster that uses LLMs to plan, execute, and narrate multi-scenario forecasts with business recommendations.

6. **Connect to live external databases** — PostgreSQL, MySQL, and SQLite connectors for incremental data synchronization.

7. **Govern and administer** — Role-based access control (RBAC), workspace/organization isolation, admin dashboard with platform metrics, user management, and audit logging.

---

## 2. High-Level Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                    FRONTEND (React + Vite)                    │
│  Landing │ Login │ Dashboard │ DataStudio │ Analysis │ SQL    │
│  MlStudio │ Forecast │ Settings │ AdminDashboard             │
│                                                              │
│  ┌────────────────────────────────────────────────────────┐  │
│  │              Axios API Client (api.js)                 │  │
│  │     JWT Bearer Token · Response Interceptors · Cache   │  │
│  └─────────────────────────┬──────────────────────────────┘  │
└────────────────────────────┼─────────────────────────────────┘
                             │ HTTP/REST (JSON)
                             ▼
┌──────────────────────────────────────────────────────────────┐
│                  BACKEND (FastAPI + Uvicorn)                  │
│                                                              │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌────────────┐  │
│  │   Auth   │  │ Datasets │  │   SQL    │  │  ML/AutoML │  │
│  │  Router  │  │  Router  │  │  Router  │  │   Router   │  │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └─────┬──────┘  │
│       │             │             │               │          │
│  ┌────┴─────────────┴─────────────┴───────────────┴──────┐  │
│  │            Core Services & Engines                     │  │
│  │  Profiler · DataCleaner · Trainer · Forecaster         │  │
│  │  SQLGenerator · AIService · AgenticForecaster          │  │
│  │  JobManager · AlertEngine · Connectors                 │  │
│  └───────────────────────┬───────────────────────────────┘  │
│                          │                                   │
│  ┌───────────────────────┴───────────────────────────────┐  │
│  │     SQLAlchemy Async ORM (PostgreSQL / SQLite)         │  │
│  │     DuckDB (In-Memory SQL Query Execution)             │  │
│  │     File Storage (uploads/{user_id}/)                  │  │
│  └───────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────┘
                             │
                    ┌────────┴────────┐
                    │  External LLMs  │
                    │  OpenAI / Gemini│
                    └─────────────────┘
```

---

## 3. Technology Stack

### Backend
| Technology | Purpose |
|---|---|
| **FastAPI** (>=0.110) | Async Python web framework, auto-generated OpenAPI docs |
| **Uvicorn** | ASGI server |
| **SQLAlchemy** (>=2.0) + **SQLModel** | Async ORM for PostgreSQL and SQLite |
| **asyncpg** / **aiosqlite** | Async database drivers |
| **DuckDB** | In-memory columnar SQL engine for dataset queries |
| **Pandas** (>=2.2) / **NumPy** (>=1.26) | Data manipulation and analysis |
| **scikit-learn** (>=1.4) | ML models, preprocessing, evaluation |
| **XGBoost** (>=2.0) / **LightGBM** (>=4.0) | Gradient boosted tree ensembles |
| **statsmodels** (>=0.14) | Statistical time-series decomposition |
| **Prophet** (optional) | Facebook's additive time-series forecasting |
| **Optuna** (>=3.6) | Hyperparameter optimization |
| **imbalanced-learn** (>=0.12) | Class-imbalance handling (SMOTE) |
| **SHAP** (optional) | Model explainability |
| **google-generativeai** / **openai** | LLM API clients |
| **python-jose** / **passlib** / **bcrypt** | JWT authentication and password hashing |
| **Alembic** | Database schema migrations |

### Frontend
| Technology | Purpose |
|---|---|
| **React** (19.x) | UI component framework |
| **Vite** (8.x) | Build tool and dev server |
| **React Router DOM** (7.x) | Client-side routing |
| **Axios** (1.x) | HTTP client with interceptors |
| **Lucide React** | Icon library |
| **Vanilla CSS** | Custom design system (no Tailwind) |

### Deployment
| Technology | Purpose |
|---|---|
| **Render** | Backend hosting (render.yaml) |
| **Vercel** | Frontend hosting (vercel.json) |

---

## 4. Repository Layout (Full Index)

```
cyphercorp/
│
├── README.md                              # User-facing project overview
├── DEVELOPER_README.md                    # THIS FILE — full developer guide
├── CypherCorp_Implementation_Plan.md      # Original implementation roadmap
├── pytest.ini                             # Pytest configuration (test paths, exclusions)
├── render.yaml                            # Render.com deployment manifest
├── package-lock.json                      # Root lock file
├── .gitignore                             # Git exclusions
│
├── backend/                               # ═══ FASTAPI BACKEND APPLICATION ═══
│   ├── .env                               # Local environment variables (gitignored)
│   ├── .env.example                       # Environment variable template
│   ├── requirements.txt                   # Python dependencies
│   ├── runtime.txt                        # Python runtime version for deployment
│   ├── alembic.ini                        # Alembic migration configuration
│   ├── alembic/                           # Database migration scripts
│   ├── models_store/                      # Serialized trained ML model files (.joblib)
│   ├── uploads/                           # Per-user uploaded dataset files
│   ├── scripts/                           # Utility/maintenance scripts
│   ├── uvicorn.log                        # Server log output
│   ├── tests/                             # Backend-specific unit tests
│   │   ├── test_agentic_forecaster.py     # Agentic forecaster pipeline tests
│   │   ├── test_customized_cleaning_v2.py # Customized data cleaning validation tests
│   │   └── test_pipeline_features.py      # Cleaning pipeline feature tests
│   │
│   └── app/                               # ── APPLICATION SOURCE CODE ──
│       ├── __init__.py
│       ├── main.py                        # FastAPI app factory, CORS, lifespan, router registration
│       ├── config.py                      # Pydantic Settings (env vars, API keys, DB URL)
│       │
│       ├── database/                      # Database connection & session management
│       │   ├── __init__.py
│       │   └── database.py                # AsyncSession engine, Base declarative, get_db dependency
│       │
│       ├── models/                        # SQLAlchemy ORM models
│       │   ├── __init__.py                # Re-exports all models
│       │   ├── user.py                    # User model (id, name, email, password_hash)
│       │   ├── dataset.py                 # Dataset model (id, name, user_id, file_path, csv_data)
│       │   ├── admin_settings.py          # AdminSettings model (active LLM provider/model config)
│       │   ├── audit.py                   # AuditLog model (action tracking)
│       │   ├── experiment.py              # Experiment model (ML experiment metadata)
│       │   ├── metric.py                  # Metric model (semantic metrics glossary definitions)
│       │   ├── ml_model.py                # MLModel model (trained model metadata)
│       │   ├── query_history.py           # QueryHistory model (SQL query audit trail)
│       │   └── workspace.py               # Organization, Workspace, Membership (RBAC)
│       │
│       ├── auth/                          # Authentication & authorization
│       │   ├── router.py                  # /auth/* endpoints (register, login, Google OAuth, profile)
│       │   ├── dependencies.py            # get_current_user JWT dependency extractor
│       │   ├── security.py                # JWT token creation, password hashing (bcrypt)
│       │   └── schemas.py                 # Pydantic request/response schemas
│       │
│       ├── datasets/                      # Dataset ingestion, storage, cleaning, querying
│       │   ├── __init__.py
│       │   ├── router.py                  # /datasets/* endpoints (CRUD, upload, clean, profile, restore)
│       │   ├── api_v1.py                  # /api/v1/datasets/* (public API versioned endpoints)
│       │   ├── data_ingestion.py          # Multi-format file parser (CSV, Excel, Parquet, JSON)
│       │   ├── storage.py                 # File storage, path resolution, ensure_dataset_file()
│       │   ├── query_engine.py            # DuckDB-powered dataset querying & profiling
│       │   └── exporter.py                # Dataset export (CSV, Excel, Parquet, JSON streaming)
│       │
│       ├── profiling/                     # Automated EDA & data profiling engine
│       │   ├── __init__.py
│       │   ├── profiler.py                # Core CSV/Parquet profiler (DuckDB + Pandas fallback)
│       │   ├── statistics.py              # Statistical analysis (distribution, skewness, kurtosis)
│       │   ├── data_quality.py            # Data quality health scoring (completeness, uniqueness)
│       │   ├── insights.py                # Automated insight generation (anomalies, patterns)
│       │   ├── identifiers.py             # Column role detection (ID, UUID, categorical, numeric)
│       │   └── visualizations.py          # Chart data generation (histograms, scatter, box plots)
│       │
│       ├── sql/                           # Natural Language → SQL engine
│       │   ├── __init__.py
│       │   ├── router.py                  # /sql/* endpoints (query, explain, history)
│       │   ├── sql_generator.py           # LLM-powered NL→SQL translation (Gemini/OpenAI)
│       │   ├── sql_engine.py              # Secure DuckDB SQL execution sandbox
│       │   └── sql_validator.py           # SQL safety validation (read-only enforcement)
│       │
│       ├── ml/                            # AutoML & Machine Learning engine
│       │   ├── __init__.py
│       │   ├── router.py                  # /datasets/{id}/ml/* endpoints (train, predict, leaderboard)
│       │   ├── preprocessor.py            # Feature engineering, target detection, train/test split
│       │   ├── trainer.py                 # Multi-model AutoML benchmark trainer (10+ algorithms)
│       │   ├── predictor.py               # Live inference from serialized models
│       │   ├── evaluator.py               # SHAP explainability & feature importance
│       │   ├── forecaster.py              # Classical time-series forecasting (Prophet, ML regressors)
│       │   ├── agentic_forecaster.py      # LLM-agentic multi-scenario forecasting pipeline
│       │   └── data_cleaner.py            # Production data-cleaning pipeline (automated + customized)
│       │
│       ├── ai/                            # AI/LLM integration service
│       │   ├── __init__.py
│       │   └── service.py                 # LLM prompt builder, multi-model fallback (Gemini/OpenAI)
│       │
│       ├── semantics/                     # Semantic metrics layer
│       │   ├── router.py                  # /semantics/* endpoints (metrics CRUD)
│       │   └── service.py                 # Metric glossary resolver for SQL generation
│       │
│       ├── connectors/                    # External database connectors
│       │   ├── base.py                    # BaseConnector abstract interface
│       │   ├── relational.py              # PostgreSQL/MySQL/SQLite read-only connector
│       │   ├── router.py                  # /connectors/* endpoints (test, sync)
│       │   ├── scheduler.py               # Incremental sync scheduler
│       │   └── stripe_connector.py        # Stripe API data connector (payments, invoices)
│       │
│       ├── jobs/                          # Background job execution
│       │   ├── queue.py                   # JobManager (Redis/RQ or in-memory ThreadPool fallback)
│       │   └── router.py                  # /jobs/* endpoints (status polling)
│       │
│       ├── alerts/                        # Notification & alerting engine
│       │   └── engine.py                  # Slack webhook + SMTP email alert dispatchers
│       │
│       └── admin/                         # Admin panel backend
│           ├── __init__.py
│           ├── router.py                  # /admin/* endpoints (users, metrics, settings, audit)
│           ├── dependencies.py            # Admin-only auth dependency (separate from user auth)
│           └── schemas.py                 # Admin Pydantic schemas
│
├── frontend/                              # ═══ REACT + VITE FRONTEND ═══
│   ├── .env                               # Local frontend env (VITE_API_URL, VITE_GOOGLE_CLIENT_ID)
│   ├── .env.example                       # Frontend env template
│   ├── package.json                       # Node dependencies & scripts
│   ├── package-lock.json                  # Lockfile
│   ├── vite.config.js                     # Vite build configuration
│   ├── vercel.json                        # Vercel deployment config (SPA rewrites)
│   ├── eslint.config.js                   # ESLint configuration
│   ├── index.html                         # HTML shell (meta tags, Google OAuth script, manifest)
│   ├── public/                            # Static assets (icons, logos, manifest)
│   ├── dist/                              # Production build output
│   │
│   └── src/
│       ├── main.jsx                       # React DOM root render
│       ├── App.jsx                        # App shell: BrowserRouter, public/protected routes
│       ├── App.css                        # App-level layout styles
│       ├── index.css                      # CSS reset and base imports
│       │
│       ├── pages/                         # ── PAGE COMPONENTS ──
│       │   ├── Landing.jsx                # Public marketing homepage & feature showcase
│       │   ├── Login.jsx                  # User authentication (email/password + Google OAuth)
│       │   ├── Dashboard.jsx              # Main analytics dashboard with dataset overview cards
│       │   ├── Datasets.jsx               # Dataset list view with upload & management
│       │   ├── DataStudio.jsx             # Data cleaning workspace (automated + customized mode)
│       │   ├── Analysis.jsx               # Automated EDA page (profiling, charts, AI insights)
│       │   ├── SqlAnalyst.jsx             # Natural Language SQL query interface
│       │   ├── MlStudio.jsx               # AutoML training, leaderboard, & inference sandbox
│       │   ├── Forecast.jsx               # Time-series forecasting & agentic scenario analysis
│       │   ├── Settings.jsx               # User account & workspace settings
│       │   ├── AdminLogin.jsx             # Admin authentication page
│       │   └── AdminDashboard.jsx         # Admin panel (user mgmt, platform metrics, settings)
│       │
│       ├── components/                    # ── REUSABLE COMPONENTS ──
│       │   ├── Header.jsx                 # Top navigation bar with user menu & notifications
│       │   ├── Sidebar.jsx                # Left navigation sidebar with route links
│       │   ├── SEOHead.jsx                # Dynamic <head> meta tag manager for SEO
│       │   ├── CorrelationHeatmap.jsx     # Interactive correlation matrix visualization
│       │   └── TargetSelectDropdown.jsx   # ML target variable selector with smart recommendations
│       │
│       ├── services/
│       │   └── api.js                     # Axios instance, interceptors, all API function exports
│       │
│       └── styles/
│           └── global.css                 # Complete design system (142KB): themes, components, layouts
│
├── tests/                                 # ═══ INTEGRATION & UNIT TESTS ═══
│   ├── test_api_endpoints.py              # REST API endpoint integration tests
│   ├── test_eda_engine.py                 # EDA profiling engine tests
│   ├── test_ml_engine.py                  # AutoML trainer & preprocessor tests
│   ├── test_sql_engine.py                 # SQL generation & execution tests
│   ├── test_phase1_query_engine.py        # DuckDB query engine tests
│   ├── test_phase2_async_jobs.py          # Background job queue tests
│   ├── test_phase3_sql_sandbox.py         # SQL sandbox safety tests
│   ├── test_phase4_automl_upgrade.py      # AutoML benchmark upgrade tests
│   ├── test_phase5_shap_explainability.py # SHAP feature importance tests
│   ├── test_phase6_forecasting_upgrade.py # Forecasting pipeline tests
│   ├── test_phase7_semantics.py           # Semantic metrics layer tests
│   ├── test_phase8_workspace_rbac.py      # Workspace & RBAC tests
│   ├── test_phase9_connectors.py          # External database connector tests
│   └── test_phase10_governance.py         # Audit log & governance tests
│
├── models_store/                          # Persisted trained model artifacts (.joblib)
├── uploads/                               # Root-level dataset file storage
└── docs/                                  # Documentation directory (extensible)
```

---

## 5. Backend Deep Dive

### 5.1 Application Entrypoint

**File:** `backend/app/main.py`

- Creates the `FastAPI` application instance with lifespan context manager.
- On startup (`lifespan`): auto-creates all SQLAlchemy tables via `Base.metadata.create_all`, and applies auto-migration for `csv_data` and `ai_analysis_data` columns.
- Registers CORS middleware allowing `localhost:5173`, `localhost:3000`, Vercel deployments, and custom `CORS_ORIGINS` env origins.
- Adds security headers middleware (`Cross-Origin-Opener-Policy: same-origin-allow-popups` for Google OAuth popup support).
- Registers all 9 routers: `auth`, `datasets`, `sql`, `ml`, `admin`, `api_v1`, `jobs`, `semantics`, `connectors`.
- Provides `/` root info endpoint and `/health` database connectivity check.

### 5.2 Configuration & Environment

**File:** `backend/app/config.py`

Uses `pydantic-settings` (`BaseSettings`) to load configuration from `.env` files:

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | `sqlite+aiosqlite:///./cyphercorp.db` | Async database connection string |
| `OPENAI_API_KEY` | `""` | OpenAI API key for GPT models |
| `OPENAI_MODEL` | `gpt-4.1-mini` | OpenAI model identifier |
| `GEMINI_API_KEY` | `""` | Google Gemini API key |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model identifier |
| `GOOGLE_CLIENT_ID` | `""` | Google OAuth2 client ID |
| `ADMIN_USERNAME` | `""` | Admin panel username |
| `ADMIN_PASSWORD` | `""` | Admin panel password |

### 5.3 Database Layer

**File:** `backend/app/database/database.py`

- Creates an `AsyncEngine` from `DATABASE_URL` using `create_async_engine`.
- Provides `async_sessionmaker` for creating `AsyncSession` instances.
- Exports `get_db` dependency for FastAPI route injection.
- Exports `Base` declarative base class for all ORM models.
- Supports both **PostgreSQL** (via `asyncpg`) and **SQLite** (via `aiosqlite`) backends.

### 5.4 ORM Models

**Directory:** `backend/app/models/`

| Model | Table | Key Fields | Purpose |
|---|---|---|---|
| `User` | `users` | id, name, email, password_hash, created_at | User accounts |
| `Dataset` | `datasets` | id, name, user_id, row_count, column_count, file_path, csv_data, ai_analysis_data | Uploaded dataset metadata & cached content |
| `AdminSettings` | `admin_settings` | id, active_provider, active_model | Admin-configurable LLM provider/model |
| `AuditLog` | `audit_log` | id, user_id, action, details, created_at | Action audit trail |
| `Experiment` | `experiments` | id, dataset_id, target_column, metrics | ML experiment tracking |
| `Metric` | `metrics` | id, name, expression, synonyms, description | Semantic metrics glossary |
| `MLModel` | `ml_models` | id, name, file_path, algorithm, metrics | Trained model registry |
| `QueryHistory` | `query_history` | id, user_id, dataset_id, question, sql, result | SQL query audit log |
| `Organization` | `organizations` | id, name | Multi-tenant organizations |
| `Workspace` | `workspaces` | id, name, organization_id, owner_user_id | Isolated workspaces |
| `Membership` | `memberships` | id, user_id, workspace_id, role | RBAC role assignments (admin/analyst/viewer) |

### 5.5 Authentication & Security

**Directory:** `backend/app/auth/`

| File | Purpose |
|---|---|
| `router.py` | `/auth/register` (email+password), `/auth/login`, `/auth/google` (OAuth2), `/auth/me` profile |
| `security.py` | JWT token creation (`python-jose`), password hashing (`passlib[bcrypt]`), token verification |
| `dependencies.py` | `get_current_user` — FastAPI dependency that extracts and validates JWT Bearer token from `Authorization` header |
| `schemas.py` | Pydantic request/response schemas (`UserCreate`, `UserLogin`, `TokenResponse`) |

**Auth Flow:**
1. User registers via email/password or logs in via Google OAuth2 (ID token verification).
2. Backend issues a signed JWT access token.
3. Frontend stores token in `localStorage` and attaches it to all API requests via Axios interceptor.
4. Protected routes use `Depends(get_current_user)` to enforce authentication.

### 5.6 Dataset Management

**Directory:** `backend/app/datasets/`

| File | Purpose |
|---|---|
| `router.py` | Full CRUD: upload, list, get, delete, clean, export, profile, restore-original |
| `api_v1.py` | Versioned public API (`/api/v1/datasets/*`) for external integrations |
| `data_ingestion.py` | Multi-format parser with encoding fallbacks (UTF-8, Latin1, CP1252). Handles CSV, Excel, Parquet, JSON. Column name sanitization and deduplication. |
| `storage.py` | File I/O helpers: `ensure_dataset_file()` resolves and validates dataset file paths. Per-user isolation via `uploads/{user_id}/` directory structure. |
| `query_engine.py` | DuckDB-powered in-memory SQL query execution against uploaded files. Schema inspection, profiling, and aggregation queries without loading full datasets into Pandas. |
| `exporter.py` | Streaming export via FastAPI `StreamingResponse` in CSV, Excel (openpyxl), Parquet (pyarrow), and JSON formats. |

**Dataset Lifecycle:**
1. File uploaded → parsed → stored at `uploads/{user_id}/{filename}`.
2. Metadata saved to `datasets` table (name, row_count, column_count, file_path).
3. First N rows cached as `csv_data` TEXT column for frontend preview without re-reading file.
4. Profiled on-demand via DuckDB or Pandas fallback.
5. Cleaned via automated or customized pipeline → original backed up → cleaned version overwrites.
6. Exported via streaming response.

### 5.7 Data Profiling & EDA

**Directory:** `backend/app/profiling/`

| File | Purpose |
|---|---|
| `profiler.py` | Core entry point: `profile_csv()` → DuckDB fast-path with Pandas fallback. Returns row_count, column_count, memory_usage, column metadata, missing values, numeric statistics. |
| `statistics.py` | Deep statistical analysis: distribution shape (skewness, kurtosis), central tendency, dispersion measures per column. |
| `data_quality.py` | `compute_data_quality_score()` — weighted health score (0-100) based on completeness (50%), uniqueness (30%), validity (20%). |
| `insights.py` | Automated insight generator: detects anomalies, skewed distributions, high-cardinality columns, constant columns, and correlated feature pairs. |
| `identifiers.py` | Column role detection engine: regex-based ID/UUID/primary-key detection, semantic analysis of column names, cardinality-based classification (identifier vs categorical vs continuous vs datetime vs free_text). |
| `visualizations.py` | Chart data generator: histogram bins, scatter plot coordinates, box plot quartiles, bar chart aggregations — all returned as JSON-serializable structures for frontend rendering. |

### 5.8 Natural Language SQL Engine

**Directory:** `backend/app/sql/`

| File | Purpose |
|---|---|
| `router.py` | `/sql/query` endpoint: accepts natural language question + dataset_id, returns generated SQL + query results + explanation. |
| `sql_generator.py` | LLM-powered NL→SQL translator. Sends dataset schema + column samples + semantic metrics context to Gemini/OpenAI. Implements multi-model fallback chain. Reads admin provider preference from DB. |
| `sql_engine.py` | Secure DuckDB execution sandbox. Loads dataset file into DuckDB, executes generated SQL, formats results as JSON rows. |
| `sql_validator.py` | SQL safety validator: blocks DROP, DELETE, UPDATE, INSERT, ALTER, TRUNCATE. Allows only SELECT/WITH statements. Cleans SQL artifacts (```sql fences, comments). |

**NL→SQL Flow:**
1. User types "What is the average revenue by region?"
2. `sql_generator.py` builds LLM prompt with dataset schema + semantic metrics glossary.
3. LLM generates SQL query.
4. `sql_validator.py` validates read-only safety.
5. `sql_engine.py` executes via DuckDB against the dataset file.
6. Results + explanation returned to frontend.

### 5.9 AutoML Engine

**Directory:** `backend/app/ml/`

| File | Purpose |
|---|---|
| `router.py` | `/datasets/{id}/ml/targets` (candidate target columns), `/datasets/{id}/ml/train` (train pipeline), `/datasets/{id}/ml/predict` (live inference) |
| `preprocessor.py` | Smart feature engineering: auto-detects problem type (classification/regression), identifies and excludes ID/leakage columns, handles mixed-type encoding, imputes missing values, scales features, performs train/test split. |
| `trainer.py` | Multi-model benchmark trainer. Trains 10+ candidate algorithms simultaneously: RandomForest, GradientBoosting, HistGradientBoosting, ExtraTrees, XGBoost, LightGBM, DecisionTree, LinearRegression, Ridge, LogisticRegression. Cross-validates with KFold/StratifiedKFold. Produces leaderboard with metrics. Serializes best model to `.joblib`. |
| `predictor.py` | Loads serialized model from `models_store/`, applies same preprocessing pipeline, runs inference on user-provided feature dict. |
| `evaluator.py` | SHAP-based explainability: computes global feature importance, directional attribution (+/-), and confidence intervals. Falls back to permutation importance when SHAP fails. |

**AutoML Flow:**
1. User selects target column → preprocessor detects classification/regression.
2. Preprocessor auto-encodes categoricals, imputes nulls, scales numerics, splits 80/20.
3. Trainer benchmarks all candidate models with cross-validation.
4. Leaderboard returned (sorted by accuracy/R² score).
5. Best model serialized to `models_store/{dataset_id}_{target}_{timestamp}.joblib`.
6. SHAP explainability computed on test set.
7. User can run live predictions via inference sandbox.

### 5.10 Forecasting Engine

| File | Purpose |
|---|---|
| `forecaster.py` | Classical time-series forecasting: auto-detects date/target columns, infers frequency (hourly/daily/weekly/monthly), generates lag/rolling/calendar features, trains Prophet + GradientBoosting + RandomForest regressors, performs rolling backtesting. |
| `agentic_forecaster.py` | **Agentic AI Forecasting Pipeline** — A 5-agent LLM-orchestrated system: (1) Curator Agent extracts user intent, (2) Planner Agent designs analysis plan, (3) Executor Agent trains models & generates forecasts, (4) Scenario Agent runs what-if simulations, (5) Narrator Agent produces executive-level business reports with verdicts (Approve/Caution/Reject) and action steps. |

### 5.11 Data Cleaning Pipeline

**File:** `backend/app/ml/data_cleaner.py`

Two cleaning modes:

1. **Automated Mode** (`clean_automated`): Smart 1-click pipeline that auto-detects dtypes, trims strings, normalizes blanks to NaN, auto-parses datetime columns, imputes numeric nulls (median for skewed, mean for symmetric), fills categorical nulls with mode, removes duplicates, and caps outliers via IQR.

2. **Customized Mode** (`clean_customized`): Full control over:
   - Global numerical missing strategy (median/mean/constant/ffill/bfill/interpolate/drop)
   - Outlier detection (IQR/Z-score/Modified Z-score) and treatment (cap/remove/replace/flag)
   - Categorical encoding (one-hot/ordinal/frequency)
   - Per-column override rules (missing strategy, outlier treatment, transformation, encoding)
   - Whitespace trimming and case normalization

Additional capabilities:
- `DataCleaner.build_cleaning_profile()` — Deep schema profiling with column roles, missing percentages, outlier counts, and recommendations.
- `DataCleaner.validate_cleaning_config()` — Pre-execution safety validation (e.g., blocks log transforms on negative values).
- Quality scoring before and after cleaning with `compute_data_quality_score()`.

### 5.12 AI/LLM Service

**File:** `backend/app/ai/service.py`

- `build_analysis_context()` — Structures profiling data for LLM consumption.
- `build_analysis_prompt()` — Constructs detailed EDA analysis prompt.
- `call_ai_analysis()` — Executes LLM call with multi-model fallback chain (Gemini primary → OpenAI fallback). Parses structured JSON responses for insights, recommendations, and anomaly summaries.

### 5.13 Semantic Metrics Layer

**Directory:** `backend/app/semantics/`

- Maintains a glossary of business metrics (revenue = `SUM(order_total)`, churn = `COUNT(CASE WHEN status='churned')`, etc.).
- `resolve_metrics_for_query()` scans natural language SQL queries and injects mandatory metric calculation expressions into the LLM prompt.
- Supports both static glossary and database-stored custom metrics.

### 5.14 External Database Connectors

**Directory:** `backend/app/connectors/`

| File | Purpose |
|---|---|
| `base.py` | Abstract `BaseConnector` interface (test_connection, fetch_schema, fetch_data) |
| `relational.py` | `RelationalConnector` — Live read-only connector for PostgreSQL, MySQL, SQLite. Schema inspection via SQLAlchemy `inspect()`. Incremental data loading with cursor support. |
| `stripe_connector.py` | Stripe API connector for pulling payment/invoice data as Pandas DataFrames. |
| `scheduler.py` | Incremental sync scheduler for periodic data refreshes from external sources. |
| `router.py` | `/connectors/test` and `/connectors/sync` API endpoints. |

### 5.15 Background Job Queue

**File:** `backend/app/jobs/queue.py`

`JobManager` class providing:
- Redis/RQ-backed distributed job execution when Redis is available.
- In-memory `ThreadPoolExecutor` (4 workers) fallback for local development.
- Job lifecycle: `queued` → `running` → `done` / `failed`.
- Progress tracking and result retrieval via job_id.

### 5.16 Alert Engine

**File:** `backend/app/alerts/engine.py`

Notification dispatchers:
- `send_slack_webhook()` — Posts formatted alerts to Slack channels.
- `send_email_alert()` — Sends SMTP email notifications.
- `evaluate_alert_rules()` — Evaluates user-defined threshold rules against dataset metrics.

### 5.17 Admin Panel

**Directory:** `backend/app/admin/`

- Separate authentication flow (username/password, not user JWT).
- User management: list all users, delete users.
- Platform metrics: total users, datasets, queries, models.
- LLM provider settings: configure active AI provider (OpenAI/Gemini/auto) and model.
- Audit log viewer.

---

## 6. Frontend Deep Dive

### 6.1 App Shell & Routing

**File:** `frontend/src/App.jsx`

```
Public Routes (no auth required):
  /                → Landing.jsx (marketing homepage)
  /login           → Login.jsx
  /register        → Login.jsx
  /admin           → AdminLogin.jsx
  /admin/dashboard → AdminDashboard.jsx

Protected Routes (JWT required, wrapped in ProtectedLayout):
  /dashboard           → Dashboard.jsx
  /datasets            → Datasets.jsx
  /studio              → DataStudio.jsx
  /studio/:datasetId   → DataStudio.jsx
  /forecast            → Forecast.jsx
  /forecast/:datasetId → Forecast.jsx
  /analysis            → Analysis.jsx
  /analysis/:datasetId → Analysis.jsx
  /sql                 → SqlAnalyst.jsx
  /sql/:datasetId      → SqlAnalyst.jsx
  /ml                  → MlStudio.jsx
  /ml/:datasetId       → MlStudio.jsx
  /settings            → Settings.jsx
```

`ProtectedLayout` checks for `access_token` in `localStorage`. Redirects to `/login` if absent. Renders `Sidebar` + `Header` + nested routes.

### 6.2 Pages

| Page | File | Description |
|---|---|---|
| **Landing** | `Landing.jsx` (39KB) | Public marketing homepage with animated hero section, feature showcase cards, FAQ accordion, and CTA buttons. |
| **Login** | `Login.jsx` (15KB) | Dual auth: email/password form + Google One-Tap OAuth2. Handles both `/login` and `/register` routes. |
| **Dashboard** | `Dashboard.jsx` (9KB) | Overview cards showing total datasets, recent uploads, platform status. Quick-access navigation to all tools. |
| **Datasets** | `Datasets.jsx` (9KB) | Dataset list table with upload, delete, and navigation to analysis/cleaning tools. |
| **Data Studio** | `DataStudio.jsx` (74KB) | **Largest page.** Full data-cleaning workspace with: multi-format upload dropzone, dataset selector dropdown, automated/customized mode toggle, 4-step stepper (Overview Matrix → Global Rules → Column Inspector → Validation), dry-run preview with 6-tab diff modal, export to CSV/Excel/Parquet/JSON. Includes client-side CSV parsing and profiling fallback. |
| **Analysis** | `Analysis.jsx` (39KB) | Automated EDA page: statistical profiling table, correlation heatmap, distribution charts, data quality health score, AI-generated insights panel. |
| **SQL Analyst** | `SqlAnalyst.jsx` (16KB) | Natural language query input, generated SQL display with syntax highlighting, results table, query history sidebar, explanation panel. |
| **ML Studio** | `MlStudio.jsx` (64KB) | Target column selector (smart recommendations), feature inclusion/exclusion, algorithm selection, training progress, model leaderboard table, metrics comparison, SHAP feature importance chart, live prediction sandbox with input form. |
| **Forecast** | `Forecast.jsx` (58KB) | Date/target column selection, forecast horizon configuration, model comparison (Prophet/GradientBoosting/RandomForest), interactive forecast chart, agentic scenario analysis with executive narrative reports. |
| **Settings** | `Settings.jsx` (16KB) | User profile management, password change, workspace configuration, notification preferences. |
| **Admin Login** | `AdminLogin.jsx` (8KB) | Separate admin auth (username/password). |
| **Admin Dashboard** | `AdminDashboard.jsx` (19KB) | Platform metrics, user management table, LLM provider configuration (OpenAI/Gemini selector), audit log viewer. |

### 6.3 Reusable Components

| Component | Description |
|---|---|
| `Header.jsx` | Top navigation bar: user avatar/menu, notification bell, mobile hamburger toggle, breadcrumbs. |
| `Sidebar.jsx` | Left navigation: route links with active state highlighting, collapsible on mobile. Icons from Lucide. |
| `SEOHead.jsx` | Dynamic `<title>` and `<meta>` tag manager for SEO. Updates `document.title` and meta description on mount. |
| `CorrelationHeatmap.jsx` | Canvas-rendered correlation matrix heatmap with color scale, cell labels, and hover tooltips. |
| `TargetSelectDropdown.jsx` | Smart ML target variable selector with recommended targets, problem type badges, and exclusion warnings. |

### 6.4 API Service Layer

**File:** `frontend/src/services/api.js`

Single Axios instance configured with:
- `baseURL`: `VITE_API_URL` env var (defaults to `http://127.0.0.1:8000`)
- `timeout`: 180s (accommodates cold starts on free-tier hosting)
- **Request interceptor**: Auto-attaches `Authorization: Bearer {token}` header.
- **Response interceptor**: On 401, clears auth tokens and redirects to `/login`.

**Exported API functions** (grouped by domain):

| Group | Functions |
|---|---|
| System | `warmUpBackend()` |
| Auth | `loginUser()`, `registerUser()`, `loginWithGoogle()`, `fetchUserProfile()`, `adminLogin()` |
| Datasets | `getDatasets()`, `getCachedDatasets()`, `uploadDataset()`, `deleteDataset()`, `getDatasetProfile()`, `getDatasetCleaningProfile()`, `restoreOriginalDataset()` |
| Cleaning | `cleanDataset()` |
| Export | `exportDataset()` |
| Profiling | `getAnalysis()`, `getAIAnalysis()` |
| SQL | `runNaturalLanguageQuery()` |
| ML | `getTargetCandidates()`, `trainModel()`, `predictSample()`, `getLeaderboard()`, `getTrainingStatus()` |
| Forecasting | `runForecast()`, `runAgenticForecast()` |
| Connectors | `testConnector()`, `syncConnectorData()` |
| Semantics | `getMetrics()`, `createMetric()`, `updateMetric()`, `deleteMetric()` |
| Admin | `adminGetUsers()`, `adminDeleteUser()`, `adminGetSettings()`, `adminUpdateSettings()` |

### 6.5 Styling & Design System

**File:** `frontend/src/styles/global.css` (142KB)

A comprehensive vanilla CSS design system featuring:
- **Theme tokens**: CSS custom properties for light/dark mode (`--surface`, `--text`, `--border`, `--muted`, `--warning`, `--success`).
- **Component classes**: `.primary-button`, `.secondary-button`, `.studio-select`, `.analysis-section`, `.section-heading`, `.profile-table`, `.profile-row`, `.summary-metric-bar`, `.stepper-tab-bar`, `.modal-backdrop-overlay`, `.modal-dialog-card`, `.validation-alert-box`, etc.
- **Responsive layouts**: Media queries for mobile/tablet breakpoints.
- **Animations**: `.animate-spin` for loading spinners, hover transitions, smooth fade-ins.
- **Typography**: System font stack with Inter/Roboto fallbacks.

---

## 7. API Endpoints Reference

### Authentication (`/auth`)
| Method | Path | Description |
|---|---|---|
| POST | `/auth/register` | Create new user account |
| POST | `/auth/login` | Email/password login → JWT |
| POST | `/auth/google` | Google OAuth2 login → JWT |
| GET | `/auth/me` | Get current user profile |

### Datasets (`/datasets`)
| Method | Path | Description |
|---|---|---|
| GET | `/datasets/` | List user's datasets |
| POST | `/datasets/upload` | Upload file (multipart) |
| GET | `/datasets/{id}` | Get dataset details |
| DELETE | `/datasets/{id}` | Delete dataset |
| POST | `/datasets/{id}/clean` | Execute cleaning pipeline |
| GET | `/datasets/{id}/cleaning-profile` | Get deep schema profile |
| POST | `/datasets/{id}/restore-original` | Restore from backup |
| GET | `/datasets/{id}/export/{format}` | Stream export |

### SQL Analyst (`/sql`)
| Method | Path | Description |
|---|---|---|
| POST | `/sql/query` | Natural language → SQL → results |

### AutoML (`/datasets/{id}/ml`)
| Method | Path | Description |
|---|---|---|
| GET | `/datasets/{id}/ml/targets` | Get candidate target columns |
| POST | `/datasets/{id}/ml/train` | Train AutoML pipeline |
| POST | `/datasets/{id}/ml/predict` | Run live inference |

### Forecasting (`/datasets/{id}/forecast`)
| Method | Path | Description |
|---|---|---|
| POST | `/datasets/{id}/forecast/run` | Run time-series forecast |
| POST | `/datasets/{id}/forecast/agentic` | Run agentic multi-scenario forecast |

### Connectors (`/connectors`)
| Method | Path | Description |
|---|---|---|
| POST | `/connectors/test` | Test external DB connection |
| POST | `/connectors/sync` | Sync table from external DB |

### Admin (`/admin`)
| Method | Path | Description |
|---|---|---|
| POST | `/admin/login` | Admin authentication |
| GET | `/admin/users` | List all platform users |
| GET | `/admin/settings` | Get platform settings |
| PUT | `/admin/settings` | Update LLM provider config |

---

## 8. Data Flow Diagrams

### Dataset Upload → Analysis Flow
```
User uploads file (CSV/Excel/Parquet/JSON)
  │
  ▼
data_ingestion.py: parse_file_stream()
  │  - Multi-encoding fallback
  │  - Column name sanitization
  ▼
storage.py: save to uploads/{user_id}/{filename}
  │
  ▼
Dataset row inserted into DB (name, path, row_count, column_count, csv_data cache)
  │
  ▼
profiler.py: profile_csv() → DuckDB schema + statistics
  │
  ▼
Frontend renders: Dashboard card + Analysis page + Data Studio
```

### Cleaning Pipeline Flow
```
User configures cleaning rules (automated or customized)
  │
  ▼
POST /datasets/{id}/clean { mode, config, preview_only }
  │
  ▼
data_cleaner.py:
  ├── validate_cleaning_config() → safety checks
  ├── Backup original CSV (if first clean)
  ├── clean_automated() OR clean_customized()
  │     ├── Trim strings, normalize blanks
  │     ├── Impute missing values (strategy per column)
  │     ├── Detect & treat outliers (IQR/Z-score)
  │     ├── Encode categoricals (one-hot/ordinal/frequency)
  │     ├── Apply column-level overrides
  │     └── Generate audit log + diff report
  ▼
Response: { report, preview, columns, original_preview }
```

### AutoML Training Flow
```
User selects target column + feature configuration
  │
  ▼
POST /datasets/{id}/ml/train { target_column, excluded_features }
  │
  ▼
preprocessor.py:
  ├── detect_problem_type() → classification / regression
  ├── Auto-exclude ID/leakage columns
  ├── Encode categoricals, impute nulls, scale features
  └── train_test_split (80/20)
  │
  ▼
trainer.py: train_automl_pipeline()
  ├── Initialize 10+ candidate models
  ├── Cross-validate each (KFold / StratifiedKFold)
  ├── Compute metrics (accuracy/F1/R²/MAE/RMSE)
  ├── Rank leaderboard
  ├── Serialize best model → models_store/{id}.joblib
  └── Compute SHAP explainability
  │
  ▼
Response: { leaderboard, best_model, metrics, shap_features, confusion_matrix }
```

---

## 9. Testing

### Test Structure
```
Root-level tests (tests/):     14 test files — integration & unit tests
Backend tests (backend/tests/): 3 test files — pipeline-specific tests
```

### Running Tests
```bash
# Run all root-level tests
cd cyphercorp
python -m pytest tests/ -v

# Run backend-specific tests
cd backend
python -m pytest tests/ -v

# Run specific test file
python -m pytest tests/test_ml_engine.py -v

# Run with coverage
python -m pytest tests/ --cov=backend/app --cov-report=html
```

### Test Categories
| File | Tests | Coverage Area |
|---|---|---|
| `test_api_endpoints.py` | REST API integration | Auth, datasets, profiling endpoints |
| `test_eda_engine.py` | EDA profiling | Statistics, quality scoring, insights |
| `test_ml_engine.py` | AutoML | Preprocessing, training, prediction |
| `test_sql_engine.py` | SQL engine | NL→SQL, DuckDB execution, validation |
| `test_phase1_query_engine.py` | Query engine | DuckDB schema, aggregation queries |
| `test_phase2_async_jobs.py` | Job queue | Job lifecycle, progress tracking |
| `test_phase3_sql_sandbox.py` | SQL safety | Read-only enforcement, injection prevention |
| `test_phase4_automl_upgrade.py` | AutoML upgrade | XGBoost/LightGBM integration |
| `test_phase5_shap_explainability.py` | SHAP | Feature importance calculation |
| `test_phase6_forecasting_upgrade.py` | Forecasting | Time-series pipeline, backtesting |
| `test_phase7_semantics.py` | Semantics | Metric glossary resolution |
| `test_phase8_workspace_rbac.py` | RBAC | Workspace roles, permissions |
| `test_phase9_connectors.py` | Connectors | DB connectivity, data fetching |
| `test_phase10_governance.py` | Governance | Audit logging, compliance |
| `test_agentic_forecaster.py` | Agentic AI | Multi-agent forecasting pipeline |
| `test_customized_cleaning_v2.py` | Cleaning V2 | Validation, customized strategies |
| `test_pipeline_features.py` | Pipeline | End-to-end cleaning features |

---

## 10. Deployment

### Backend (Render.com)

Configured via `render.yaml`:
```yaml
services:
  - type: web
    name: cyphercorp-backend
    runtime: python
    rootDir: backend
    buildCommand: pip install -r requirements.txt
    startCommand: uvicorn app.main:app --host 0.0.0.0 --port $PORT
```

### Frontend (Vercel)

Configured via `vercel.json`:
```json
{
  "rewrites": [{ "source": "/(.*)", "destination": "/index.html" }]
}
```

Build command: `npm run build` (Vite production build).

### Local Development
```bash
# Terminal 1: Backend
cd backend
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000

# Terminal 2: Frontend
cd frontend
npm install
npm run dev                   # → http://localhost:5173
```

---

## 11. Environment Variables

### Backend (`backend/.env`)
```env
DATABASE_URL=sqlite+aiosqlite:///./cyphercorp.db
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4.1-mini
GEMINI_API_KEY=AIza...
GEMINI_MODEL=gemini-3.5-flash-lite
GOOGLE_CLIENT_ID=123456789.apps.googleusercontent.com
ADMIN_USERNAME=admin
ADMIN_PASSWORD=your_admin_password
CORS_ORIGINS=https://your-frontend.vercel.app
```

### Frontend (`frontend/.env`)
```env
VITE_API_URL=http://127.0.0.1:8000
VITE_GOOGLE_CLIENT_ID=123456789.apps.googleusercontent.com
```

---

## 12. Development Workflow

### Adding a New API Endpoint
1. Create/modify the router in `backend/app/{module}/router.py`.
2. Add Pydantic request/response schemas if needed.
3. Register the router in `backend/app/main.py` (if new module).
4. Add the corresponding frontend API function in `frontend/src/services/api.js`.
5. Write tests in `tests/` or `backend/tests/`.

### Adding a New Frontend Page
1. Create the page component in `frontend/src/pages/NewPage.jsx`.
2. Add the route in `frontend/src/App.jsx` inside `ProtectedLayout` (or public routes).
3. Add sidebar navigation link in `frontend/src/components/Sidebar.jsx`.
4. Style using existing CSS classes from `frontend/src/styles/global.css`.

### Adding a New ML Algorithm
1. Add the model class import in `backend/app/ml/trainer.py`.
2. Register it in `_get_candidate_models()` for the appropriate problem type.
3. The benchmark trainer will automatically include it in cross-validation and leaderboard.

### Modifying the Data Cleaning Pipeline
1. Edit `backend/app/ml/data_cleaner.py`.
2. For new cleaning strategies: add to `clean_customized()` and update `validate_cleaning_config()`.
3. Update frontend dropdowns in `frontend/src/pages/DataStudio.jsx`.
4. Add tests in `backend/tests/test_customized_cleaning_v2.py`.

---

> **Last Updated:** August 2026  
> **Maintained by:** CypherCorp Engineering Team
