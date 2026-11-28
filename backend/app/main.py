import asyncio
import logging
import logging.config
import os
import traceback
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.config import settings
from app.database.database import Base, engine
# Import all models to register them on Base.metadata
from app.models.user import User
from app.models.dataset import Dataset
from app.models.admin_settings import AdminSettings
from app.models.metric import Metric
from app.models.workspace import Organization, Workspace, Membership
from app.models.audit import AuditLog
from app.models.query_history import QueryHistory


# ─── Logging Configuration ───────────────────────────────────────────────────
logging.basicConfig(
    level=logging.DEBUG if os.getenv("LOG_LEVEL", "INFO").upper() == "DEBUG" else logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)
# ─────────────────────────────────────────────────────────────────────────────


from app.auth.guest import guest_cleanup_loop
from app.auth.router import router as auth_router
from app.datasets.router import router as datasets_router
from app.datasets.samples import router as samples_router
from app.datasets.next_step import router as next_step_router
from app.datasets.insight_feed import router as insight_feed_router
from app.sql.router import router as sql_router
from app.ml.router import router as ml_router
from app.admin.router import router as admin_router
from app.datasets.api_v1 import router as api_v1_router
from app.jobs.router import router as jobs_router
from app.semantics.router import router as semantics_router
from app.connectors.router import router as connectors_router



@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warn loudly if running with an insecure default JWT secret
    settings.warn_if_insecure()

    # Automatically initialize tables on new database (PostgreSQL/SQLite)
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
            # Auto-migrate: ensure csv_data and ai_analysis_data columns exist on datasets table
            try:
                await conn.execute(text("ALTER TABLE datasets ADD COLUMN IF NOT EXISTS csv_data TEXT;"))
            except Exception:
                pass
            try:
                await conn.execute(text("ALTER TABLE datasets ADD COLUMN IF NOT EXISTS ai_analysis_data TEXT;"))
            except Exception:
                pass
        # Auto-migrate: guest-mode columns on users (own transactions so one failure can't poison another)
        for ddl in (
            "ALTER TABLE users ADD COLUMN IF NOT EXISTS is_guest BOOLEAN NOT NULL DEFAULT FALSE",
            "ALTER TABLE users ADD COLUMN is_guest BOOLEAN NOT NULL DEFAULT 0",
            "ALTER TABLE users ADD COLUMN IF NOT EXISTS guest_expires_at TIMESTAMP",
            "ALTER TABLE users ADD COLUMN guest_expires_at TIMESTAMP",
        ):
            try:
                async with engine.begin() as mig:
                    await mig.execute(text(ddl))
            except Exception:
                pass  # column already exists, or dialect doesn't support this variant
        logger.info("Database tables initialized successfully via Base.metadata.")
    except Exception as e:
        logger.error("Database initialization error: %s", e)
        traceback.print_exc()
    cleanup_task = asyncio.create_task(guest_cleanup_loop())
    try:
        yield
    finally:
        cleanup_task.cancel()


app = FastAPI(
    title="CypherCorp API",
    description="AI-powered data intelligence & AutoML platform",
    version="0.1.0",
    lifespan=lifespan,
)

# Configure CORS for local development, Vercel, and custom domains
cors_env = os.getenv("CORS_ORIGINS", "")
allowed_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "https://cyphercorp.vercel.app",
]
if cors_env:
    for o in cors_env.split(","):
        clean_origin = o.strip()
        if clean_origin and clean_origin not in allowed_origins:
            allowed_origins.append(clean_origin)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin-allow-popups"
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    traceback.print_exc()
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal server error: {str(exc)}"},
        headers={"Access-Control-Allow-Origin": "*"},
    )


app.include_router(auth_router)
# samples first: /datasets/samples must not be captured by /datasets/{dataset_id} routes
app.include_router(samples_router)
app.include_router(next_step_router)
app.include_router(insight_feed_router)
app.include_router(datasets_router)
app.include_router(sql_router)
app.include_router(ml_router)
app.include_router(admin_router)
app.include_router(api_v1_router)
app.include_router(jobs_router)
app.include_router(semantics_router)
app.include_router(connectors_router)





@app.get("/")
def root():
    return {
        "message": "Welcome to CypherCorp API",
        "status": "running",
        "docs": "/docs",
    }


@app.get("/health")
async def health():
    try:
        async with engine.connect() as connection:
            await connection.execute(text("SELECT 1"))

        return {
            "status": "healthy",
            "database": "connected",
        }

    except Exception as e:
        return {
            "status": "unhealthy",
            "database": "disconnected",
            "error": str(e),
        }