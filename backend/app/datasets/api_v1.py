import io
from pathlib import Path
from typing import Any, Dict, Optional
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from pydantic import BaseModel
import pandas as pd
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.dependencies import get_current_user
from app.auth.guest import enforce_guest_dataset_cap, enforce_guest_rows, guest_upload_limits
from app.database.database import get_db
from app.models.dataset import Dataset
from app.models.user import User
from app.datasets.data_ingestion import ingest_file_stream, dataframe_to_preview
from app.datasets.exporter import export_dataframe_to_stream
from app.datasets.storage import ensure_dataset_file, get_upload_dir
from app.ml.data_cleaner import DataCleaner, compute_data_quality_score
from app.ml.forecaster import ForecastingEngine

router = APIRouter(
    prefix="/api/v1",
    tags=["API v1 Intelligence Pipeline"],
)

MAX_FILE_SIZE = 15 * 1024 * 1024  # 15 MB


class ApiCleanRequest(BaseModel):
    dataset_id: Optional[int] = None
    data: Optional[list[dict[str, Any]]] = None
    mode: str = "automated"  # "automated" | "customized"
    config: Optional[dict[str, Any]] = None
    preview_only: bool = False


class ApiForecastRequest(BaseModel):
    dataset_id: Optional[int] = None
    data: Optional[list[dict[str, Any]]] = None
    target_column: str
    date_column: str
    forecast_horizon: int = 30
    frequency: str = "auto"
    model_type: str = "auto"
    confidence_interval: float = 0.95


class ApiScenarioForecastRequest(BaseModel):
    dataset_id: Optional[int] = None
    data: Optional[list[dict[str, Any]]] = None
    query: str
    chat_history: Optional[list[dict[str, str]]] = None
    target_column: Optional[str] = None
    date_column: Optional[str] = None
    forecast_horizon: Optional[int] = None
    model_type: str = "auto"


class ApiExportRequest(BaseModel):

    dataset_id: Optional[int] = None
    data: Optional[list[dict[str, Any]]] = None
    format: str = "csv"  # csv, xlsx, parquet, json
    filename: Optional[str] = "exported_data"


@router.post("/data/upload", status_code=status.HTTP_201_CREATED)
async def api_v1_upload(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Phase 1 Endpoint: Multi-format data upload supporting CSV, JSON, Excel (.xlsx, .xls), and Parquet (.parquet).
    Normalizes data into standard DataFrame format and persists to database.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided.")

    safe_filename = Path(file.filename).name
    try:
        # read at most one byte past the limit, so an enormous upload cannot exhaust memory before we reject it
        file_bytes = await file.read(MAX_FILE_SIZE + 1)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read file: {str(e)}")
    finally:
        await file.close()

    if len(file_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    guest_limits = guest_upload_limits(current_user)
    max_size = min(MAX_FILE_SIZE, guest_limits[0]) if guest_limits else MAX_FILE_SIZE
    if len(file_bytes) > max_size:
        raise HTTPException(status_code=413, detail=f"File exceeds the {max_size // (1024 * 1024)} MB limit.")
    await enforce_guest_dataset_cap(db, current_user)

    try:
        df, metadata = ingest_file_stream(file_bytes, safe_filename, file.content_type)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Data ingestion error: {str(exc)}")
    enforce_guest_rows(current_user, len(df))

    upload_dir = get_upload_dir()
    user_directory = upload_dir / str(current_user.id)
    user_directory.mkdir(parents=True, exist_ok=True)

    base_stem = Path(safe_filename).stem
    file_path = user_directory / f"{base_stem}.csv"
    counter = 1
    while file_path.exists():
        file_path = user_directory / f"{base_stem}_{counter}.csv"
        counter += 1

    df.to_csv(file_path, index=False, encoding="utf-8-sig")
    csv_text_content = file_path.read_text(encoding="utf-8-sig", errors="replace")

    dataset = Dataset(
        name=Path(safe_filename).stem,
        file_path=str(file_path),
        csv_data=csv_text_content,
        row_count=len(df),
        column_count=len(df.columns),
        user_id=current_user.id,
        created_at=pd.Timestamp.utcnow().to_pydatetime(),
    )
    db.add(dataset)
    await db.commit()
    await db.refresh(dataset)

    return {
        "dataset_id": dataset.id,
        "name": dataset.name,
        "metadata": metadata,
        "preview": dataframe_to_preview(df, 50),
        "quality_score": compute_data_quality_score(df),
    }


@router.post("/data/clean")
async def api_v1_clean(
    payload: ApiCleanRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Phase 2 Endpoint: Automated & Customized Data Cleaning Pipeline.
    Supports smart 1-click auto-cleaning or granular user-defined rules.
    """
    df: pd.DataFrame
    dataset = None

    if payload.dataset_id is not None:
        result = await db.execute(
            select(Dataset).where(Dataset.id == payload.dataset_id, Dataset.user_id == current_user.id)
        )
        dataset = result.scalar_one_or_none()
        if not dataset:
            raise HTTPException(status_code=404, detail="Dataset not found.")
        file_path = ensure_dataset_file(dataset)
        df = pd.read_csv(file_path, encoding="utf-8-sig")
    elif payload.data:
        df = pd.DataFrame(payload.data)
    else:
        raise HTTPException(status_code=400, detail="Must provide either dataset_id or data array.")

    if payload.mode == "customized":
        cleaned_df, report = DataCleaner.clean_customized(df, payload.config or {})
    else:
        cleaned_df, report = DataCleaner.clean_automated(df)

    if dataset is not None and not payload.preview_only:
        file_path = Path(dataset.file_path)
        cleaned_df.to_csv(file_path, index=False, encoding="utf-8-sig")
        dataset.csv_data = file_path.read_text(encoding="utf-8-sig", errors="replace")
        dataset.row_count = len(cleaned_df)
        dataset.column_count = len(cleaned_df.columns)
        dataset.ai_analysis_data = None
        await db.commit()
        await db.refresh(dataset)

    return {
        "dataset_id": dataset.id if dataset else None,
        "report": report,
        "preview": dataframe_to_preview(cleaned_df, 50),
        "original_preview": dataframe_to_preview(df, 50),
        "columns": list(cleaned_df.columns),
        "row_count": len(cleaned_df),
        "column_count": len(cleaned_df.columns),
    }


@router.post("/forecast")
async def api_v1_forecast(
    payload: ApiForecastRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Phase 3 Endpoint: Time-Series Forecasting Inference with Prophet and Sklearn Regressors.
    """
    df: pd.DataFrame
    if payload.dataset_id is not None:
        result = await db.execute(
            select(Dataset).where(Dataset.id == payload.dataset_id, Dataset.user_id == current_user.id)
        )
        dataset = result.scalar_one_or_none()
        if not dataset:
            raise HTTPException(status_code=404, detail="Dataset not found.")
        file_path = ensure_dataset_file(dataset)
        df = pd.read_csv(file_path, encoding="utf-8-sig")
    elif payload.data:
        df = pd.DataFrame(payload.data)
    else:
        raise HTTPException(status_code=400, detail="Must provide either dataset_id or data array.")

    try:
        forecast_result = ForecastingEngine.forecast(
            df=df,
            target_column=payload.target_column,
            date_column=payload.date_column,
            forecast_horizon=payload.forecast_horizon,
            frequency=payload.frequency,
            model_type=payload.model_type,
            confidence_interval=payload.confidence_interval,
        )
        return forecast_result
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Forecasting failed: {str(exc)}")


@router.post("/scenario-forecast")
async def api_v1_scenario_forecast(
    payload: ApiScenarioForecastRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Agentic Conversational Scenario Forecasting (ATSF).
    Simulates 'what-if' natural language business queries with dual-inference and executive narratives.
    """
    import asyncio
    from app.ml.agentic_forecaster import AgenticForecastingOrchestrator

    df: pd.DataFrame
    if payload.dataset_id is not None:
        result = await db.execute(
            select(Dataset).where(Dataset.id == payload.dataset_id, Dataset.user_id == current_user.id)
        )
        dataset = result.scalar_one_or_none()
        if not dataset:
            raise HTTPException(status_code=404, detail="Dataset not found.")
        file_path = ensure_dataset_file(dataset)
        df = pd.read_csv(file_path, encoding="utf-8-sig")
    elif payload.data:
        df = pd.DataFrame(payload.data)
    else:
        raise HTTPException(status_code=400, detail="Must provide either dataset_id or data array.")

    try:
        # Run heavy LLM computation in a background thread to avoid blocking the event loop
        result = await asyncio.to_thread(
            AgenticForecastingOrchestrator.execute,
            df=df,
            query=payload.query,
            chat_history=payload.chat_history,
            target_column=payload.target_column,
            date_column=payload.date_column,
            forecast_horizon=payload.forecast_horizon,
            model_type=payload.model_type,
        )
        return result
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Scenario forecast error: {str(exc)}")


@router.post("/data/export")

async def api_v1_export(
    payload: ApiExportRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Phase 4 Endpoint: Memory-efficient streaming export (CSV, XLSX, Parquet, JSON).
    """
    df: pd.DataFrame
    filename = payload.filename or "export"

    if payload.dataset_id is not None:
        result = await db.execute(
            select(Dataset).where(Dataset.id == payload.dataset_id, Dataset.user_id == current_user.id)
        )
        dataset = result.scalar_one_or_none()
        if not dataset:
            raise HTTPException(status_code=404, detail="Dataset not found.")
        file_path = ensure_dataset_file(dataset)
        df = pd.read_csv(file_path, encoding="utf-8-sig")
        filename = dataset.name
    elif payload.data:
        df = pd.DataFrame(payload.data)
    else:
        raise HTTPException(status_code=400, detail="Must provide either dataset_id or data array.")

    return export_dataframe_to_stream(
        df=df,
        export_format=payload.format,
        filename=filename,
    )
