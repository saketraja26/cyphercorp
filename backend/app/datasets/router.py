import asyncio
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    UploadFile,
    status,
)
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import defer

from app.ai.service import build_analysis_context, build_analysis_prompt, ask_ai_async
from app.auth.dependencies import get_current_user
from app.auth.guest import guest_upload_limits
from app.database.database import get_db
from app.datasets.data_ingestion import dataframe_to_preview, ingest_file_stream
from app.datasets.exporter import export_dataframe_to_stream
from app.datasets.storage import (
    ensure_dataset_file,
    get_dataset_or_404,
    get_upload_dir,
    load_dataset_df,
)
from app.ml.agentic_forecaster import AgenticForecastingOrchestrator
from app.ml.data_cleaner import DataCleaner, compute_data_quality_score
from app.models.audit import AuditLog
from app.models.dataset import Dataset
from app.models.user import User
from app.profiling.data_quality import analyze_data_quality
from app.profiling.insights import generate_insights
from app.profiling.profiler import profile_csv
from app.profiling.statistics import calculate_statistics
from app.profiling.visualizations import generate_visualization_data

logger = logging.getLogger(__name__)

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

router = APIRouter(
    prefix="/datasets",
    tags=["Datasets"],
)


class CleanDatasetRequest(BaseModel):
    mode: str = "automated"  # "automated" | "customized"
    config: dict | None = None
    preview_only: bool = False


@router.post("/upload", status_code=status.HTTP_201_CREATED)
async def upload_dataset(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    # 1. Check filename
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="No file provided.",
        )

    # 2. Check extension — block files with no extension or disallowed extensions
    safe_filename = Path(file.filename).name
    ext = Path(safe_filename).suffix.lower()
    allowed_exts = {".csv", ".json", ".xlsx", ".xls", ".parquet", ".pq"}
    if ext not in allowed_exts:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext or '(none)'}'. Allowed: CSV, JSON, Excel (.xlsx/.xls), Parquet.",
        )

    # 3. Create user-specific directory
    upload_dir = get_upload_dir()
    user_directory = upload_dir / str(current_user.id)
    user_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 4. Auto-version filename if it already exists for this user
    base_stem = Path(safe_filename).stem
    suffix = ".csv"  # Canonical storage format
    file_path = user_directory / f"{base_stem}{suffix}"
    counter = 1
    while file_path.exists():
        file_path = user_directory / f"{base_stem}_{counter}{suffix}"
        counter += 1

    # 5. Read uploaded file bytes
    try:
        # read at most one byte past the limit, so an enormous upload cannot exhaust memory before we reject it
        file_bytes = await file.read(MAX_FILE_SIZE + 1)
    except Exception as read_err:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to read uploaded file: {str(read_err)}",
        )
    finally:
        await file.close()

    if len(file_bytes) == 0:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty.",
        )

    max_file_size = MAX_FILE_SIZE
    guest_limits = guest_upload_limits(current_user)
    if guest_limits:
        max_file_size = min(MAX_FILE_SIZE, guest_limits[0])
        count = await db.scalar(
            select(func.count(Dataset.id)).where(Dataset.user_id == current_user.id)
        )
        if (count or 0) >= guest_limits[2]:
            raise HTTPException(
                status_code=403,
                detail=f"Guest sessions can hold {guest_limits[2]} datasets. Sign in to save more.",
            )

    if len(file_bytes) > max_file_size:
        raise HTTPException(
            status_code=413,
            detail=f"File is too large ({len(file_bytes) / (1024*1024):.1f} MB). Maximum size is {max_file_size // (1024*1024)} MB.",
        )

    # 6. Parse and standardize data stream
    try:
        df, ingestion_meta = ingest_file_stream(file_bytes, safe_filename, file.content_type)
    except Exception as parse_err:
        raise HTTPException(
            status_code=400,
            detail=f"Data ingestion error: {str(parse_err)}",
        )

    if guest_limits and len(df) > guest_limits[1]:
        raise HTTPException(
            status_code=413,
            detail=f"Guest sessions are limited to {guest_limits[1]:,} rows. Sign in to upload larger files.",
        )

    # 7. Write canonical CSV to disk
    try:
        df.to_csv(file_path, index=False, encoding="utf-8-sig")
        csv_text_content = file_path.read_text(encoding="utf-8-sig", errors="replace")
    except Exception as save_err:
        if file_path.exists():
            file_path.unlink()
        raise HTTPException(
            status_code=500,
            detail=f"Failed to persist standardized dataset: {str(save_err)}",
        )

    # 8. Profile the dataset
    try:
        profile = profile_csv(str(file_path))
    except Exception:
        profile = {
            "columns": list(df.columns),
            "row_count": len(df),
            "column_count": len(df.columns),
            "memory_usage": f"{df.memory_usage(deep=True).sum() / 1024:.1f} KB",
        }

    # 9. Create database record
    dataset = Dataset(
        name=Path(safe_filename).stem,
        file_path=str(file_path),
        csv_data=csv_text_content,
        row_count=len(df),
        column_count=len(df.columns),
        user_id=current_user.id,
        created_at=datetime.now(timezone.utc).replace(tzinfo=None),
    )

    db.add(dataset)
    await db.commit()
    await db.refresh(dataset)

    return {
        "dataset": dataset,
        "profile": profile,
        "ingestion": ingestion_meta,
        "preview": dataframe_to_preview(df, 50),
    }


@router.post("/{dataset_id}/clean")
async def clean_dataset(
    dataset_id: int,
    payload: CleanDatasetRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Execute Automated or Customized Data Cleaning Pipeline on dataset."""
    dataset, file_path = await get_dataset_or_404(dataset_id, current_user.id, db)
    raw_file_path = file_path.with_name(f"{file_path.stem}_raw.csv")

    try:
        df = load_dataset_df(file_path)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to read dataset for cleaning: {str(exc)}",
        )

    # Pre-execution Safety Validation
    if payload.mode == "customized":
        is_valid, val_errors, val_warnings = DataCleaner.validate_cleaning_config(df, payload.config or {})
        if not is_valid:
            raise HTTPException(
                status_code=400,
                detail=f"Rule validation failed: {'; '.join(val_errors)}",
            )

    try:
        if payload.mode == "customized":
            cleaned_df, report = DataCleaner.clean_customized(df, payload.config or {})
        else:
            cleaned_df, report = DataCleaner.clean_automated(df)

        if not payload.preview_only:
            # Preserve Raw Backup for Rollback if not already saved
            if not raw_file_path.exists():
                df.to_csv(raw_file_path, index=False, encoding="utf-8-sig")

            # Persist cleaned dataset
            cleaned_df.to_csv(file_path, index=False, encoding="utf-8-sig")
            dataset.csv_data = file_path.read_text(encoding="utf-8-sig", errors="replace")
            dataset.row_count = len(cleaned_df)
            dataset.column_count = len(cleaned_df.columns)
            dataset.ai_analysis_data = None
            await db.commit()
            await db.refresh(dataset)

        return {
            "dataset_id": dataset.id,
            "report": report,
            "preview": dataframe_to_preview(cleaned_df, 50),
            "original_preview": dataframe_to_preview(df, 50),
            "columns": list(cleaned_df.columns),
            "row_count": len(cleaned_df),
            "column_count": len(cleaned_df.columns),
            "is_preview": payload.preview_only,
            "has_raw_backup": raw_file_path.exists(),
        }
    except Exception as clean_err:
        raise HTTPException(
            status_code=400,
            detail=f"Data cleaning pipeline failed: {str(clean_err)}",
        )


@router.get("/{dataset_id}/cleaning-profile")
async def get_dataset_cleaning_profile(
    dataset_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Return deep dataset profiling statistics for the customized cleaning workspace."""
    dataset, file_path = await get_dataset_or_404(dataset_id, current_user.id, db)
    raw_file_path = file_path.with_name(f"{file_path.stem}_raw.csv")

    try:
        df = load_dataset_df(file_path)
        profile = DataCleaner.profile_dataset_for_cleaning(df)
        profile["has_raw_backup"] = raw_file_path.exists()
        return profile
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to profile dataset for cleaning: {str(exc)}")


@router.post("/{dataset_id}/restore-original")
async def restore_original_dataset(
    dataset_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Restore dataset to its raw, uncleaned state from backup file."""
    dataset, file_path = await get_dataset_or_404(dataset_id, current_user.id, db)
    raw_file_path = file_path.with_name(f"{file_path.stem}_raw.csv")

    if not raw_file_path.exists():
        raise HTTPException(status_code=400, detail="No raw original dataset backup exists for this dataset.")

    try:
        raw_df = load_dataset_df(raw_file_path)
        raw_df.to_csv(file_path, index=False, encoding="utf-8-sig")
        dataset.csv_data = file_path.read_text(encoding="utf-8-sig", errors="replace")
        dataset.row_count = len(raw_df)
        dataset.column_count = len(raw_df.columns)
        dataset.ai_analysis_data = None
        await db.commit()
        await db.refresh(dataset)

        profile = DataCleaner.profile_dataset_for_cleaning(raw_df)
        profile["has_raw_backup"] = True
        return {
            "message": "Dataset successfully restored to original state.",
            "dataset_id": dataset.id,
            "profile": profile,
            "preview": dataframe_to_preview(raw_df, 50),
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to restore original dataset: {str(exc)}")


@router.get("/{dataset_id}/export")
async def export_dataset(
    dataset_id: int,
    format: str = "csv",
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Export dataset in CSV, Excel (xlsx), Parquet, or JSON via memory-efficient streaming response."""
    dataset, file_path = await get_dataset_or_404(dataset_id, current_user.id, db)

    try:
        df = load_dataset_df(file_path)
        return export_dataframe_to_stream(
            df=df,
            export_format=format,
            filename=dataset.name,
        )
    except Exception as exp_err:
        raise HTTPException(
            status_code=400,
            detail=f"Export failed: {str(exp_err)}",
        )


class ScenarioForecastRequest(BaseModel):
    query: str
    chat_history: list[dict] | None = None
    target_column: str | None = None
    date_column: str | None = None
    forecast_horizon: int | None = None
    model_type: str = "auto"


@router.post("/{dataset_id}/scenario-forecast")
async def run_dataset_scenario_forecast(
    dataset_id: int,
    payload: ScenarioForecastRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Execute Agentic Conversational Scenario Forecasting (ATSF)."""
    dataset, file_path = await get_dataset_or_404(dataset_id, current_user.id, db)

    try:
        df = load_dataset_df(file_path)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to read dataset for scenario forecasting: {str(exc)}",
        )

    try:
        scenario_result = await asyncio.to_thread(
            AgenticForecastingOrchestrator.execute,
            df=df,
            query=payload.query,
            chat_history=payload.chat_history,
            target_column=payload.target_column,
            date_column=payload.date_column,
            forecast_horizon=payload.forecast_horizon,
            model_type=payload.model_type,
        )

        try:
            audit_log = AuditLog(
                user_id=current_user.id,
                action="SCENARIO_FORECAST",
                resource_type="dataset",
                resource_id=str(dataset_id),
                details=json.dumps({
                    "query": payload.query,
                    "scenario_name": scenario_result.get("scenario_name"),
                    "target_column": scenario_result.get("target_column"),
                }),
                timestamp=datetime.now(timezone.utc).replace(tzinfo=None),
            )
            db.add(audit_log)
            await db.commit()
        except Exception as audit_err:
            logger.debug("Could not log scenario forecast run: %s", audit_err)

        return scenario_result

    except ValueError as val_err:
        raise HTTPException(
            status_code=400,
            detail=str(val_err),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Scenario forecasting error: {str(exc)}",
        )


@router.get("/")
async def get_datasets(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Dataset)
        .options(defer(Dataset.csv_data), defer(Dataset.ai_analysis_data))
        .where(Dataset.user_id == current_user.id)
        .order_by(Dataset.created_at.desc())
    )
    return result.scalars().all()


@router.get("/{dataset_id}/profile")
async def get_dataset_profile(
    dataset_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    dataset, file_path = await get_dataset_or_404(dataset_id, current_user.id, db)
    profile = profile_csv(str(file_path))
    return {
        "dataset_id": dataset.id,
        "dataset_name": dataset.name,
        "profile": profile,
    }


@router.get("/{dataset_id}/statistics")
async def get_dataset_statistics(
    dataset_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    dataset, file_path = await get_dataset_or_404(dataset_id, current_user.id, db)
    try:
        statistics = calculate_statistics(str(file_path))
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Unable to calculate statistics: {str(exc)}",
        )

    return {
        "dataset_id": dataset.id,
        "dataset_name": dataset.name,
        "statistics": statistics,
    }


@router.get("/{dataset_id}/quality")
async def get_dataset_quality(
    dataset_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    dataset, file_path = await get_dataset_or_404(dataset_id, current_user.id, db)
    try:
        quality = analyze_data_quality(str(file_path))
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Unable to analyze data quality: {str(exc)}",
        )

    return {
        "dataset_id": dataset.id,
        "dataset_name": dataset.name,
        "quality": quality,
    }


@router.get("/{dataset_id}/summary")
async def get_dataset_summary(
    dataset_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    dataset, file_path = await get_dataset_or_404(dataset_id, current_user.id, db)
    try:
        profile = profile_csv(str(file_path))
        statistics = calculate_statistics(str(file_path))
        quality = analyze_data_quality(str(file_path))
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Unable to analyze dataset: {str(exc)}",
        )

    return {
        "dataset": {
            "id": dataset.id,
            "name": dataset.name,
            "file_path": dataset.file_path,
            "row_count": dataset.row_count,
            "column_count": dataset.column_count,
            "created_at": dataset.created_at,
        },
        "profile": profile,
        "statistics": statistics,
        "quality": quality,
    }


@router.get("/{dataset_id}/visualizations")
async def get_dataset_visualizations(
    dataset_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    dataset, file_path = await get_dataset_or_404(dataset_id, current_user.id, db)
    try:
        visualization_data = generate_visualization_data(str(file_path))
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Unable to generate visualization data: {str(exc)}",
        )

    return {
        "dataset_id": dataset.id,
        "dataset_name": dataset.name,
        "visualizations": visualization_data,
    }


@router.get("/{dataset_id}/insights")
async def get_dataset_insights(
    dataset_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    dataset, file_path = await get_dataset_or_404(dataset_id, current_user.id, db)
    try:
        statistics = calculate_statistics(str(file_path))
        quality = analyze_data_quality(str(file_path))
        visualizations = generate_visualization_data(str(file_path))
        correlations = visualizations.get("correlations", {})
        insights = generate_insights(statistics, quality, correlations)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Unable to generate insights: {str(exc)}",
        )

    return {
        "dataset_id": dataset.id,
        "dataset_name": dataset.name,
        "insights": insights,
    }


@router.get("/{dataset_id}/ai-analysis")
async def get_dataset_ai_analysis(
    dataset_id: int,
    regenerate: bool = False,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    dataset, file_path = await get_dataset_or_404(dataset_id, current_user.id, db)

    # Return cached analysis if present and not forced to regenerate
    if dataset.ai_analysis_data and not regenerate:
        try:
            cached_data = json.loads(dataset.ai_analysis_data)
            cached_data["cached"] = True
            return {
                "dataset_id": dataset.id,
                "dataset_name": dataset.name,
                "analysis": cached_data,
            }
        except Exception:
            pass

    try:
        statistics = calculate_statistics(str(file_path))
        quality = analyze_data_quality(str(file_path))
        visualizations = generate_visualization_data(str(file_path))
        correlations = visualizations.get("correlations", {})
        insights = generate_insights(statistics, quality, correlations)
        context = build_analysis_context(statistics, quality, insights, correlations)
        prompt = build_analysis_prompt(context)
        ai_analysis = await ask_ai_async(prompt, context)
        ai_analysis["cached"] = False

        # Persist to database
        try:
            dataset.ai_analysis_data = json.dumps(ai_analysis)
            await db.commit()
            await db.refresh(dataset)
        except Exception as db_save_err:
            logger.debug("Could not persist ai_analysis_data: %s", db_save_err)

        return {
            "dataset_id": dataset.id,
            "dataset_name": dataset.name,
            "analysis": ai_analysis,
        }
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"AI analysis error: {str(exc)}",
        )


@router.post("/{dataset_id}/regenerate-ai-analysis")
async def regenerate_dataset_ai_analysis(
    dataset_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Force re-generation of AI executive analysis and persist updated report."""
    return await get_dataset_ai_analysis(
        dataset_id=dataset_id,
        regenerate=True,
        current_user=current_user,
        db=db,
    )


@router.get("/{dataset_id}/analysis")
async def get_dataset_analysis(
    dataset_id: int,
    regenerate: bool = False,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    dataset, file_path = await get_dataset_or_404(dataset_id, current_user.id, db)

    try:
        # Generate complete EDA payload
        profile = profile_csv(str(file_path))
        statistics = calculate_statistics(str(file_path))
        quality = analyze_data_quality(str(file_path))
        visualizations = generate_visualization_data(str(file_path))
        correlations = visualizations.get("correlations", {})
        insights = generate_insights(statistics, quality, correlations)

        ai_analysis = None
        # Check if cached AI report already exists in database
        if dataset.ai_analysis_data and not regenerate:
            try:
                ai_analysis = json.loads(dataset.ai_analysis_data)
                ai_analysis["cached"] = True
            except Exception:
                ai_analysis = None

        if ai_analysis is None:
            context = build_analysis_context(
                statistics=statistics,
                quality=quality,
                insights=insights,
                correlations=correlations,
            )
            prompt = build_analysis_prompt(context)

            # Non-blocking async AI analysis
            ai_analysis = await ask_ai_async(prompt, context)
            ai_analysis["cached"] = False

            # Persist to database so subsequent visits load instantly
            try:
                dataset.ai_analysis_data = json.dumps(ai_analysis)
                await db.commit()
                await db.refresh(dataset)
            except Exception as db_save_err:
                logger.debug("Could not persist ai_analysis_data: %s", db_save_err)

        return {
            "dataset": {
                "id": dataset.id,
                "name": dataset.name,
                "file_path": dataset.file_path,
                "row_count": dataset.row_count,
                "column_count": dataset.column_count,
                "created_at": dataset.created_at,
            },
            "profile": profile,
            "statistics": statistics,
            "quality": quality,
            "visualizations": visualizations,
            "correlations": correlations,
            "insights": insights,
            "ai_analysis": ai_analysis,
        }

    except Exception as exc:
        logger.error("Dataset analysis error: %s", exc)
        raise HTTPException(
            status_code=500,
            detail=f"Unable to generate dataset analysis: {str(exc)}",
        )