import asyncio
import logging
import re
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.dependencies import get_current_user
from app.database.database import get_db
from app.datasets.storage import get_dataset_or_404, load_dataset_df
from app.ml.forecast_candidates import describe_forecast_candidates
from app.ml.forecaster import ForecastingEngine
from app.ml.predictor import predict_sample
from app.ml.preprocessor import get_target_candidates
from app.ml.trainer import MODELS_DIR, train_automl_pipeline
from app.models.user import User

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/datasets",
    tags=["AutoML Engine"],
)


class TrainModelRequest(BaseModel):
    target_column: str
    excluded_features: list[str] | None = None
    included_features: list[str] | None = None
    selected_algorithm: str | None = None


def resolve_model_path(dataset_id: int, requested: str | None) -> Path | None:
    """Pick the trained-model file to use for a dataset, never trusting a client-supplied path.

    The file is loaded with joblib (pickle), so it must be one this server wrote for THIS dataset.
    Only the file's name is taken from the client; it must match this dataset's naming pattern and
    live directly inside MODELS_DIR. Anything else (absolute paths, "..", another dataset's model)
    is ignored and we fall back to the dataset's own latest model.
    """
    models_dir = MODELS_DIR.resolve()
    own_name = re.compile(rf"^(?:model_ds_{dataset_id}_[^/\\]+\.joblib|ds_{dataset_id}_model\.joblib)$")

    def inside(p: Path) -> bool:
        try:
            return p.resolve().parent == models_dir and p.is_file()
        except OSError:
            return False

    if requested:
        name = Path(str(requested).replace("\\", "/")).name
        if own_name.match(name) and inside(models_dir / name):
            return models_dir / name

    fixed = models_dir / f"ds_{dataset_id}_model.joblib"
    if inside(fixed):
        return fixed
    matches = [p for p in models_dir.glob(f"model_ds_{dataset_id}_*.joblib") if inside(p)]
    if matches:
        return max(matches, key=lambda p: p.stat().st_mtime)
    return None


class PredictRequest(BaseModel):
    model_file: str
    features: dict[str, Any]
    selected_model_name: str | None = None


class ForecastRequest(BaseModel):
    target_column: str
    date_column: str
    forecast_horizon: int = 30
    frequency: str = "auto"
    model_type: str = "auto"  # prophet, random_forest, gradient_boosting, auto
    confidence_interval: float = 0.95
    aggregation: str = "mean"  # "sum" to add values up per period (revenue), "mean" to average
    resample: str | None = None  # None | "W" weekly | "MS" monthly roll-up



@router.get("/{dataset_id}/ml/targets")
async def get_ml_target_candidates(
    dataset_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    dataset, file_path = await get_dataset_or_404(dataset_id, current_user.id, db)
    try:
        analysis_payload = get_target_candidates(str(file_path))
        return {
            "dataset_id": dataset.id,
            "dataset_name": dataset.name,
            "target_candidates": analysis_payload.get("target_candidates", []),
            "recommended_target": analysis_payload.get("recommended_target", ""),
            "identifier_columns": analysis_payload.get("identifier_columns", []),
            "recommendation_banner": analysis_payload.get("recommendation_banner", ""),
            "feature_intelligence": analysis_payload.get("feature_intelligence", []),
        }
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unable to extract target candidates: {str(exc)}",
        )


@router.get("/{dataset_id}/ml/benchmark")
async def get_dataset_benchmark(
    dataset_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    dataset, file_path = await get_dataset_or_404(dataset_id, current_user.id, db)
    benchmark_path = MODELS_DIR / f"benchmark_ds_{dataset.id}.joblib"
    if benchmark_path.exists():
        try:
            cached_data = joblib.load(benchmark_path)
            return cached_data
        except Exception:
            pass

    return {"benchmark": None}


@router.post("/{dataset_id}/ml/train")
async def train_dataset_models(
    dataset_id: int,
    payload: TrainModelRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    dataset, file_path = await get_dataset_or_404(dataset_id, current_user.id, db)
    try:
        # Non-blocking async thread execution to keep server responsive
        training_result = await asyncio.to_thread(
            train_automl_pipeline,
            file_path=str(file_path),
            target_column=payload.target_column,
            dataset_id=dataset.id,
            excluded_features=payload.excluded_features,
            included_features=payload.included_features,
        )
        return training_result
    except ValueError as val_err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(val_err),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Model training failed: {str(exc)}",
        )


@router.post("/{dataset_id}/ml/predict")
async def predict_dataset_sample(
    dataset_id: int,
    payload: PredictRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Run real-time inference sample prediction using trained AutoML artifact."""
    dataset, file_path = await get_dataset_or_404(dataset_id, current_user.id, db)

    model_path = resolve_model_path(dataset.id, payload.model_file)

    if model_path is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No trained model artifact found for dataset {dataset.id}. Please train models first.",
        )

    try:
        prediction_result = await asyncio.to_thread(
            predict_sample,
            model_path=str(model_path),
            input_data=payload.features,
        )
        return prediction_result
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Prediction error: {str(exc)}",
        )


@router.get("/{dataset_id}/forecast/candidates")
async def get_forecast_candidates(
    dataset_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Detect available date columns and numeric target columns for forecasting."""
    dataset, file_path = await get_dataset_or_404(dataset_id, current_user.id, db)

    try:
        df = load_dataset_df(file_path)
        return {
            "dataset_id": dataset.id,
            "dataset_name": dataset.name,
            **describe_forecast_candidates(df),
        }
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unable to extract forecast candidates: {str(exc)}",
        )


@router.post("/{dataset_id}/forecast")
async def run_dataset_forecast(
    dataset_id: int,
    payload: ForecastRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Execute time-series forecasting on the dataset using Prophet or Sklearn Regressors."""
    dataset, file_path = await get_dataset_or_404(dataset_id, current_user.id, db)

    try:
        df = load_dataset_df(file_path)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read dataset for forecasting: {str(exc)}",
        )

    try:
        # Non-blocking async execution
        forecast_result = await asyncio.to_thread(
            ForecastingEngine.forecast,
            df=df,
            target_column=payload.target_column,
            date_column=payload.date_column,
            forecast_horizon=payload.forecast_horizon,
            frequency=payload.frequency,
            model_type=payload.model_type,
            confidence_interval=payload.confidence_interval,
            aggregation=payload.aggregation,
            resample=payload.resample,
        )
        return forecast_result
    except ValueError as val_err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(val_err),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Forecasting engine error: {str(exc)}",
        )

