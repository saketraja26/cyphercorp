import os
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
from fastapi import HTTPException, status
from sqlalchemy import inspect, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.dataset import Dataset

BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_UPLOAD_DIR = BACKEND_DIR / "uploads"


def get_upload_dir() -> Path:
    """Return the base upload directory and ensure it exists."""
    upload_dir = Path(os.getenv("UPLOAD_DIR", str(DEFAULT_UPLOAD_DIR)))
    upload_dir.mkdir(parents=True, exist_ok=True)
    return upload_dir


class ObjectStorageClient:
    """
    S3-compatible Object Storage Client with automatic local disk fallback.
    Supports AWS S3, MinIO, or custom S3-compatible endpoints.
    """

    def __init__(self):
        self.bucket_name = os.getenv("S3_BUCKET_NAME") or os.getenv("AWS_S3_BUCKET")
        self.endpoint_url = os.getenv("S3_ENDPOINT_URL")
        self.aws_access_key_id = os.getenv("AWS_ACCESS_KEY_ID")
        self.aws_secret_access_key = os.getenv("AWS_SECRET_ACCESS_KEY")
        self.aws_region = os.getenv("AWS_REGION", "us-east-1")
        self._s3_client = None

        if self.bucket_name:
            try:
                import boto3
                kwargs = {"region_name": self.aws_region}
                if self.endpoint_url:
                    kwargs["endpoint_url"] = self.endpoint_url
                if self.aws_access_key_id and self.aws_secret_access_key:
                    kwargs["aws_access_key_id"] = self.aws_access_key_id
                    kwargs["aws_secret_access_key"] = self.aws_secret_access_key
                self._s3_client = boto3.client("s3", **kwargs)
            except Exception:
                self._s3_client = None

    @property
    def is_s3_enabled(self) -> bool:
        return self.bucket_name is not None and self._s3_client is not None

    def upload_file(self, local_path: Path, object_key: str) -> bool:
        """Upload local file to object storage if enabled."""
        if not self.is_s3_enabled:
            return False
        try:
            self._s3_client.upload_file(str(local_path), self.bucket_name, object_key)
            return True
        except Exception:
            return False

    def download_file(self, object_key: str, local_path: Path) -> bool:
        """Download file from object storage to local path."""
        if not self.is_s3_enabled:
            return False
        try:
            local_path.parent.mkdir(parents=True, exist_ok=True)
            self._s3_client.download_file(self.bucket_name, object_key, str(local_path))
            return local_path.is_file()
        except Exception:
            return False


storage_client = ObjectStorageClient()


def get_dataset_parquet_path(dataset: Dataset) -> Path:
    """
    Return local path to dataset Parquet file.
    If missing, automatically converts local CSV to Parquet or restores from S3/DB.
    """
    upload_base = get_upload_dir()
    user_id_str = str(dataset.user_id) if dataset.user_id else "default"
    user_dir = upload_base / user_id_str

    # 1. Primary parquet path check
    primary_path = Path(dataset.file_path)
    parquet_path = primary_path.with_suffix(".parquet") if primary_path.suffix.lower() != ".parquet" else primary_path
    
    if parquet_path.is_file():
        return parquet_path

    # Check user dir alternative for parquet
    alt_parquet = user_dir / f"{Path(dataset.name).stem}.parquet"
    if alt_parquet.is_file():
        return alt_parquet

    # 2. Check S3 object storage
    s3_key = f"datasets/{user_id_str}/{alt_parquet.name}"
    if storage_client.download_file(s3_key, alt_parquet):
        return alt_parquet

    # 3. Ensure CSV is available locally and convert to Parquet
    csv_path = ensure_dataset_file(dataset)
    try:
        df = pd.read_csv(csv_path)
        alt_parquet.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(alt_parquet, index=False, engine="pyarrow")
        # Sync to S3 if enabled
        storage_client.upload_file(alt_parquet, s3_key)
        return alt_parquet
    except Exception:
        # Fallback to csv path if parquet conversion fails
        return csv_path


def ensure_dataset_file(dataset: Dataset) -> Path:
    """
    Ensure the dataset file (CSV/Parquet) is available on local disk.
    Restores from S3 object storage or database `csv_data` if missing.
    """
    upload_base = get_upload_dir()
    primary_path = Path(dataset.file_path)

    # 1. If already on disk at recorded path
    if primary_path.is_file():
        return primary_path

    # 2. Check alternative relative/absolute paths
    user_id_str = str(dataset.user_id) if dataset.user_id else "default"
    alt_paths = [
        upload_base / user_id_str / primary_path.name,
        Path("uploads") / user_id_str / primary_path.name,
        BACKEND_DIR / primary_path,
        BACKEND_DIR / "uploads" / user_id_str / f"{dataset.name}.csv",
    ]
    for alt in alt_paths:
        if alt.is_file():
            return alt

    # 3. Try S3 Object Storage download
    s3_key = f"datasets/{user_id_str}/{primary_path.name}"
    target_path = upload_base / user_id_str / primary_path.name
    if storage_client.download_file(s3_key, target_path):
        return target_path

    # 4. Safely check and extract `csv_data` without triggering async greenlet lazy-load
    csv_content = None
    try:
        insp = inspect(dataset)
        if "csv_data" not in insp.unloaded:
            csv_content = dataset.csv_data
    except Exception:
        try:
            csv_content = getattr(dataset, "csv_data", None)
        except Exception:
            csv_content = None

    if csv_content:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            target_path.write_text(csv_content, encoding="utf-8-sig")
            return target_path
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to restore dataset from database: {str(exc)}",
            )

    # 5. If neither disk, S3, nor DB has content
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=(
            f"Dataset '{dataset.name}' is no longer available on the cloud instance. "
            "Please re-upload your CSV file to continue analysis."
        ),
    )


def load_dataset_df(file_path: Path | str) -> pd.DataFrame:
    """
    Standardized helper to load a DataFrame from disk.
    Supports CSV, Parquet, and handles encoding seamlessly.
    """
    p = Path(file_path)
    if not p.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Dataset file '{p.name}' not found on disk.",
        )
    suffix = p.suffix.lower()
    if suffix in (".parquet", ".pq"):
        return pd.read_parquet(p)
    return pd.read_csv(p, encoding="utf-8-sig")


async def get_dataset_or_404(
    dataset_id: int,
    user_id: int,
    db: AsyncSession,
) -> Tuple[Dataset, Path]:
    """
    Standardized dependency/helper to fetch and verify dataset ownership,
    and guarantee file existence on disk.
    """
    result = await db.execute(
        select(Dataset).where(
            Dataset.id == dataset_id,
            Dataset.user_id == user_id,
        )
    )
    dataset = result.scalar_one_or_none()
    if dataset is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset not found.",
        )
    file_path = ensure_dataset_file(dataset)
    return dataset, file_path
