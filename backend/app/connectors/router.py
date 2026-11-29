import asyncio
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.dependencies import get_registered_user as get_current_user
from app.config import settings
from app.connectors.relational import RelationalConnector
from app.connectors.safety import safe_dataset_filename, validate_external_db_url
from app.database.database import get_db
from app.datasets.storage import get_upload_dir
from app.models.dataset import Dataset
from app.models.user import User

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/connectors",
    tags=["Live Data Connectors"],
)


class TestConnectionRequest(BaseModel):
    connector_type: str  # "postgres" | "mysql" | "sqlite"
    db_url: str


class SyncDatasetRequest(BaseModel):
    connector_type: str
    db_url: str
    table_name: str
    dataset_name: str
    cursor_column: Optional[str] = None


def _check_url(db_url: str) -> None:
    try:
        validate_external_db_url(db_url, allow_private=settings.allow_private_connector_hosts)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))


@router.post("/test")
async def test_connector_endpoint(
    payload: TestConnectionRequest,
    current_user: User = Depends(get_current_user),
):
    """Test live external database connectivity."""
    _check_url(payload.db_url)
    connector = RelationalConnector({"db_url": payload.db_url})

    # Run synchronous connector in thread pool to avoid blocking event loop
    is_ok = await asyncio.to_thread(connector.test_connection)
    if not is_ok:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Failed to connect to target external database.",
        )

    schema_tables = await asyncio.to_thread(connector.fetch_schema)
    return {
        "status": "connected",
        "tables_found": len(schema_tables),
        "tables": schema_tables,
    }


@router.post("/sync", status_code=status.HTTP_201_CREATED)
async def sync_connector_dataset(
    payload: SyncDatasetRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Pull a table from an external relational database and save it as a new Dataset.
    Supports incremental sync via an optional cursor column (e.g. updated_at or primary key).
    """
    _check_url(payload.db_url)
    connector = RelationalConnector({"db_url": payload.db_url})

    # Test connection first
    is_ok = await asyncio.to_thread(connector.test_connection)
    if not is_ok:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Failed to connect to external database.",
        )

    # Fetch data in thread pool (synchronous SQLAlchemy)
    try:
        df, last_cursor = await asyncio.to_thread(
            connector.fetch_data,
            table_name=payload.table_name,
            incremental_cursor=None,
            limit=settings.connector_max_rows + 1,  # one extra row tells us the table was truncated
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to fetch data from table '{payload.table_name}': {str(exc)}",
        )

    if df.empty:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Table '{payload.table_name}' returned no data.",
        )

    cap = settings.connector_max_rows
    truncated = len(df) > cap
    if truncated:
        df = df.head(cap)

    # Persist to disk
    upload_dir = get_upload_dir()
    user_dir = upload_dir / str(current_user.id)
    user_dir.mkdir(parents=True, exist_ok=True)

    safe_name = safe_dataset_filename(payload.dataset_name)
    file_path = user_dir / f"{safe_name}.csv"
    counter = 1
    while file_path.exists():
        file_path = user_dir / f"{safe_name}_{counter}.csv"
        counter += 1

    df.to_csv(file_path, index=False, encoding="utf-8-sig")
    csv_text = file_path.read_text(encoding="utf-8-sig", errors="replace")

    # Save dataset record
    dataset = Dataset(
        name=payload.dataset_name,
        file_path=str(file_path),
        csv_data=csv_text,
        row_count=len(df),
        column_count=len(df.columns),
        user_id=current_user.id,
        created_at=datetime.now(timezone.utc).replace(tzinfo=None),
    )
    db.add(dataset)
    await db.commit()
    await db.refresh(dataset)

    logger.info(
        "Connector sync: user_id=%s synced table=%s rows=%d as dataset_id=%s",
        current_user.id,
        payload.table_name,
        len(df),
        dataset.id,
    )

    return {
        "dataset_id": dataset.id,
        "dataset_name": dataset.name,
        "rows_synced": len(df),
        "columns": list(df.columns),
        "truncated": truncated,
        "row_limit": cap,
        "last_cursor": str(last_cursor) if last_cursor is not None else None,
    }
