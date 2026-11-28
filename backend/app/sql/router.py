import asyncio
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.dependencies import get_current_user
from app.database.database import get_db
from app.datasets.storage import get_dataset_or_404
from app.models.query_history import QueryHistory
from app.models.user import User
from app.sql.sql_engine import execute_sql_query, get_dataset_schema
from app.sql.sql_generator import (
    explain_query_result,
    generate_sql_from_nl,
    generate_suggested_questions,
    get_active_ai_provider,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/datasets",
    tags=["SQL Analyst"],
)


class SqlQueryRequest(BaseModel):
    query: Optional[str] = None  # Natural language query
    sql: Optional[str] = None  # Raw SQL query
    mode: str = "nl"  # "nl" or "raw_sql"


class QueryHistoryResponse(BaseModel):
    id: int
    question: str
    generated_sql: str
    execution_time: Optional[int] = None
    created_at: datetime

    model_config = ConfigDict(
        from_attributes=True
    )


@router.get("/{dataset_id}/sql/schema")
async def get_sql_schema(
    dataset_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    dataset, file_path = await get_dataset_or_404(dataset_id, current_user.id, db)
    try:
        schema = await asyncio.to_thread(get_dataset_schema, str(file_path))
        suggestions = await asyncio.to_thread(generate_suggested_questions, schema)
        return {
            "dataset_id": dataset.id,
            "dataset_name": dataset.name,
            "schema": schema,
            "suggested_questions": suggestions,
        }
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unable to read schema: {str(exc)}",
        )


@router.post("/{dataset_id}/sql/query")
async def execute_query_endpoint(
    dataset_id: int,
    payload: SqlQueryRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    dataset, file_path = await get_dataset_or_404(dataset_id, current_user.id, db)
    schema = await asyncio.to_thread(get_dataset_schema, str(file_path))
    suggested = await asyncio.to_thread(generate_suggested_questions, schema)

    # 1. Determine SQL to execute
    if payload.mode == "raw_sql" and payload.sql:
        sql_to_run = payload.sql.strip()
        question = payload.query or "Custom SQL Query"
    elif payload.query:
        question = payload.query.strip()
        try:
            sql_to_run = await asyncio.to_thread(generate_sql_from_nl, question, schema)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unable to generate SQL: {str(exc)}",
            )
    elif payload.sql:
        sql_to_run = payload.sql.strip()
        question = "Custom SQL Query"
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please provide either a natural language query or a SQL query.",
        )

    # 2. Execute SQL with strict validation (non-blocking thread)
    try:
        query_result = await asyncio.to_thread(execute_sql_query, str(file_path), sql_to_run)
    except ValueError as val_err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(val_err),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Query execution failed: {str(exc)}",
        )

    # 3. Grounded Explanation
    explanation = await asyncio.to_thread(explain_query_result, question, query_result["sql"], query_result)
    ai_provider = get_active_ai_provider()

    # 4. Record to QueryHistory
    try:
        history_entry = QueryHistory(
            user_id=current_user.id,
            dataset_id=dataset.id,
            question=question,
            generated_sql=query_result["sql"],
            execution_time=query_result.get("execution_time_ms"),
            created_at=datetime.now(timezone.utc).replace(tzinfo=None),
        )
        db.add(history_entry)
        await db.commit()
    except Exception as history_err:
        logger.debug("Could not record query history: %s", history_err)

    return {
        "dataset_id": dataset.id,
        "dataset_name": dataset.name,
        "question": question,
        "sql": query_result["sql"],
        "columns": query_result["columns"],
        "rows": query_result["rows"],
        "row_count": query_result["row_count"],
        "total_dataset_rows": query_result.get("total_dataset_rows", 0),
        "scanned_percentage": query_result.get("scanned_percentage", 100.0),
        "is_aggregate": query_result.get("is_aggregate", False),
        "execution_time_ms": query_result["execution_time_ms"],
        "explanation": explanation,
        "suggested_questions": suggested,
        "ai_provider": ai_provider,
    }


@router.get("/{dataset_id}/sql/history", response_model=List[QueryHistoryResponse])
async def get_query_history(
    dataset_id: int,
    limit: int = 20,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Retrieve recent SQL query history for the specified dataset."""
    dataset, _ = await get_dataset_or_404(dataset_id, current_user.id, db)
    result = await db.execute(
        select(QueryHistory)
        .where(
            QueryHistory.dataset_id == dataset.id,
            QueryHistory.user_id == current_user.id,
        )
        .order_by(desc(QueryHistory.created_at))
        .limit(max(1, min(100, limit)))
    )
    return result.scalars().all()
