from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.dependencies import get_current_user
from app.database.database import get_db
from app.models.metric import Metric
from app.models.user import User

router = APIRouter(
    prefix="/semantics/metrics",
    tags=["Semantic Metrics Layer"],
)


class MetricCreate(BaseModel):
    name: str
    expression: str
    description: Optional[str] = None
    synonyms: Optional[str] = None


class MetricResponse(BaseModel):
    id: Optional[int] = None
    name: str
    expression: str
    description: Optional[str] = None
    synonyms: Optional[str] = None

    class Config:
        from_attributes = True


@router.get("/", response_model=List[MetricResponse])
async def list_metrics(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Retrieve the caller's own metric glossary items."""
    res = await db.execute(select(Metric).where(Metric.user_id == current_user.id))
    return res.scalars().all()


@router.post("/", response_model=MetricResponse, status_code=status.HTTP_201_CREATED)
async def create_metric(
    data: MetricCreate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):

    """Register a new semantic metric definition (e.g. 'revenue' -> 'SUM(order_total)')."""
    metric = Metric(
        name=data.name.lower().strip(),
        expression=data.expression.strip(),
        description=data.description,
        synonyms=data.synonyms.lower().strip() if data.synonyms else None,
        user_id=current_user.id,
    )
    db.add(metric)
    await db.commit()
    await db.refresh(metric)
    return metric


@router.delete("/{metric_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_metric(
    metric_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Delete a metric definition."""
    # Only the owner can delete a metric; others get the same 404 so existence is not revealed.
    res = await db.execute(select(Metric).where(Metric.id == metric_id, Metric.user_id == current_user.id))
    metric = res.scalar_one_or_none()
    if not metric:
        raise HTTPException(status_code=404, detail="Metric not found.")
    await db.delete(metric)
    await db.commit()
