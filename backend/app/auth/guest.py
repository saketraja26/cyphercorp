"""Guest mode: anonymous, time-limited sessions.

A guest is an ordinary ``User`` row flagged ``is_guest`` with an expiry. It gets a
normal JWT, so every existing router (datasets, SQL, ML ...) works unchanged and each
guest's data stays isolated by ``user_id``. Expired guests and everything they own are
deleted by ``cleanup_expired_guests`` (run periodically from the app lifespan).
"""
import asyncio
import logging
import secrets
import shutil
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone

from fastapi import HTTPException, status
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.models.user import User

logger = logging.getLogger(__name__)

GUEST_EMAIL_DOMAIN = "guest.cyphercorp.in"

_ip_hits: dict[str, deque] = defaultdict(deque)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def next_guest_expiry(created_at: datetime, now: datetime | None = None) -> datetime:
    """When a guest session should end if it is active right now: idle timeout, capped by the hard limit."""
    now = now or _utcnow()
    return min(
        created_at + timedelta(hours=settings.guest_session_hours),
        now + timedelta(minutes=settings.guest_idle_minutes),
    )


async def touch_guest(db: AsyncSession, user: User) -> None:
    """Activity keeps a guest session alive. Writes at most about once a minute."""
    if not getattr(user, "is_guest", False) or user.guest_expires_at is None:
        return
    new_expiry = next_guest_expiry(user.created_at)
    if new_expiry - user.guest_expires_at > timedelta(seconds=60):
        user.guest_expires_at = new_expiry
        await db.commit()


def check_guest_rate_limit(ip: str) -> None:
    """Limit how many guest sessions one IP can open per hour (in-memory, per process)."""
    now = time.monotonic()
    window = 3600.0
    hits = _ip_hits[ip]
    while hits and now - hits[0] > window:
        hits.popleft()
    if len(hits) >= settings.guest_sessions_per_ip_per_hour:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many guest sessions from this network. Please sign in or try again later.",
        )
    hits.append(now)


async def create_guest_user(db: AsyncSession) -> User:
    token = secrets.token_hex(8)
    user = User(
        name="Guest",
        email=f"guest-{token}@{GUEST_EMAIL_DOMAIN}",
        # Unusable: not a valid hash, so password login can never succeed.
        password_hash="!guest-no-password",
        is_guest=True,
        guest_expires_at=next_guest_expiry(_utcnow()),
        created_at=_utcnow(),
    )
    db.add(user)
    await db.commit()
    await db.refresh(user)
    return user


def is_expired_guest(user: User) -> bool:
    return bool(
        getattr(user, "is_guest", False)
        and user.guest_expires_at is not None
        and user.guest_expires_at <= _utcnow()
    )


def guest_upload_limits(user: User) -> tuple[int, int, int] | None:
    """(max_bytes, max_rows, max_datasets) for guests, or None for registered users."""
    if not getattr(user, "is_guest", False):
        return None
    return (
        settings.guest_max_file_bytes,
        settings.guest_max_rows,
        settings.guest_max_datasets,
    )


async def enforce_guest_dataset_cap(db: AsyncSession, user: User) -> None:
    """Guests may only hold a few datasets (set in settings); registered users are not limited here."""
    limits = guest_upload_limits(user)
    if not limits:
        return
    from sqlalchemy import func

    from app.models.dataset import Dataset

    count = await db.scalar(select(func.count(Dataset.id)).where(Dataset.user_id == user.id))
    if (count or 0) >= limits[2]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Guest sessions can hold {limits[2]} datasets. Sign in to save more.",
        )


def enforce_guest_rows(user: User, n_rows: int) -> None:
    limits = guest_upload_limits(user)
    if limits and n_rows > limits[1]:
        raise HTTPException(
            status_code=413,
            detail=f"Guest sessions are limited to {limits[1]:,} rows. Sign in to upload larger files.",
        )


async def _delete_users(db: AsyncSession, user_ids: list[int]) -> None:
    from app.datasets.storage import get_upload_dir
    from app.models.dataset import Dataset
    from app.models.experiment import Experiment
    from app.models.metric import Metric
    from app.models.ml_model import MLModel
    from app.models.query_history import QueryHistory
    from app.models.workspace import Membership, Workspace

    ds_ids = select(Dataset.id).where(Dataset.user_id.in_(user_ids))
    exp_ids = select(Experiment.id).where(Experiment.dataset_id.in_(ds_ids))
    ws_ids = select(Workspace.id).where(Workspace.owner_user_id.in_(user_ids))

    await db.execute(delete(MLModel).where(MLModel.experiment_id.in_(exp_ids)))
    await db.execute(delete(Experiment).where(Experiment.dataset_id.in_(ds_ids)))
    await db.execute(delete(QueryHistory).where(QueryHistory.user_id.in_(user_ids)))
    await db.execute(delete(Metric).where(Metric.user_id.in_(user_ids)))
    await db.execute(delete(Dataset).where(Dataset.user_id.in_(user_ids)))
    await db.execute(delete(Membership).where(Membership.user_id.in_(user_ids)))
    await db.execute(delete(Membership).where(Membership.workspace_id.in_(ws_ids)))
    await db.execute(delete(Workspace).where(Workspace.owner_user_id.in_(user_ids)))
    await db.execute(delete(User).where(User.id.in_(user_ids)))
    await db.commit()

    base = get_upload_dir()
    for uid in user_ids:
        shutil.rmtree(base / str(uid), ignore_errors=True)


async def cleanup_expired_guests(db: AsyncSession) -> int:
    """Delete expired guest accounts and all their data. Returns how many were removed."""
    result = await db.execute(
        select(User.id).where(
            User.is_guest.is_(True),
            User.guest_expires_at.is_not(None),
            User.guest_expires_at <= _utcnow(),
        )
    )
    ids = [row[0] for row in result.all()]
    if not ids:
        return 0
    await _delete_users(db, ids)
    logger.info("Guest cleanup removed %d expired session(s)", len(ids))
    return len(ids)


async def guest_cleanup_loop() -> None:
    from app.database.database import AsyncSessionLocal

    while True:
        try:
            async with AsyncSessionLocal() as db:
                await cleanup_expired_guests(db)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Guest cleanup failed")
        await asyncio.sleep(settings.guest_cleanup_interval_seconds)
