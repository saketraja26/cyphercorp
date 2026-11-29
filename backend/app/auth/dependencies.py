import logging

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.security import decode_access_token
from app.database.database import get_db
from app.models.user import User

logger = logging.getLogger(__name__)

bearer_scheme = HTTPBearer()


async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
    db: AsyncSession = Depends(get_db),
):
    token = credentials.credentials

    try:
        user_id = decode_access_token(token)
    except ValueError:
        logger.debug("Auth failed: invalid or expired token")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    result = await db.execute(
        select(User).where(User.id == user_id)
    )

    user = result.scalar_one_or_none()

    if user is None:
        logger.debug("Auth failed: no user found for id=%s", user_id)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found",
            headers={"WWW-Authenticate": "Bearer"},
        )

    from app.auth.guest import is_expired_guest, touch_guest

    if is_expired_guest(user):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Guest session expired. Sign in to keep your work.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    await touch_guest(db, user)  # being active keeps a guest session alive

    logger.debug("Auth success: user_id=%s", user.id)
    return user


async def get_registered_user(user: User = Depends(get_current_user)) -> User:
    """Like get_current_user, but rejects anonymous guest sessions."""
    if getattr(user, "is_guest", False):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This feature needs a saved account. Sign in to unlock it.",
        )
    return user


async def check_workspace_permission(
    workspace_id: int,
    user_id: int,
    allowed_roles: list[str],
    db: AsyncSession,
) -> bool:
    """Verify that user belongs to workspace with required RBAC role permissions."""
    from app.models.workspace import Membership, Workspace

    # Check workspace ownership (owner is always admin)
    ws_res = await db.execute(select(Workspace).where(Workspace.id == workspace_id))
    ws = ws_res.scalar_one_or_none()
    if ws and ws.owner_user_id == user_id:
        return True

    mem_res = await db.execute(
        select(Membership).where(
            Membership.workspace_id == workspace_id,
            Membership.user_id == user_id,
        )
    )
    membership = mem_res.scalar_one_or_none()
    if not membership:
        return False

    user_role = membership.role.lower()
    allowed_set = [r.lower() for r in allowed_roles]

    if "viewer" in allowed_set:
        return user_role in ["admin", "analyst", "viewer"]
    elif "analyst" in allowed_set:
        return user_role in ["admin", "analyst"]
    elif "admin" in allowed_set:
        return user_role == "admin"

    return False