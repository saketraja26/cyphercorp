import logging
import secrets
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Request, status
from jose import jwt
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.dependencies import get_current_user
from app.auth.ratelimit import (
    GOOGLE_PER_IP,
    REGISTER_PER_IP,
    check_counted,
    check_login_allowed,
    client_ip,
    record_login_failure,
    record_login_success,
)
from app.auth.schemas import (
    ChangePasswordRequest,
    GoogleLoginRequest,
    GuestUpgradeRequest,
    LoginRequest,
    RegisterRequest,
    TokenResponse,
    UpdateProfileRequest,
    UserResponse,
)
from app.auth.security import (
    create_access_token,
    hash_password_async,
    verify_google_token,
    verify_password_async,
)
from app.config import settings
from app.database.database import get_db
from app.models.user import User

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/auth",
    tags=["Authentication"],
)


# -------------------------
# REGISTER (FAST SINGLE-PASS)
# -------------------------

@router.post(
    "/register",
    response_model=TokenResponse,
    status_code=status.HTTP_201_CREATED,
)
async def register(
    data: RegisterRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
):
    check_counted(REGISTER_PER_IP, client_ip(request), "Too many sign-ups from this network. Please try again later.")
    email_clean = data.email.lower().strip()
    result = await db.execute(
        select(User).where(
            User.email == email_clean
        )
    )

    existing_user = result.scalar_one_or_none()

    if existing_user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email is already registered",
        )

    # Fast non-blocking password hashing
    password_hash = await hash_password_async(data.password)

    user = User(
        name=data.name.strip(),
        email=email_clean,
        password_hash=password_hash,
        created_at=datetime.now(timezone.utc).replace(tzinfo=None),
    )

    db.add(user)
    await db.commit()
    await db.refresh(user)

    access_token = create_access_token(user.id)

    return {
        "access_token": access_token,
        "token_type": "bearer",
        "is_admin": False,
        "admin_token": None,
        "user": user,
    }


# -------------------------
# LOGIN (NON-BLOCKING FAST VERIFICATION WITH ADMIN AUTO-DETECTION)
# -------------------------

@router.post(
    "/login",
    response_model=TokenResponse,
)
async def login(
    data: LoginRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
):
    identifier = data.email.lower().strip()
    ip = client_ip(request)
    check_login_allowed(ip, identifier)

    # 1. Automatic Admin Account Detection
    expected_username = (settings.admin_username or "").lower().strip()
    expected_password = settings.admin_password or ""

    if expected_username and expected_password:
        is_admin_id = (
            identifier == expected_username
            or identifier == f"{expected_username}@cyphercorp.com"
            or identifier == f"{expected_username}@admin.com"
            or identifier == "admin"
        )
        # Use timing-safe comparison to prevent timing attacks
        password_matches = secrets.compare_digest(data.password, expected_password)
        if is_admin_id and password_matches:
            record_login_success(ip, identifier)
            expire = datetime.now(timezone.utc) + timedelta(hours=24)
            payload = {
                "sub": "admin",
                "role": "admin",
                "exp": expire,
            }
            admin_token = jwt.encode(
                payload,
                settings.jwt_secret_key,
                algorithm=settings.jwt_algorithm,
            )
            return {
                "access_token": admin_token,
                "token_type": "bearer",
                "is_admin": True,
                "admin_token": admin_token,
                "user": None,
            }

    # 2. Standard User Account Verification
    result = await db.execute(
        select(User).where(
            User.email == identifier
        )
    )

    user = result.scalar_one_or_none()

    if not user or user.is_guest:
        record_login_failure(ip, identifier)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
        )

    is_valid = await verify_password_async(
        data.password,
        user.password_hash,
    )

    if not is_valid:
        record_login_failure(ip, identifier)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
        )

    record_login_success(ip, identifier)
    access_token = create_access_token(user.id)

    return {
        "access_token": access_token,
        "token_type": "bearer",
        "is_admin": False,
        "admin_token": None,
        "user": user,
    }


# -------------------------
# GUEST MODE (no sign-in)
# -------------------------

@router.get("/guest/policy")
async def guest_policy():
    """Public: the guest-mode limits, so the website can state them accurately."""
    return {
        "enabled": settings.guest_mode_enabled,
        "idle_minutes": settings.guest_idle_minutes,
        "session_hours": settings.guest_session_hours,
        "max_file_mb": settings.guest_max_file_bytes // (1024 * 1024),
        "max_rows": settings.guest_max_rows,
        "max_datasets": settings.guest_max_datasets,
    }


@router.post(
    "/guest",
    response_model=TokenResponse,
    status_code=status.HTTP_201_CREATED,
)
async def start_guest_session(
    request: Request,
    db: AsyncSession = Depends(get_db),
):
    """Open an anonymous, time-limited workspace. Data is private and auto-deleted."""
    from app.auth.guest import check_guest_rate_limit, create_guest_user

    if not settings.guest_mode_enabled:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Guest mode is disabled.",
        )

    check_guest_rate_limit(client_ip(request))

    user = await create_guest_user(db)
    return {
        "access_token": create_access_token(user.id),
        "token_type": "bearer",
        "is_admin": False,
        "admin_token": None,
        "user": user,
    }


@router.post(
    "/guest/upgrade",
    response_model=TokenResponse,
)
async def upgrade_guest(
    data: GuestUpgradeRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Convert the current guest session into a saved account; all data is kept."""
    if not current_user.is_guest:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="This session is already a saved account.",
        )

    if data.google_credential:
        try:
            payload = await verify_google_token(data.google_credential)
        except Exception as err:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=f"Google authentication failed: {str(err)}",
            )
        email = payload["email"].lower().strip()
        name = (payload.get("name") or email.split("@")[0]).strip()
        password_hash = await hash_password_async(secrets.token_urlsafe(32))
    elif data.email and data.password:
        if len(data.password) < 6 or len(data.password) > 128:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Password must be between 6 and 128 characters.",
            )
        email = data.email.lower().strip()
        name = (data.name or email.split("@")[0]).strip()
        if len(name) < 2:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Name must be at least 2 characters long.",
            )
        password_hash = await hash_password_async(data.password)
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide email and password, or a Google credential.",
        )

    existing = await db.execute(select(User).where(User.email == email))
    if existing.scalar_one_or_none():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists. Sign in instead.",
        )

    result = await db.execute(select(User).where(User.id == current_user.id))
    user = result.scalar_one()
    user.email = email
    user.name = name[:100]
    user.password_hash = password_hash
    user.is_guest = False
    user.guest_expires_at = None
    await db.commit()
    await db.refresh(user)

    return {
        "access_token": create_access_token(user.id),
        "token_type": "bearer",
        "is_admin": False,
        "admin_token": None,
        "user": user,
    }


# -------------------------
# GOOGLE SIGN-IN / OAUTH
# -------------------------

@router.post(
    "/google",
    response_model=TokenResponse,
)
async def google_auth(
    data: GoogleLoginRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
):
    check_counted(GOOGLE_PER_IP, client_ip(request), "Too many sign-in attempts. Please try again in a few minutes.")
    if not data.credential:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Google credential token is required.",
        )

    try:
        google_payload = await verify_google_token(data.credential)
    except Exception as err:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Google authentication failed: {str(err)}",
        )

    email_clean = google_payload["email"].lower().strip()
    name_clean = (google_payload.get("name") or email_clean.split("@")[0]).strip()

    result = await db.execute(
        select(User).where(User.email == email_clean)
    )
    user = result.scalar_one_or_none()

    if not user:
        # Auto-create user account with random unusable password hash
        random_secret = secrets.token_urlsafe(32)
        pwd_hash = await hash_password_async(random_secret)
        user = User(
            name=name_clean,
            email=email_clean,
            password_hash=pwd_hash,
            created_at=datetime.now(timezone.utc).replace(tzinfo=None),
        )
        db.add(user)
        await db.commit()
        await db.refresh(user)

    access_token = create_access_token(user.id)

    return {
        "access_token": access_token,
        "token_type": "bearer",
        "is_admin": False,
        "admin_token": None,
        "user": user,
    }


@router.get("/me", response_model=UserResponse)
async def get_me(
    current_user: User = Depends(get_current_user),
):
    return current_user


@router.put("/profile", response_model=UserResponse)
async def update_profile(
    data: UpdateProfileRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    name = data.name.strip()
    if not name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Name cannot be empty.",
        )

    # Re-fetch user in session to ensure attached instance
    result = await db.execute(select(User).where(User.id == current_user.id))
    user = result.scalar_one_or_none()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found.",
        )

    user.name = name
    await db.commit()
    await db.refresh(user)
    return user


@router.put("/change-password")
async def change_password(
    data: ChangePasswordRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    if current_user.is_guest:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You are using CypherCorp without an account, so there is no password to change. Create an account first.",
        )

    if not data.current_password or not data.new_password:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Current password and new password are required.",
        )

    if len(data.new_password) < 6:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="New password must be at least 6 characters.",
        )

    # Re-fetch user in session
    result = await db.execute(select(User).where(User.id == current_user.id))
    user = result.scalar_one_or_none()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found.",
        )

    if not await verify_password_async(data.current_password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Incorrect current password.",
        )

    user.password_hash = await hash_password_async(data.new_password)
    await db.commit()

    return {
        "status": "success",
        "message": "Password updated successfully.",
    }