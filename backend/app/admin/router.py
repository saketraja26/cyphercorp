import logging
import secrets
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Request, status
from jose import jwt
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.admin.dependencies import get_admin_user
from app.auth.ratelimit import check_login_allowed, client_ip, record_login_failure, record_login_success
from app.admin.schemas import (
    AdminLoginRequest,
    AdminLoginResponse,
    AdminProvidersResponse,
    AdminSettingsResponse,
    AdminSettingsUpdateRequest,
    ProviderStatus,
)
from app.config import settings
from app.database.database import get_db
from app.models.admin_settings import AdminSettings

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/admin",
    tags=["Admin"],
)

VALID_PROVIDERS = {"auto", "openai", "gemini"}


# ------------------------------------------------------------------
# Admin Login — credentials from environment variables
# ------------------------------------------------------------------

@router.post("/login", response_model=AdminLoginResponse)
async def admin_login(
    data: AdminLoginRequest,
    request: Request,
):
    ip = client_ip(request)
    check_login_allowed(ip, "admin")
    expected_username = (settings.admin_username or "").strip()
    expected_password = settings.admin_password or ""

    if not expected_username or not expected_password:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Admin credentials are not configured on the server.",
        )

    # Use timing-safe comparison to prevent timing attacks
    if not secrets.compare_digest(data.username, expected_username) or not secrets.compare_digest(data.password, expected_password):
        record_login_failure(ip, "admin")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid admin credentials.",
        )

    record_login_success(ip, "admin")

    # Issue a short-lived admin JWT (24 hours)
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

    return {"admin_token": admin_token}


# ------------------------------------------------------------------
# Get Current Admin Settings
# ------------------------------------------------------------------

@router.get("/settings", response_model=AdminSettingsResponse)
async def get_admin_settings(
    _admin=Depends(get_admin_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(AdminSettings).where(AdminSettings.id == 1))
    row = result.scalar_one_or_none()

    if row:
        return AdminSettingsResponse(
            active_provider=row.active_provider,
            active_model=row.active_model or "",
            updated_at=str(row.updated_at) if row.updated_at else None,
        )

    # Return default settings if no row exists in DB
    return AdminSettingsResponse(
        active_provider="auto",
        active_model="",
        updated_at=None,
    )


# ------------------------------------------------------------------
# Update Admin Settings
# ------------------------------------------------------------------

@router.put("/settings", response_model=AdminSettingsResponse)
async def update_admin_settings(
    data: AdminSettingsUpdateRequest,
    _admin=Depends(get_admin_user),
    db: AsyncSession = Depends(get_db),
):
    if data.active_provider not in VALID_PROVIDERS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid provider '{data.active_provider}'. Must be one of: {', '.join(sorted(VALID_PROVIDERS))}",
        )

    result = await db.execute(select(AdminSettings).where(AdminSettings.id == 1))
    row = result.scalar_one_or_none()

    if row:
        row.active_provider = data.active_provider
        row.active_model = data.active_model
        row.updated_at = datetime.now(timezone.utc).replace(tzinfo=None)
    else:
        row = AdminSettings(
            id=1,
            active_provider=data.active_provider,
            active_model=data.active_model,
            updated_at=datetime.now(timezone.utc).replace(tzinfo=None),
        )
        db.add(row)

    await db.commit()
    await db.refresh(row)

    return AdminSettingsResponse(
        active_provider=row.active_provider,
        active_model=row.active_model or "",
        updated_at=str(row.updated_at) if row.updated_at else None,
    )


# ------------------------------------------------------------------
# Get Provider Statuses & Available Models
# ------------------------------------------------------------------

@router.get("/providers", response_model=AdminProvidersResponse)
async def get_providers_status(
    _admin=Depends(get_admin_user),
    db: AsyncSession = Depends(get_db),
):
    # Check OpenAI key
    openai_configured = bool(
        settings.openai_api_key
        and not settings.openai_api_key.startswith("your_")
    )
    openai_models = [
        "gpt-4.1-mini",
        "gpt-4.1",
        "gpt-4o",
        "gpt-4o-mini",
    ]

    # Check Gemini key
    gemini_configured = bool(
        settings.gemini_api_key
        and not settings.gemini_api_key.startswith("your_")
    )
    gemini_models = [
        "gemini-3.5-flash-lite",
        "gemini-3.6-flash",
        "gemini-flash-lite-latest",
        "gemini-3.5-flash",
    ]

    # Read active setting from DB
    result = await db.execute(select(AdminSettings).where(AdminSettings.id == 1))
    row = result.scalar_one_or_none()

    current_provider = row.active_provider if row else "auto"
    current_model = (row.active_model or "") if row else ""

    providers = [
        ProviderStatus(
            provider="auto",
            display_name="Auto (Recommended)",
            is_configured=True,
            models=["auto"],
            default_model="auto",
        ),
        ProviderStatus(
            provider="openai",
            display_name="OpenAI (GPT Models)",
            is_configured=openai_configured,
            models=openai_models,
            default_model=settings.openai_model or "gpt-4.1-mini",
        ),
        ProviderStatus(
            provider="gemini",
            display_name="Google Gemini",
            is_configured=gemini_configured,
            models=gemini_models,
            default_model=settings.gemini_model or "gemini-3.5-flash-lite",
        ),
    ]

    return AdminProvidersResponse(
        providers=providers,
        current_active_provider=current_provider,
        current_active_model=current_model,
    )
