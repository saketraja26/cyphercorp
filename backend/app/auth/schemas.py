from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, EmailStr, field_validator


class RegisterRequest(BaseModel):
    name: str
    email: EmailStr
    password: str

    @field_validator("name")
    @classmethod
    def validate_name(cls, v: str) -> str:
        cleaned = v.strip()
        if len(cleaned) < 2:
            raise ValueError("Name must be at least 2 characters long.")
        if len(cleaned) > 100:
            raise ValueError("Name cannot exceed 100 characters.")
        return cleaned

    @field_validator("password")
    @classmethod
    def validate_password(cls, v: str) -> str:
        if len(v) < 6:
            raise ValueError("Password must be at least 6 characters long.")
        if len(v) > 128:
            raise ValueError("Password cannot exceed 128 characters.")
        return v


class UserResponse(BaseModel):
    id: int
    name: str
    email: str
    created_at: datetime
    is_guest: bool = False
    guest_expires_at: Optional[datetime] = None

    model_config = ConfigDict(
        from_attributes=True
    )


class LoginRequest(BaseModel):
    email: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str
    is_admin: bool = False
    admin_token: Optional[str] = None
    user: Optional[UserResponse] = None


class UpdateProfileRequest(BaseModel):
    name: str

    @field_validator("name")
    @classmethod
    def validate_name(cls, v: str) -> str:
        cleaned = v.strip()
        if len(cleaned) < 2:
            raise ValueError("Name must be at least 2 characters long.")
        if len(cleaned) > 100:
            raise ValueError("Name cannot exceed 100 characters.")
        return cleaned


class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str

    @field_validator("new_password")
    @classmethod
    def validate_new_password(cls, v: str) -> str:
        if len(v) < 6:
            raise ValueError("New password must be at least 6 characters long.")
        if len(v) > 128:
            raise ValueError("New password cannot exceed 128 characters.")
        return v


class GuestUpgradeRequest(BaseModel):
    """Turn the current guest session into a saved account (keeps all data)."""
    name: Optional[str] = None
    email: Optional[EmailStr] = None
    password: Optional[str] = None
    google_credential: Optional[str] = None


class GoogleLoginRequest(BaseModel):
    credential: str
