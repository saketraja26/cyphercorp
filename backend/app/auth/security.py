import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

import bcrypt
import httpx
from jose import JWTError, jwt

from app.config import settings


def hash_password(password: str) -> str:
    """Synchronous password hashing with optimized rounds=10 for fast sub-50ms execution."""
    password_bytes = password.encode("utf-8")
    salt = bcrypt.gensalt(rounds=10)
    hashed = bcrypt.hashpw(password_bytes, salt)
    return hashed.decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Synchronous password verification."""
    try:
        return bcrypt.checkpw(
            plain_password.encode("utf-8"),
            hashed_password.encode("utf-8"),
        )
    except Exception:
        return False


async def hash_password_async(password: str) -> str:
    """Non-blocking password hashing executed in a background worker thread."""
    return await asyncio.to_thread(hash_password, password)


async def verify_password_async(plain_password: str, hashed_password: str) -> bool:
    """Non-blocking password verification executed in a background worker thread."""
    return await asyncio.to_thread(verify_password, plain_password, hashed_password)


async def verify_google_token(credential: str) -> dict:
    """
    Verifies a Google ID token with Google's tokeninfo API.
    Returns decoded payload dict with email, name, sub (google_id), picture.
    """
    if not settings.google_client_id:
        # Without our client ID we cannot tell a token issued for THIS app from one issued for any other
        # app, so refuse rather than accept tokens that could have been harvested elsewhere.
        raise ValueError("Google sign-in is not configured on the server.")

    async with httpx.AsyncClient(timeout=8.0) as client:
        response = await client.get("https://oauth2.googleapis.com/tokeninfo", params={"id_token": credential})
        if response.status_code != 200:
            raise ValueError("Invalid Google authentication token.")

        data = response.json()
        if data.get("aud") != settings.google_client_id:
            raise ValueError("Invalid Google authentication token.")
        if data.get("iss") not in ("accounts.google.com", "https://accounts.google.com"):
            raise ValueError("Invalid Google authentication token.")
        if str(data.get("email_verified")).lower() != "true":
            raise ValueError("Your Google email address is not verified.")
        email = data.get("email")
        if not email:
            raise ValueError("Google account does not provide an email address.")

        name = data.get("name") or data.get("given_name") or email.split("@")[0]
        return {
            "email": email,
            "name": name,
            "google_id": data.get("sub"),
            "picture": data.get("picture"),
            "email_verified": True,
        }


def create_access_token(user_id: int) -> str:
    expire = datetime.now(timezone.utc) + timedelta(
        minutes=settings.jwt_access_token_expire_minutes
    )

    payload = {
        "sub": str(user_id),
        "exp": expire,
    }

    return jwt.encode(
        payload,
        settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm,
    )


def decode_access_token(token: str) -> int:
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret_key,
            algorithms=[settings.jwt_algorithm],
        )

        user_id = payload.get("sub")

        if user_id is None:
            raise ValueError("Invalid token")

        return int(user_id)

    except (JWTError, ValueError):
        raise ValueError("Invalid or expired token")