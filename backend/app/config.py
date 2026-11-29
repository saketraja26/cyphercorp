import sys
import logging
import secrets
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

_BACKEND_DIR = Path(__file__).resolve().parent.parent
_ENV_PATH = _BACKEND_DIR / ".env"

logger = logging.getLogger(__name__)

_DEFAULT_JWT_SECRET = "default_secret_key_change_in_production"


class Settings(BaseSettings):
    database_url: str = "sqlite+aiosqlite:///./cyphercorp.db"

    openai_api_key: str = ""
    openai_model: str = "gpt-4.1-mini"

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"

    google_client_id: str = ""

    admin_username: str = ""
    admin_password: str = ""

    # JWT / Auth settings (merged from auth/security.py AuthSettings)
    jwt_secret_key: str = _DEFAULT_JWT_SECRET
    jwt_algorithm: str = "HS256"
    jwt_access_token_expire_minutes: int = 60 * 24 * 7  # 7 days

    # Guest mode (anonymous, no sign-in). Data is private to the session and auto-deleted.
    guest_mode_enabled: bool = True
    # A guest session ends after this many minutes WITHOUT activity (each request pushes it back)...
    guest_idle_minutes: int = 60
    # ...but never lives longer than this many hours in total.
    guest_session_hours: int = 24
    guest_max_file_bytes: int = 10 * 1024 * 1024  # 10 MB
    guest_max_rows: int = 100_000
    guest_max_datasets: int = 8  # 5 uploads + the 3 built-in samples
    guest_sessions_per_ip_per_hour: int = 20
    guest_cleanup_interval_seconds: int = 900

    # Connectors: only public remote databases by default (see app/connectors/safety.py).
    allow_private_connector_hosts: bool = False  # set true only for self-hosted installs on a private network
    connector_max_rows: int = 100_000

    # How many trusted reverse proxies sit in front of this app (Render's edge = 1). Used to read the
    # real client IP from X-Forwarded-For for rate limiting; 0 means use the socket address.
    trusted_proxy_hops: int = 1

    model_config = SettingsConfigDict(
        env_file=[str(_ENV_PATH), ".env", "backend/.env"],
        extra="ignore",
    )

    jwt_secret_is_ephemeral: bool = False

    def warn_if_insecure(self) -> None:
        """Log a loud warning if no real JWT secret was configured."""
        if self.jwt_secret_is_ephemeral:
            print(
                "\n" + "=" * 70 + "\n"
                "SECURITY WARNING: JWT_SECRET_KEY is not set (or is the public default).\n"
                "A random secret is being used for this process only, so everyone is signed out\n"
                "whenever the server restarts. Set a long random JWT_SECRET_KEY environment variable.\n"
                + "=" * 70 + "\n",
                file=sys.stderr,
            )

    def ensure_secure_jwt_secret(self) -> None:
        """The default secret is public (it is in the source code), so anyone could forge tokens with it,
        including admin tokens. Never use it: fall back to a random per-process secret instead."""
        if not self.jwt_secret_key or self.jwt_secret_key == _DEFAULT_JWT_SECRET:
            self.jwt_secret_key = secrets.token_urlsafe(64)
            self.jwt_secret_is_ephemeral = True


settings = Settings()
settings.ensure_secure_jwt_secret()