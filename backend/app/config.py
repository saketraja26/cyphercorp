import sys
import logging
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
    guest_session_hours: int = 24
    guest_max_file_bytes: int = 10 * 1024 * 1024  # 10 MB
    guest_max_rows: int = 100_000
    guest_max_datasets: int = 8  # 5 uploads + the 3 built-in samples
    guest_sessions_per_ip_per_hour: int = 20
    guest_cleanup_interval_seconds: int = 900

    model_config = SettingsConfigDict(
        env_file=[str(_ENV_PATH), ".env", "backend/.env"],
        extra="ignore",
    )

    def warn_if_insecure(self) -> None:
        """Log a loud warning if the JWT secret has not been changed from the default."""
        if self.jwt_secret_key == _DEFAULT_JWT_SECRET:
            print(
                "\n" + "=" * 70 + "\n"
                "⚠️  SECURITY WARNING: JWT_SECRET_KEY is set to the insecure default.\n"
                "   Set a strong JWT_SECRET_KEY environment variable before deploying!\n"
                + "=" * 70 + "\n",
                file=sys.stderr,
            )


settings = Settings()