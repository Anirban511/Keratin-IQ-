"""
app/core/config.py
Centralized configuration via environment variables (12-factor app).

All settings come from environment variables with sensible defaults, so the
same code runs locally, in Docker, and on Render/Railway without changes.
"""

from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # ── app ──────────────────────────────────────────────────────────────────
    APP_NAME: str = "KeratinIQ API"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False

    # ── database ─────────────────────────────────────────────────────────────
    # Local default = SQLite (zero setup). In production set DATABASE_URL to a
    # Postgres connection string (Render/Supabase provide one).
    DATABASE_URL: str = "sqlite:///./keratiniq.db"

    # ── auth / JWT ───────────────────────────────────────────────────────────
    # MUST be overridden in production via env var.
    SECRET_KEY: str = "dev-secret-change-me-in-production"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24  # 24h

    # ── CORS ─────────────────────────────────────────────────────────────────
    # Comma-separated list of allowed frontend origins.
    # In production set this to your Vercel URL.
    CORS_ORIGINS: str = "http://localhost:3000,http://127.0.0.1:3000"

    # ── ML model ─────────────────────────────────────────────────────────────
    MODEL_DIR: str = "ml/models"
    USE_REAL_MODEL: bool = False   # True = real CNN+XGBoost (needs torch + weights)
    USE_STRUCTURAL: bool = False   # True = real OpenCV keratin score (needs cv2 only)

    # ── rate limiting ────────────────────────────────────────────────────────
    RATE_LIMIT_PER_MINUTE: int = 30

    class Config:
        env_file = ".env"
        extra = "ignore"

    @property
    def database_url(self) -> str:
        """Normalize Postgres URLs for SQLAlchemy (Supabase uses postgres://)."""
        url = self.DATABASE_URL
        if url.startswith("postgres://"):
            url = url.replace("postgres://", "postgresql://", 1)
        return url

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    """Cached settings singleton."""
    return Settings()


settings = get_settings()
