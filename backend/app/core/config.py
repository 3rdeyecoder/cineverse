"""Environment-based configuration.  Every secret comes from the environment / .env,
never from code.  See backend/.env.example."""
from __future__ import annotations

from functools import lru_cache
from typing import Annotated

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    environment: str = Field("development", description="development | test | production")
    database_url: str = "postgresql+psycopg://cineverse:cineverse_dev@localhost:5432/cineverse"
    jwt_secret: str = "dev-only-change-me-in-production-0123456789abcdef"
    jwt_algorithm: str = "HS256"
    access_token_minutes: int = 15
    refresh_token_days: int = 30
    password_reset_minutes: int = 30
    cookie_secure: bool = False
    cookie_domain: str | None = None
    # comma-separated in .env (CORS_ORIGINS=http://a,http://b); a JSON list also works
    cors_origins: Annotated[list[str], NoDecode] = ["http://localhost:5173", "http://127.0.0.1:5173"]
    frontend_url: str = "http://localhost:5173"
    model_dir: str | None = None          # defaults to data/artifacts/CURRENT
    tmdb_image_base: str = "https://image.tmdb.org/t/p"
    rate_limit_auth_per_minute: int = 10
    rate_limit_search_per_minute: int = 60
    rate_limit_default_per_minute: int = 240
    log_level: str = "INFO"
    load_model_on_startup: bool = True
    # Hosted deployments: download a packaged model (scripts/package_model.py) when none is on disk
    model_url: str | None = None
    model_sha256: str | None = None
    # Load the catalogue into PostgreSQL on start-up when the active model version is not registered yet
    auto_load_catalog: bool = False

    @field_validator("database_url", mode="before")
    @classmethod
    def _driver(cls, v):
        # Railway / Render / Heroku hand out postgres:// or postgresql:// URLs; SQLAlchemy needs the psycopg driver
        if isinstance(v, str):
            for prefix in ("postgres://", "postgresql://"):
                if v.startswith(prefix):
                    return "postgresql+psycopg://" + v[len(prefix):]
        return v

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split(cls, v):
        if isinstance(v, str):
            v = v.strip()
            if v.startswith("["):
                import json
                return json.loads(v)
            return [s.strip() for s in v.split(",") if s.strip()]
        return v

    @property
    def is_production(self) -> bool:
        return self.environment == "production"

    def assert_safe(self) -> None:
        if self.is_production:
            if self.jwt_secret.startswith("dev-only") or len(self.jwt_secret) < 32:
                raise RuntimeError("JWT_SECRET must be set to a random value of at least 32 characters in production")
            if not self.cookie_secure:
                raise RuntimeError("COOKIE_SECURE must be true in production (HTTPS)")


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.assert_safe()
    return s
