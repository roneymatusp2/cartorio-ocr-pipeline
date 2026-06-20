"""Application configuration loaded from environment variables."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


DEFAULT_ALLOWED_EXTENSIONS = {
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".bmp",
    ".webp",
    ".doc",
    ".docx",
}


class Settings(BaseSettings):
    """Runtime settings for the OCR API and CLI."""

    app_name: str = "Cartorio OCR Pipeline"
    app_version: str = "0.2.0"
    max_upload_mb: int = Field(default=100, ge=1, le=1024)
    allowed_extensions: set[str] = Field(default_factory=lambda: set(DEFAULT_ALLOWED_EXTENSIONS))
    default_model_name: str = Field(default="", validation_alias="GEMINI_MODEL_NAME")
    default_extract_structure: bool = False

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @property
    def max_upload_bytes(self) -> int:
        """Return the configured upload limit in bytes."""
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    """Return cached settings for dependency injection."""
    return Settings()

