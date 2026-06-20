"""Typed API response schemas."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    status: str
    app: str
    version: str
    ocr_configured: bool
    use_vertex: bool
    model: str
    render_dpi: int
    max_upload_mb: int
    allowed_extensions: list[str]


class OCRResponse(BaseModel):
    """OCR result returned by the extraction endpoint."""

    model_config = ConfigDict(extra="allow")

    success: bool
    text: str = ""
    workflow_id: str
    filename: str | None = None
    num_pages: int | None = None
    method: str | None = None
    model_used: str | None = None
    render_dpi: int | None = None
    structure: dict[str, Any] | None = None
    error: str | None = None
    warnings: list[str] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    detail: str

