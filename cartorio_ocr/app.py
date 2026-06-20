"""FastAPI application for the Cartorio OCR Pipeline."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging
from pathlib import Path
import uuid

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, status

from cartorio_ocr.config import Settings, get_settings
from cartorio_ocr.schemas import ErrorResponse, HealthResponse, OCRResponse
from services.gemini_ocr import GeminiOCR, normalise_model_name

logger = logging.getLogger("cartorio-ocr")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Create long-lived OCR resources once per application process."""
    app.state.ocr_service = GeminiOCR()
    try:
        yield
    finally:
        app.state.ocr_service = None


def create_app() -> FastAPI:
    """Build the FastAPI application."""
    settings = get_settings()
    api = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Local-first OCR service for scanned registry books and other "
            "document images."
        ),
        lifespan=lifespan,
    )

    @api.get("/health", response_model=HealthResponse)
    def health(request: Request, current_settings: Settings = Depends(get_settings)) -> HealthResponse:
        """Return readiness and configuration information without secrets."""
        ocr_service = _get_ocr_service(request)
        return HealthResponse(
            status="ok",
            app=current_settings.app_name,
            version=current_settings.app_version,
            ocr_configured=bool(ocr_service.client or ocr_service.model),
            use_vertex=ocr_service.use_vertex,
            model=ocr_service.model_name,
            render_dpi=ocr_service.pdf_render_dpi,
            max_upload_mb=current_settings.max_upload_mb,
            allowed_extensions=sorted(current_settings.allowed_extensions),
        )

    @api.post(
        "/ocr",
        response_model=OCRResponse,
        responses={
            status.HTTP_400_BAD_REQUEST: {"model": ErrorResponse},
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE: {"model": ErrorResponse},
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE: {"model": ErrorResponse},
            status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
        },
    )
    async def extract_text(
        request: Request,
        file: UploadFile = File(...),
        extract_structure: bool = Form(False),
        model_name: str = Form(""),
        current_settings: Settings = Depends(get_settings),
    ) -> OCRResponse:
        """Extract text from a PDF, image, or DOCX upload."""
        workflow_id = str(uuid.uuid4())[:8]
        safe_filename = file.filename or "upload"
        logger.info("[%s] OCR request: %s", workflow_id, safe_filename)

        content = await file.read()
        _validate_upload(safe_filename, content, current_settings)

        ocr_service = _get_ocr_service(request)
        if not (ocr_service.client or ocr_service.model):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="OCR service is not configured. Set Gemini API key or Vertex AI environment.",
            )

        try:
            resolved_model_name = normalise_model_name(
                model_name or current_settings.default_model_name or ocr_service.model_name
            )
            result = await ocr_service.extract_text(
                file_bytes=content,
                filename=safe_filename,
                extract_structure=extract_structure,
                workflow_id=workflow_id,
                model_name=resolved_model_name,
            )
        except Exception as exc:
            logger.exception("[%s] OCR error", workflow_id)
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        result.setdefault("warnings", [])
        result["workflow_id"] = workflow_id
        return OCRResponse.model_validate(result)

    return api


def _get_ocr_service(request: Request) -> GeminiOCR:
    service = getattr(request.app.state, "ocr_service", None)
    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="OCR service has not finished starting.",
        )
    return service


def _validate_upload(filename: str, content: bytes, settings: Settings) -> None:
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    suffix = Path(filename).suffix.lower()
    if suffix not in settings.allowed_extensions:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Unsupported file extension '{suffix or '[none]'}'. "
                f"Allowed: {', '.join(sorted(settings.allowed_extensions))}."
            ),
        )

    if len(content) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Upload exceeds {settings.max_upload_mb} MB limit.",
        )


app = create_app()

