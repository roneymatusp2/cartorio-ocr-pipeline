import pytest
from fastapi import HTTPException

from cartorio_ocr.app import _validate_upload, create_app
from cartorio_ocr.config import Settings
from cartorio_ocr.schemas import OCRResponse


def test_app_registers_expected_routes():
    app = create_app()
    routes = {route.path for route in app.routes}

    assert "/health" in routes
    assert "/ocr" in routes


def test_ocr_response_contract_allows_core_result():
    response = OCRResponse.model_validate(
        {
            "success": True,
            "text": "Registro teste",
            "workflow_id": "test",
            "filename": "book.pdf",
            "num_pages": 1,
            "method": "fake",
            "model_used": "gemini-test",
            "render_dpi": 300,
        }
    )

    assert response.success is True
    assert response.text == "Registro teste"
    assert response.workflow_id == "test"


def test_validate_upload_rejects_unsupported_extension():
    settings = Settings()

    with pytest.raises(HTTPException) as exc:
        _validate_upload("notes.exe", b"not allowed", settings)

    assert exc.value.status_code == 415


def test_validate_upload_rejects_empty_file():
    settings = Settings()

    with pytest.raises(HTTPException) as exc:
        _validate_upload("book.pdf", b"", settings)

    assert exc.value.status_code == 400


def test_validate_upload_accepts_pdf_under_limit():
    settings = Settings(max_upload_mb=1)

    _validate_upload("book.pdf", b"%PDF-test", settings)
