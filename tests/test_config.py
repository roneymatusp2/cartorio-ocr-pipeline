from cartorio_ocr.config import Settings


def test_upload_limit_bytes():
    settings = Settings(max_upload_mb=2)
    assert settings.max_upload_bytes == 2 * 1024 * 1024


def test_default_allowed_extensions_include_pdf_and_images():
    settings = Settings()
    assert ".pdf" in settings.allowed_extensions
    assert ".png" in settings.allowed_extensions
    assert ".docx" in settings.allowed_extensions

