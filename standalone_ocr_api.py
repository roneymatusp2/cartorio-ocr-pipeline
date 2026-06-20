"""Compatibility entrypoint for the standalone OCR API.

Run from this directory with:
    uvicorn standalone_ocr_api:app --host 0.0.0.0 --port 8081
"""

from cartorio_ocr.app import app

