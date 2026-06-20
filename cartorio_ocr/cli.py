"""Command-line OCR runner for local files."""

import argparse
import asyncio
import json
from pathlib import Path
import sys
from typing import Any

from dotenv import load_dotenv

from cartorio_ocr.config import get_settings
from services.gemini_ocr import GeminiOCR, normalise_model_name


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run OCR on a local PDF, image, or DOCX file.")
    parser.add_argument("input_file", help="Path to the document to process.")
    parser.add_argument("--model", default="", help="Optional Gemini model override.")
    parser.add_argument("--extract-structure", action="store_true", help="Also extract first-page structure JSON.")
    parser.add_argument("--output", "-o", help="Optional output path. Defaults to stdout.")
    parser.add_argument(
        "--format",
        choices=("json", "text"),
        default="json",
        help="Output format. JSON preserves metadata; text writes only the transcription.",
    )
    return parser


async def run_ocr(args: argparse.Namespace) -> dict[str, Any]:
    load_dotenv()
    settings = get_settings()
    input_path = Path(args.input_file).expanduser().resolve()
    if not input_path.exists() or not input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    if input_path.suffix.lower() not in settings.allowed_extensions:
        raise ValueError(
            f"Unsupported file extension '{input_path.suffix}'. "
            f"Allowed: {', '.join(sorted(settings.allowed_extensions))}."
        )

    content = input_path.read_bytes()
    if len(content) > settings.max_upload_bytes:
        raise ValueError(f"Input exceeds {settings.max_upload_mb} MB limit.")

    ocr_service = GeminiOCR()
    if not (ocr_service.client or ocr_service.model):
        raise RuntimeError("OCR service is not configured. Set Gemini API key or Vertex AI environment.")

    model_name = normalise_model_name(args.model or settings.default_model_name or ocr_service.model_name)
    return await ocr_service.extract_text(
        file_bytes=content,
        filename=input_path.name,
        extract_structure=args.extract_structure,
        workflow_id="cli",
        model_name=model_name,
    )


def render_output(result: dict[str, Any], output_format: str) -> str:
    if output_format == "text":
        return result.get("text", "")
    return json.dumps(result, ensure_ascii=False, indent=2)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    try:
        result = asyncio.run(run_ocr(args))
        rendered = render_output(result, args.format)
        if args.output:
            Path(args.output).write_text(rendered, encoding="utf-8")
        else:
            print(rendered)
        return 0 if result.get("success", False) else 2
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

