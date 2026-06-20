"""
BraSS - Servico de OCR com Gemini - Vertex AI Edition

Usa Gemini via Vertex AI para extracao superior de texto de PDFs e imagens.
Sem necessidade de chaves de API - usa autenticacao de conta de servico GCP.
Otimizado para implantacao no Google Cloud Run.
"""

import os
import re
import base64
import logging
import io
import asyncio
from typing import Dict, Any, List, Optional

# Vertex AI SDK (preferred for GCP deployments)
from google import genai
from google.genai import types

# Fallback to google-generativeai if needed
try:
    import google.generativeai as genai_legacy
    HAS_LEGACY_SDK = True
except ImportError:
    HAS_LEGACY_SDK = False

from PIL import Image, ImageFilter, ImageOps
import fitz  # PyMuPDF (package: pymupdf)

# Try to import python-docx for .docx support
try:
    from docx import Document as DocxDocument
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash"
DEFAULT_GEMINI_THINKING_LEVEL = "high"
DEFAULT_PDF_DPI = 300
MODEL_NAME_ALIASES = {
    "gemini-3.1-pro-preview": DEFAULT_GEMINI_MODEL,
    "gemini-3-pro-preview": DEFAULT_GEMINI_MODEL,
    "gemini-2.5-pro-preview-03-25": DEFAULT_GEMINI_MODEL,
    "gemini-2.5-pro-preview-05-06": DEFAULT_GEMINI_MODEL,
    "gemini-2.5-pro-preview-06-05": DEFAULT_GEMINI_MODEL,
    "gemini-3-flash-preview": DEFAULT_GEMINI_MODEL,
    "gemini-3-flash": DEFAULT_GEMINI_MODEL,
    "gemini-2.5-flash-preview-04-17": DEFAULT_GEMINI_MODEL,
    "gemini-2.0-flash": DEFAULT_GEMINI_MODEL,
}
THINKING_LEVEL_ALIASES = {
    "extended": "high",
    "max": "high",
    "maximum": "high",
}
ALLOWED_THINKING_LEVELS = {"minimal", "low", "medium", "high"}


def should_force_api_key(project_id: Optional[str]) -> bool:
    """Skip Vertex AI when this deployment should use the API key directly."""
    flag = (os.environ.get("GEMINI_FORCE_API_KEY") or "").strip().lower()
    return flag in {"1", "true", "yes", "on"}


def normalise_model_name(model_name: Optional[str]) -> str:
    """Map deprecated Gemini identifiers to the current supported names."""
    requested_model = (model_name or DEFAULT_GEMINI_MODEL).strip()
    if requested_model.startswith("models/"):
        requested_model = requested_model.split("/", 1)[1]
    return MODEL_NAME_ALIASES.get(requested_model, requested_model)


def normalise_thinking_level(thinking_level: Optional[str]) -> str:
    """Use Gemini 3.5 Flash extended thinking, expressed as thinking_level=high."""
    requested_level = (thinking_level or DEFAULT_GEMINI_THINKING_LEVEL).strip().lower()
    requested_level = THINKING_LEVEL_ALIASES.get(requested_level, requested_level)
    if requested_level not in ALLOWED_THINKING_LEVELS:
        logger.warning(
            "Invalid GEMINI_THINKING_LEVEL=%r. Falling back to %s.",
            thinking_level,
            DEFAULT_GEMINI_THINKING_LEVEL,
        )
        return DEFAULT_GEMINI_THINKING_LEVEL
    return requested_level


def gemini_generation_config(
    *,
    temperature: float,
    top_p: float = 0.95,
    max_output_tokens: int = 65536,
    response_mime_type: Optional[str] = None,
) -> types.GenerateContentConfig:
    """Build Gemini config with extended thinking enabled for every OCR request."""
    config: Dict[str, Any] = {
        "temperature": temperature,
        "top_p": top_p,
        "max_output_tokens": max_output_tokens,
        "thinking_config": types.ThinkingConfig(
            thinking_level=normalise_thinking_level(os.environ.get("GEMINI_THINKING_LEVEL"))
        ),
    }
    if response_mime_type:
        config["response_mime_type"] = response_mime_type
    return types.GenerateContentConfig(**config)


def read_int_env(name: str, default: int) -> int:
    """Safely read integer configuration from the environment."""
    raw_value = os.environ.get(name)
    if not raw_value:
        return default

    try:
        return int(raw_value)
    except ValueError:
        logger.warning(
            "Invalid integer for %s=%r. Falling back to %s.",
            name,
            raw_value,
            default,
        )
        return default


OCR_PROMPT = """You are performing OCR on a scanned student assessment page.

Return only the transcription. Do not add commentary, summaries, markdown fences,
or invented headings.

Requirements:
1. Extract all visible text exactly as written, including printed and handwritten text.
2. Preserve the original reading order, line breaks, paragraph breaks, numbering, and layout cues.
3. Do not translate, rewrite, correct grammar, or normalise spelling.
4. If the student writes in Portuguese or makes mistakes, preserve it exactly.
5. Use British English only for any bracketed notes you must add, such as [illegible].
6. If text is genuinely unreadable after careful inspection, use [illegible].
7. Keep teacher annotations or marks only if they are actually visible.
8. Do not invent question numbers, section titles, or content that is not visible.
9. Preserve mathematical symbols and accented characters where present.

Begin the transcription now:"""


HANDWRITING_RETRY_PROMPT = """You are re-checking a scanned handwritten assessment page because
the first OCR pass may have missed faint or cursive text.

Look especially carefully for:
- cursive handwriting
- faint pencil
- letters joined at the ends of words
- scan shadows, blur, and low contrast
- short answers written between printed prompts

Rules:
1. Transcribe only what is visible on the page.
2. Read slowly and use surrounding context to disambiguate handwriting.
3. Do not give up early on final letters or small words.
4. Preserve the exact wording and structure already on the page.
5. Do not translate, rewrite, or improve the student's language.
6. Use [illegible] only when a word remains unreadable after careful inspection.
7. Do not add markdown fences, labels, or explanations.

Return only the improved transcription:"""


STRUCTURE_PROMPT = """Analyse this exam document and extract its complete STRUCTURE.

Return a JSON object with:
{
    "title": "Exam title if visible",
    "student_name": "Student name if visible",
    "student_id": "Student ID if visible",
    "date": "Date if visible",
    "subject": "Subject name if visible",
    "total_marks": "Total marks if visible",
    "time_allowed": "Time allowed if visible",
    "questions": [
        {
            "number": "1a",
            "marks_available": 5,
            "topic": "Topic/type of question",
            "question_text": "Brief summary of question",
            "has_student_answer": true,
            "teacher_mark": 3 or null,
            "sub_questions": []
        }
    ],
    "metadata": {
        "exam_board": "BraSS/curriculo brasileiro if visible",
        "paper_number": "Paper number if visible",
        "year": "Year if visible"
    }
}

Analyse the document thoroughly:"""


class GeminiOCR:
    """Gemini-based OCR service using Vertex AI for enterprise-grade performance."""

    def __init__(self):
        """Initialise Gemini client via Vertex AI or fallback to API key."""
        self.model = None
        self.use_vertex = False
        self.client = None
        self.api_key_client = None
        self.api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")

        self.project_id = (
            os.environ.get("GOOGLE_CLOUD_PROJECT")
            or os.environ.get("GCP_PROJECT")
        )
        self.force_api_key = should_force_api_key(self.project_id)
        # Gemini preview models require the global location on Vertex AI.
        self.location = os.environ.get("GOOGLE_CLOUD_LOCATION", "global")
        self.model_name = normalise_model_name(os.environ.get("GEMINI_MODEL_NAME"))
        self.pdf_render_dpi = read_int_env("OCR_PDF_DPI", DEFAULT_PDF_DPI)

        if self.project_id and not self.force_api_key:
            try:
                self.client = genai.Client(
                    vertexai=True,
                    project=self.project_id,
                    location=self.location,
                )
                self.use_vertex = True
                logger.info(
                    "GeminiOCR initialised with Vertex AI (%s/%s)",
                    self.project_id,
                    self.location,
                )
                logger.info("Using model: %s", self.model_name)
                logger.info(
                    "Using Gemini thinking level: %s",
                    normalise_thinking_level(os.environ.get("GEMINI_THINKING_LEVEL")),
                )
            except Exception as e:
                logger.warning("Vertex AI init failed: %s, falling back to API key", e)
        elif self.project_id and self.force_api_key:
            logger.info(
                "GeminiOCR skipping Vertex AI for project %s; using API key mode directly",
                self.project_id,
            )

        if self.api_key:
            try:
                self.api_key_client = genai.Client(api_key=self.api_key)
                if not self.client:
                    self.client = self.api_key_client
                if self.use_vertex:
                    logger.info("GeminiOCR Google GenAI API key fallback is also configured")
                else:
                    logger.info("GeminiOCR initialised with Google GenAI API key")
                logger.info("Using model: %s", self.model_name)
                logger.info(
                    "Using Gemini thinking level: %s",
                    normalise_thinking_level(os.environ.get("GEMINI_THINKING_LEVEL")),
                )
            except Exception as e:
                logger.warning("Google GenAI API key init failed: %s", e)

        if self.api_key and self.api_key_client is None and HAS_LEGACY_SDK:
            genai_legacy.configure(api_key=self.api_key)
            self.model = genai_legacy.GenerativeModel(
                model_name=self.model_name,
                generation_config={
                    "temperature": 0.0,
                    "top_p": 0.95,
                    "max_output_tokens": 65536,
                },
            )
            if self.use_vertex:
                logger.info("GeminiOCR API key fallback is also configured")
            else:
                logger.info("GeminiOCR initialised with API key (legacy mode; extended thinking unavailable)")

        if not self.client and not self.model:
            logger.error("No Vertex AI project or API key configured - OCR will not work")

    async def extract_text(
        self,
        file_bytes: bytes,
        filename: str,
        extract_structure: bool = False,
        workflow_id: str = "",
        model_name: str = "",
    ) -> Dict[str, Any]:
        """
        Extract text from PDF or image file.

        Args:
            file_bytes: Raw file content
            filename: Original filename
            extract_structure: Whether to also extract document structure
            workflow_id: ID for logging
            model_name: Optional per-request Gemini model override

        Returns:
            Dict with 'text', 'num_pages', and optional metadata
        """
        if not self.use_vertex and not self.model:
            return {
                "success": False,
                "error": "Servico de OCR nao configurado - sem Vertex AI ou chave de API",
                "text": "",
            }

        resolved_model_name = normalise_model_name(model_name or self.model_name)
        logger.info(
            "[%s] Starting OCR for %s (Vertex AI: %s, model: %s, render_dpi: %s)",
            workflow_id,
            filename,
            self.use_vertex,
            resolved_model_name,
            self.pdf_render_dpi,
        )
        filename_lower = filename.lower()

        try:
            if filename_lower.endswith((".docx", ".doc")) and HAS_DOCX:
                combined_text = self._extract_text_from_docx(file_bytes, workflow_id)
                logger.info(
                    "[%s] Extracted %s chars from DOCX",
                    workflow_id,
                    len(combined_text),
                )
                return {
                    "success": True,
                    "text": combined_text,
                    "num_pages": 1,
                    "filename": filename,
                    "method": "docx_direct",
                }

            images = self._file_to_images(file_bytes, filename)
            logger.info("[%s] Converted to %s images", workflow_id, len(images))

            all_text = []
            page_errors = 0
            first_error = ""
            for i, img in enumerate(images):
                page_text = await self._extract_from_image(
                    img,
                    i + 1,
                    workflow_id,
                    resolved_model_name,
                )
                if page_text.startswith("[Error extracting text"):
                    page_errors += 1
                    if not first_error:
                        first_error = page_text
                all_text.append(f"--- Page {i + 1} ---\n{page_text}")

            if images and page_errors == len(images):
                raise RuntimeError(first_error or "OCR failed for all pages")

            combined_text = self._clean_extracted_text("\n\n".join(all_text))

            result = {
                "success": True,
                "text": combined_text,
                "num_pages": len(images),
                "filename": filename,
                "method": "vertex_ai" if self.use_vertex else "api_key",
                "model_used": resolved_model_name,
                "render_dpi": self.pdf_render_dpi,
            }

            if extract_structure and images:
                structure = await self._extract_structure(
                    images[0],
                    workflow_id,
                    resolved_model_name,
                )
                result["structure"] = structure

            logger.info("[%s] OCR complete: %s chars", workflow_id, len(combined_text))
            return result

        except Exception as e:
            logger.error("[%s] OCR error: %s", workflow_id, e)
            return {
                "success": False,
                "error": str(e),
                "text": "",
            }

    def _file_to_images(self, file_bytes: bytes, filename: str) -> List[Image.Image]:
        """Convert file to a list of PIL images."""
        filename_lower = filename.lower()

        if filename_lower.endswith(".pdf"):
            return self._pdf_to_images(file_bytes)

        if filename_lower.endswith((".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp")):
            img = Image.open(io.BytesIO(file_bytes))
            return [img]

        if filename_lower.endswith((".docx", ".doc")):
            return []

        try:
            img = Image.open(io.BytesIO(file_bytes))
            return [img]
        except Exception:
            raise ValueError(f"Unsupported file type: {filename}")

    def _pdf_to_images(
        self,
        pdf_bytes: bytes,
        dpi: Optional[int] = None,
    ) -> List[Image.Image]:
        """Convert PDF pages to higher-resolution images for OCR."""
        render_dpi = dpi or self.pdf_render_dpi
        images = []
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")

        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            mat = fitz.Matrix(render_dpi / 72, render_dpi / 72)
            pix = page.get_pixmap(matrix=mat, alpha=False)

            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            images.append(img)

        doc.close()
        return images

    def _extract_text_from_docx(self, file_bytes: bytes, workflow_id: str = "") -> str:
        """Extract text directly from a .docx file."""
        if not HAS_DOCX:
            raise ValueError("python-docx not installed - cannot process .docx files")

        try:
            doc = DocxDocument(io.BytesIO(file_bytes))
            paragraphs = []

            for para in doc.paragraphs:
                if para.text.strip():
                    paragraphs.append(para.text)

            for table in doc.tables:
                for row in table.rows:
                    row_text = []
                    for cell in row.cells:
                        if cell.text.strip():
                            row_text.append(cell.text.strip())
                    if row_text:
                        paragraphs.append(" | ".join(row_text))

            text = "\n\n".join(paragraphs)
            logger.info(
                "[%s] Extracted %s paragraphs from DOCX",
                workflow_id,
                len(paragraphs),
            )
            return text

        except Exception as e:
            logger.error("[%s] Error extracting text from DOCX: %s", workflow_id, e)
            raise ValueError(f"Failed to extract text from DOCX: {e}")

    async def _extract_from_image(
        self,
        image: Image.Image,
        page_num: int,
        workflow_id: str,
        model_name: str,
    ) -> str:
        """Extract text from a single image with an optional handwriting retry."""
        try:
            primary_image = self._prepare_image_for_ocr(image, enhanced=False)
            primary_text = await self._run_ocr_prompt(
                primary_image,
                OCR_PROMPT,
                model_name,
            )
            primary_text = self._clean_extracted_text(primary_text)

            best_text = primary_text

            if self._should_retry_handwriting_pass(primary_image, primary_text):
                logger.info(
                    "[%s] Page %s: retrying OCR with enhanced handwriting settings",
                    workflow_id,
                    page_num,
                )
                enhanced_image = self._prepare_image_for_ocr(image, enhanced=True)
                retry_text = await self._run_ocr_prompt(
                    enhanced_image,
                    HANDWRITING_RETRY_PROMPT,
                    model_name,
                )
                retry_text = self._clean_extracted_text(retry_text)

                if self._score_candidate(retry_text) >= self._score_candidate(best_text):
                    best_text = retry_text

            logger.info(
                "[%s] Page %s: %s chars extracted",
                workflow_id,
                page_num,
                len(best_text),
            )
            return best_text

        except Exception as e:
            logger.error("[%s] Page %s OCR error: %s", workflow_id, page_num, e)
            return f"[Error extracting text from page {page_num}: {e}]"

    async def _extract_structure(
        self,
        image: Image.Image,
        workflow_id: str,
        model_name: str,
    ) -> Dict[str, Any]:
        """Extract document structure from the first page."""
        try:
            prepared_image = self._prepare_image_for_ocr(image, enhanced=False)
            text = await self._run_ocr_prompt(
                prepared_image,
                STRUCTURE_PROMPT,
                model_name,
            )
            text = self._clean_extracted_text(text)

            import json

            if text.startswith("```"):
                text = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", text)
                text = re.sub(r"\n?```$", "", text)
                text = text.strip()

            structure = json.loads(text)
            return structure

        except Exception as e:
            logger.error("[%s] Structure extraction error: %s", workflow_id, e)
            return {"error": str(e)}

    async def _run_ocr_prompt(
        self,
        image: Image.Image,
        prompt: str,
        model_name: str,
    ) -> str:
        """Send an OCR prompt to Gemini and return the raw text response."""
        img_byte_arr = io.BytesIO()
        image.save(img_byte_arr, format="PNG")
        img_bytes = img_byte_arr.getvalue()

        if self.client is not None:
            try:
                response = await asyncio.to_thread(
                    self.client.models.generate_content,
                    model=model_name,
                    contents=[
                        types.Content(
                            role="user",
                            parts=[
                                types.Part.from_text(text=prompt),
                                types.Part.from_bytes(data=img_bytes, mime_type="image/png"),
                            ],
                        )
                    ],
                    config=gemini_generation_config(temperature=0.0),
                )
                return (response.text or "").strip()
            except Exception as e:
                if self.use_vertex and self.api_key_client is not None:
                    logger.warning(
                        "Vertex OCR request failed for model %s. Falling back to Google GenAI API key: %s",
                        model_name,
                        e,
                    )
                    response = await asyncio.to_thread(
                        self.api_key_client.models.generate_content,
                        model=model_name,
                        contents=[
                            types.Content(
                                role="user",
                                parts=[
                                    types.Part.from_text(text=prompt),
                                    types.Part.from_bytes(data=img_bytes, mime_type="image/png"),
                                ],
                            )
                        ],
                        config=gemini_generation_config(temperature=0.0),
                    )
                    return (response.text or "").strip()
                if self.model is not None and HAS_LEGACY_SDK:
                    logger.warning(
                        "Gemini OCR request failed for model %s. Falling back to legacy API key mode: %s",
                        model_name,
                        e,
                    )
                else:
                    raise

        legacy_model = self._get_legacy_model(model_name)
        response = await asyncio.to_thread(
            legacy_model.generate_content,
            [
                prompt,
                {"mime_type": "image/png", "data": base64.b64encode(img_bytes).decode()},
            ],
        )
        return (getattr(response, "text", "") or "").strip()

    def _get_legacy_model(self, model_name: str):
        """Create or reuse a legacy Gemini model for API key mode."""
        if not self.api_key or not HAS_LEGACY_SDK:
            raise RuntimeError("Legacy Gemini API key fallback is not configured")

        if model_name == self.model_name and self.model is not None:
            return self.model

        genai_legacy.configure(api_key=self.api_key)
        return genai_legacy.GenerativeModel(
            model_name=model_name,
            generation_config={
                "temperature": 0.0,
                "top_p": 0.95,
                "max_output_tokens": 65536,
            },
        )

    def _prepare_image_for_ocr(
        self,
        image: Image.Image,
        *,
        enhanced: bool,
    ) -> Image.Image:
        """Normalise a scanned page before sending it to the OCR model."""
        prepared = ImageOps.exif_transpose(image).convert("RGB")

        if enhanced:
            prepared = ImageOps.grayscale(prepared)
            prepared = ImageOps.autocontrast(prepared, cutoff=1)
            prepared = prepared.filter(ImageFilter.SHARPEN)
            prepared = prepared.filter(ImageFilter.SHARPEN)
            minimum_side = 1800
        else:
            prepared = ImageOps.autocontrast(prepared, cutoff=1)
            minimum_side = 1400

        width, height = prepared.size
        smallest_side = max(1, min(width, height))
        if smallest_side < minimum_side:
            scale = minimum_side / smallest_side
            prepared = prepared.resize(
                (int(width * scale), int(height * scale)),
                Image.Resampling.LANCZOS,
            )

        if prepared.mode != "RGB":
            prepared = prepared.convert("RGB")

        return prepared

    def _should_retry_handwriting_pass(
        self,
        image: Image.Image,
        text: str,
    ) -> bool:
        """Decide whether a page deserves a second, handwriting-focused pass."""
        cleaned = self._clean_extracted_text(text)
        if not cleaned:
            return True

        word_count = len(cleaned.split())
        illegible_count = cleaned.lower().count("[illegible]")
        width, height = image.size
        looks_like_full_page = width >= 1400 and height >= 1800

        if illegible_count >= 2:
            return True

        if looks_like_full_page and word_count < 30:
            return True

        return False

    def _score_candidate(self, text: str) -> int:
        """Score OCR candidates, preferring fuller text with fewer uncertainty markers."""
        cleaned = self._clean_extracted_text(text)
        if not cleaned:
            return -1000

        illegible_count = cleaned.lower().count("[illegible]")
        error_penalty = 250 if cleaned.startswith("[Error extracting text") else 0
        return len(cleaned) - (illegible_count * 120) - error_penalty

    def _clean_extracted_text(self, text: str) -> str:
        """Remove common wrapper artefacts from model OCR output."""
        if not text:
            return ""

        cleaned = text.replace("\r\n", "\n").strip()

        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", cleaned)
            cleaned = re.sub(r"\n?```$", "", cleaned)

        cleaned = cleaned.replace("```", "")
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

        return cleaned.strip()
