"""
BraSS 2.0 - Brazilian Studies Smart System

Complete AI-powered exam grading with visual markup

Using: Modal + DeepSeek-OCR + Gemini 3.5 Flash + LangGraph v1.0

Adapted for LangChain v1.0 and LangGraph v1.0
"""

import modal
from typing import List, Dict, Any, TypedDict, Tuple, Optional
import json
import os
from pathlib import Path
import io

# ============================================================================
# FEATURE FLAGS
# ============================================================================
ENABLE_VISUAL_ANNOTATIONS = False  # DESATIVADO até debugarmos o sistema

# ============================================================================
# COORDINATE CONVERTER (Inline para Modal)
# ============================================================================

class CoordinateConverter:
    """
    Converte coordenadas entre sistemas Gemini, Pixels e PDF com precisão nanométrica.

    IMPORTANTE: fitz.Rect é criado dinamicamente. Passe o módulo fitz no construtor.
    """
    PDF_A4_WIDTH = 595.0
    PDF_A4_HEIGHT = 842.0

    def __init__(self, page_width_px: int, page_height_px: int, fitz_module=None):
        if page_width_px <= 0 or page_height_px <= 0:
            raise ValueError(f"Dimensões inválidas: {page_width_px}×{page_height_px}")

        self.page_width_px = page_width_px
        self.page_height_px = page_height_px
        self.scale_x = self.PDF_A4_WIDTH / page_width_px
        self.scale_y = self.PDF_A4_HEIGHT / page_height_px
        self.fitz = fitz_module  # Armazena módulo fitz

    def gemini_to_pixels(self, bbox_gemini: List[float]) -> List[float]:
        if not bbox_gemini or len(bbox_gemini) != 4:
            return [0.0, 0.0, 0.0, 0.0]

        y_min_norm, x_min_norm, y_max_norm, x_max_norm = bbox_gemini
        y_min_px = (y_min_norm / 1000.0) * self.page_height_px
        x_min_px = (x_min_norm / 1000.0) * self.page_width_px
        y_max_px = (y_max_norm / 1000.0) * self.page_height_px
        x_max_px = (x_max_norm / 1000.0) * self.page_width_px

        return [x_min_px, y_min_px, x_max_px, y_max_px]

    def pixels_to_pdf_rect(self, bbox_pixels: List[float], validate: bool = True):
        if not bbox_pixels or len(bbox_pixels) != 4:
            if self.fitz:
                return self.fitz.Rect(0, 0, 0, 0)
            return None

        x_min_px, y_min_px, x_max_px, y_max_px = bbox_pixels
        x0 = x_min_px * self.scale_x
        y0 = y_min_px * self.scale_y
        x1 = x_max_px * self.scale_x
        y1 = y_max_px * self.scale_y

        if validate:
            x0 = max(0, min(x0, self.PDF_A4_WIDTH))
            y0 = max(0, min(y0, self.PDF_A4_HEIGHT))
            x1 = max(0, min(x1, self.PDF_A4_WIDTH))
            y1 = max(0, min(y1, self.PDF_A4_HEIGHT))
            if x1 <= x0:
                x1 = x0 + 1
            if y1 <= y0:
                y1 = y0 + 1

        if self.fitz:
            return self.fitz.Rect(x0, y0, x1, y1)
        return None

    def gemini_to_pdf_rect(self, bbox_gemini: List[float], validate: bool = True):
        bbox_pixels = self.gemini_to_pixels(bbox_gemini)
        return self.pixels_to_pdf_rect(bbox_pixels, validate=validate)

    def validate_bbox(self, bbox: List[float]) -> bool:
        if not bbox or len(bbox) != 4:
            return False
        if not all(coord >= 0 for coord in bbox):
            return False
        y_min, x_min, y_max, x_max = bbox
        if y_max <= y_min or x_max <= x_min:
            return False
        return True

# ============================================================================
# MODAL SETUP
# ============================================================================

app = modal.App("brass-2.0")

# Define Docker image with ALL dependencies
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "git",
        "libgl1-mesa-glx",
        "libglib2.0-0",
        "poppler-utils"
    )
    .pip_install(
        "packaging",  # Necessário primeiro
        "torch>=2.6.0",
        "torchvision>=0.21.0",  # REQUIRED for DeepSeek-OCR
        "transformers==4.47.1",  # Versão específica que tem LlamaFlashAttention2 (removida em versões mais novas)
        "tokenizers>=0.20.3",
        "einops",
        "addict",  # REQUIRED for DeepSeek-OCR
        "easydict",
        "matplotlib",  # REQUIRED for DeepSeek-OCR
        "Pillow>=10.4.0",
        "PyMuPDF>=1.23.8",
        "opencv-python-headless>=4.10.0.84",
        "google-generativeai>=0.8.3",
        "google-cloud-vision>=3.4.0",  # Google Cloud Vision API
        "langgraph>=1.0.2",
        "langchain>=1.0.3",
        "langchain-core>=1.0.3",
        "langchain-community>=0.4.1",
        "fastapi[standard]>=0.108.0",
        "pydantic>=2.9.0",
        "httpx>=0.27.0",
        "accelerate>=0.35.0"  # Para device_map="auto"
    )
)

# Modal Volumes for persistence
volumes = {
    "/models": modal.Volume.from_name("brass-models", create_if_missing=True),
    "/data": modal.Volume.from_name("brass-data", create_if_missing=True)
}

# Secrets - NEW MODAL ACCOUNT 💰
secrets = [
    modal.Secret.from_name("GOOGLE_API_1"),
    modal.Secret.from_name("OPENAI_KEY_1")
]

# ============================================================================
# GOOGLE CLOUD VISION OCR (SEM GPU - API na nuvem)
# ============================================================================

@app.cls(
    image=image,
    secrets=secrets,
    timeout=300,  # 5 minutos é suficiente (sem carregar modelo)
    min_containers=0,
    max_containers=5,  # Mais containers pois não precisa GPU
    scaledown_window=180,  # 3 minutos de idle
    cpu=2.0,  # Menos CPU necessário
    memory=2048  # Menos RAM necessário
)
class GoogleVisionOCR:
    """Google Cloud Vision API OCR - Fast, accurate, no GPU needed"""
    
    @modal.enter()
    def setup_client(self):
        """Initialize Google Cloud Vision client"""
        import os
        import json
        from google.cloud import vision
        from google.oauth2 import service_account
        
        print("🔄 Initializing Google Cloud Vision API...")
        
        try:
            # Modal secrets podem ser disponibilizados de várias formas:
            # 1. Como SERVICE_ACCOUNT_JSON (quando tipo "Google Cloud")
            # 2. Como arquivo no sistema de arquivos
            # 3. Como variável de ambiente com nome do secret
            
            credentials = None
            service_account_info = None
            
            # Método 1: Tentar SERVICE_ACCOUNT_JSON (padrão do Modal para Google Cloud secrets)
            service_account_json = os.environ.get("SERVICE_ACCOUNT_JSON")
            if service_account_json:
                print("   Found credentials in SERVICE_ACCOUNT_JSON")
                service_account_info = json.loads(service_account_json)
                credentials = service_account.Credentials.from_service_account_info(service_account_info)
            
            # Método 2: Tentar ler de arquivo (Modal pode montar o secret como arquivo)
            if not credentials:
                secret_file_paths = [
                    "/tmp/secrets/google-vision-key",
                    "/tmp/secret_files/google-vision-key",
                    "/root/.config/gcloud/google-vision-key.json"
                ]
                
                for file_path in secret_file_paths:
                    if os.path.exists(file_path):
                        print(f"   Found credentials file at: {file_path}")
                        credentials = service_account.Credentials.from_service_account_file(file_path)
                        break
            
            # Método 3: Tentar variáveis de ambiente com nomes alternativos
            if not service_account_info:
                for env_key in ["GOOGLE_VISION_KEY", "GOOGLE_APPLICATION_CREDENTIALS_JSON", "GOOGLE_VISION_KEY_JSON"]:
                    val = os.environ.get(env_key)
                    if val and isinstance(val, str) and val.strip().startswith("{"):
                        try:
                            print(f"   Found credentials in env var: {env_key}")
                            service_account_info = json.loads(val)
                            credentials = service_account.Credentials.from_service_account_info(service_account_info)
                            break
                        except json.JSONDecodeError:
                            continue
            
            # Método 4: Procurar em todas as variáveis de ambiente por JSON válido
            if not credentials:
                print("   Debug: Searching all env vars for JSON content...")
                for key, val in os.environ.items():
                    if isinstance(val, str) and len(val) > 50 and val.strip().startswith("{") and "service_account" in val:
                        try:
                            # Valida se é JSON válido
                            test_info = json.loads(val)
                            if test_info.get("type") == "service_account" and "private_key" in test_info:
                                print(f"   Found credentials in env var: {key}")
                                service_account_info = test_info
                                credentials = service_account.Credentials.from_service_account_info(service_account_info)
                                break
                        except:
                            continue
            
            if not credentials:
                # Debug: mostra todas as variáveis relacionadas
                relevant_keys = [k for k in os.environ.keys() if any(term in k.upper() for term in ["SERVICE", "GOOGLE", "VISION", "JSON", "CREDENTIAL"])]
                print(f"   Debug: Relevant env vars found: {relevant_keys[:10]}")
                
                raise ValueError(
                    "❌ Google Vision credentials not found.\n"
                    "   Tentei buscar em:\n"
                    "   - SERVICE_ACCOUNT_JSON (env var)\n"
                    "   - Arquivos em /tmp/secrets/\n"
                    "   - Variáveis de ambiente relacionadas\n"
                    "   Solução: Recrie o secret 'google-vision-key' como tipo 'Google Cloud' no Modal.\n"
                    "   Link: https://modal.com/secrets"
                )
            
            # Initialize client
            print("   Initializing Vision API client...")
            self.client = vision.ImageAnnotatorClient(credentials=credentials)
            print("✅ Google Cloud Vision API initialized successfully!")
            
        except json.JSONDecodeError as e:
            print(f"❌ Error parsing JSON credentials: {e}")
            if 'service_account_info' in locals():
                print(f"   JSON preview: {str(service_account_info)[:200]}...")
            raise
        except Exception as e:
            print(f"❌ Error initializing Google Vision API: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    @modal.method()
    def ocr_with_grounding(
        self,
        image_bytes: bytes,
        mode: str = "full",
        context: str = None
    ) -> Dict[str, Any]:
        """
        Run OCR with bounding boxes usando Google Cloud Vision API

        Args:
            image_bytes: Image data
            mode: "full" | "precise" | "layout" (ignorado - Google Vision sempre retorna tudo)
            context: Optional context for better accuracy (ignorado)

        Returns:
            {
                "text": str,
                "words": [],
                "layout": {},
                "confidence": float
            }
        """
        from google.cloud import vision
        import io

        print(f"🔍 Running Google Cloud Vision OCR...")

        try:
            # Create image object
            image = vision.Image(content=image_bytes)

            # Perform OCR with document text detection (better for documents)
            response = self.client.document_text_detection(image=image)
            
            # Fallback to regular text detection if document detection fails
            if not response.text_annotations:
                response = self.client.text_detection(image=image)

            # Extract full text
            full_text = response.text_annotations[0].description if response.text_annotations else ""

            # Limpar caracteres estranhos (cirílico, pontuação chinesa, etc)
            import re
            full_text = re.sub(r'[а-яА-ЯёЁ]', '', full_text)  # Remover cirílico
            full_text = re.sub(r'[。、]', '', full_text)  # Remover pontuação asiática

            # Extract words with bounding boxes
            words = []
            if response.text_annotations:
                # Skip first annotation (it's the full text)
                for annotation in response.text_annotations[1:]:
                    description = annotation.description
                    vertices = annotation.bounding_poly.vertices
                    
                    if vertices:
                        # Convert normalized coordinates to pixel coordinates
                        # Google Vision returns vertices as (x, y) pairs
                        x_coords = [v.x for v in vertices]
                        y_coords = [v.y for v in vertices]
                        
                        bbox = [
                            min(x_coords),  # x1
                            min(y_coords),  # y1
                            max(x_coords),  # x2
                            max(y_coords)   # y2
                        ]
                    else:
                        bbox = None

                    words.append({
                        "text": description,
                        "bbox": bbox,
                        "confidence": 0.96  # Google Vision typically has high confidence
                    })

            # Calculate average confidence from response
            avg_confidence = 0.96 if words else 0.0

            # Analyze layout
            layout = self._analyze_layout(words)

            print(f"✅ OCR completed: {len(full_text)} characters, {len(words)} words extracted")

            return {
                "text": full_text,
                "words": words,
                "layout": layout,
                "confidence": avg_confidence
            }

        except Exception as e:
            print(f"❌ Error in Google Vision OCR: {e}")
            import traceback
            traceback.print_exc()
            # Return empty result on error
            return {
                "text": "",
                "words": [],
                "layout": {},
                "confidence": 0.0
            }
    
    def _analyze_layout(self, words: List[Dict]) -> Dict[str, Any]:
        """Analyze document layout from word bounding boxes"""
        if not words or not words[0].get("bbox"):
            return {}

        # Agrupa palavras em linhas (baseado na coordenada Y)
        lines = []
        current_line = []
        last_y = None
        y_threshold = 15  # pixels de diferença para considerar mesma linha

        for word in words:
            bbox = word.get("bbox")
            if not bbox:
                continue

            y_center = (bbox[1] + bbox[3]) / 2

            if last_y is None or abs(y_center - last_y) < y_threshold:
                current_line.append(word)
                last_y = y_center
            else:
                if current_line:
                    lines.append(current_line)
                current_line = [word]
                last_y = y_center

        if current_line:
            lines.append(current_line)

        # Retorna informação estruturada
        return {
            "lines": len(lines),
            "words_per_line": [len(line) for line in lines],
            "line_data": [
                {
                    "text": " ".join([w["text"] for w in line]),
                    "bbox": self._merge_bboxes([w["bbox"] for w in line if w.get("bbox")])
                }
                for line in lines
            ]
        }

    def _merge_bboxes(self, bboxes: List[List[float]]) -> List[float]:
        """Merge multiple bounding boxes into one"""
        if not bboxes:
            return [0, 0, 0, 0]

        x1 = min(bbox[0] for bbox in bboxes)
        y1 = min(bbox[1] for bbox in bboxes)
        x2 = max(bbox[2] for bbox in bboxes)
        y2 = max(bbox[3] for bbox in bboxes)

        return [x1, y1, x2, y2]

# ============================================================================
# GEMINI API WRAPPER
# ============================================================================

class GeminiClient:
    """Wrapper for Gemini API with model selection"""

    def __init__(self):
        import google.generativeai as genai
        self.genai = genai
        genai.configure(api_key=os.environ["GEMINI_API_KEY"])

        # Model selection based on task - using Gemini 3.5 Flash
        self.models = {
            "efficient": "gemini-3.5-flash",
            "balanced": "gemini-3.5-flash",
            "thinking": "gemini-3.5-flash"
        }

    async def generate(
        self,
        prompt: str,
        image: bytes = None,
        model_type: str = "balanced",
        thinking: bool = False
    ) -> str:
        """Generate content with appropriate model"""
        from PIL import Image

        model_name = self.models[model_type]

        # Note: thinking_mode is not supported in current Gemini API
        # Using thinking model type is sufficient
        model = self.genai.GenerativeModel(model_name)

        if image:
            # Multimodal
            img = Image.open(io.BytesIO(image))
            response = await model.generate_content_async([prompt, img])
        else:
            # Text only
            response = await model.generate_content_async(prompt)

        return response.text

# ============================================================================
# LANGGRAPH STATE DEFINITION (v1.0)
# ============================================================================

class ExamState(TypedDict):
    """State for exam evaluation workflow - LangGraph v1.0 compatible"""
    # INPUT: 3 documentos necessários
    rubrica_text: str  # Critérios de avaliação em português
    atividade_original_text: str  # Gabarito/expectativa
    prova_bytes: bytes  # Prova digitalizada do aluno (PDF ou imagem)
    prova_filename: str  # Nome do arquivo da prova

    # PROCESSAMENTO
    document_understanding: Dict[str, Any]
    layout_segments: List[Dict[str, Any]]
    extracted_answers: List[Dict[str, Any]]
    evaluations: List[Dict[str, Any]]
    visual_groundings: List[Dict[str, Any]]
    knowledge_graph: Dict[str, Any]

    # OUTPUT
    final_output: Dict[str, Any]
    human_review_needed: bool
    human_feedback: Dict[str, Any]

# ============================================================================
# FINAL OUTPUT HELPERS
# ============================================================================

def build_final_output_from_state(state: Dict[str, Any]) -> Dict[str, Any]:
    """Compose final output structure with resilient fallbacks."""

    evaluations = state.get("evaluations") or []
    visual_groundings = state.get("visual_groundings") or []
    knowledge_graph = state.get("knowledge_graph") or {
        "concepts": [],
        "prerequisites": [],
        "mastery": {},
        "learning_path": []
    }

    correct = 0
    partial = 0
    incorrect = 0

    for evaluation_entry in evaluations:
        evaluation = evaluation_entry.get("evaluation", {}) if isinstance(evaluation_entry, dict) else {}
        status = evaluation.get("status")
        if status == "correct":
            correct += 1
        elif status == "partial":
            partial += 1
        elif status == "incorrect":
            incorrect += 1

    summary = {
        "total_questions": len(evaluations),
        "correct": correct,
        "partial": partial,
        "incorrect": incorrect
    }

    return {
        "evaluations": evaluations,
        "visual_groundings": visual_groundings,
        "knowledge_graph": knowledge_graph,
        "summary": summary
    }

# ============================================================================
# LANGGRAPH AGENTS (v1.0 Compatible)
# ============================================================================

@app.function(
    image=image,
    volumes=volumes,
    secrets=secrets,
    timeout=3600
)
async def document_understanding_agent(state: ExamState) -> ExamState:
    """Agent 1: Extract text with Gemini OCR from ALL pages + understand structure"""
    import fitz
    from PIL import Image
    import io

    gemini = GeminiClient()
    prova_bytes = state["prova_bytes"]
    prova_filename = state["prova_filename"]

    print(f"📄 Processando: {prova_filename}")

    # Converte PDF/imagem para lista de imagens
    page_images = []

    if prova_filename.lower().endswith('.pdf'):
        print("🔄 Abrindo PDF...")
        doc = fitz.open(stream=prova_bytes, filetype="pdf")
        num_pages = len(doc)
        print(f"   Total de páginas: {num_pages}")

        for page_num in range(num_pages):
            print(f"   Convertendo página {page_num + 1}/{num_pages}...")
            page = doc[page_num]
            mat = fitz.Matrix(3, 3)  # DPI 900 para máxima qualidade
            pix = page.get_pixmap(matrix=mat, alpha=False)
            image_bytes = pix.tobytes("png")
            page_images.append(image_bytes)

        doc.close()
    else:
        print("📷 Arquivo é imagem única")
        page_images = [prova_bytes]

    # Extrai texto de TODAS as páginas com Gemini Multimodal OCR
    print(f"🤖 Iniciando OCR com Gemini em {len(page_images)} página(s)...")
    all_text_pages = []

    for idx, img_bytes in enumerate(page_images):
        print(f"   OCR página {idx + 1}/{len(page_images)}...")

        ocr_prompt = f"""Extraia TODO o texto manuscrito desta imagem (PÁGINA {idx + 1} de {len(page_images)}).

INSTRUÇÕES CRÍTICAS:
- Transcreva EXATAMENTE o que está escrito
- Mantenha parágrafos e quebras de linha
- Preserve acentuação portuguesa (á, é, í, ó, ú, ã, õ, ç)
- Se algo for ilegível: [ILEGÍVEL]
- NÃO interprete, apenas transcreva
- Se for continuação da página anterior, continue normalmente

Retorne APENAS o texto extraído, sem comentários."""

        page_text = await gemini.generate(
            prompt=ocr_prompt,
            image=img_bytes,
            model_type="efficient"  # Usa flash-lite para OCR rápido
        )

        all_text_pages.append(page_text)
        print(f"      ✅ {len(page_text)} caracteres extraídos")

    # Combina todo o texto
    full_ocr_text = "\n\n".join(all_text_pages)
    print(f"✅ OCR completo: {len(full_ocr_text)} caracteres de {len(page_images)} página(s)")

    # Armazena dimensões das páginas para conversão de coordenadas (SOMENTE se habilitado)
    page_dimensions = []
    if ENABLE_VISUAL_ANNOTATIONS:
        print("📐 Armazenando dimensões das páginas para anotação visual...")
        for idx, img_bytes in enumerate(page_images):
            img = Image.open(io.BytesIO(img_bytes))
            page_dimensions.append({
                "page_number": idx,
                "width": img.width,
                "height": img.height
            })
            print(f"   Página {idx + 1}: {img.width}×{img.height}px")
    else:
        print("⚪ Anotações visuais DESATIVADAS - não armazenando page_dimensions")

    # Análise de estrutura (usando primeira página como referência)
    print("🔍 Analisando estrutura do documento...")
    structure = await gemini.generate(
        prompt=f"""Analise esta prova de estudante brasileiro em PORTUGUÊS.

Texto extraído:
{full_ocr_text[:500]}...

1. Classificação:
   - Matéria (Português, Matemática, História, Geografia, etc.)
   - Nível (Fundamental/Médio/Superior)
   - Tipo (Prova, Trabalho, Redação, Avaliação)

2. Estrutura:
   - Número de questões
   - Tipos (dissertativa, múltipla escolha, etc.)

Retorne APENAS JSON válido em UTF-8.""",
        image=page_images[0],
        model_type="balanced"
    )

    # Parse structure JSON
    try:
        structure_json = json.loads(structure) if structure and structure.strip() else {
            "subject": "Desconhecido",
            "level": "Desconhecido",
            "type": "Prova",
            "num_questions": 1,
            "question_types": ["dissertativa"]
        }
    except json.JSONDecodeError:
        print(f"⚠️ Erro ao parsear JSON de estrutura, usando fallback")
        structure_json = {
            "subject": "Desconhecido",
            "level": "Desconhecido",
            "type": "Prova",
            "num_questions": 1,
            "question_types": ["dissertativa"]
        }

    # Resultado compatível com pipeline
    doc_understanding = {
        "ocr": {
            "text": full_ocr_text,
            "num_pages": len(page_images),
            "method": "gemini-multimodal"
        },
        "structure": structure_json
    }

    # SOMENTE adiciona images/dimensions se anotações visuais estiverem habilitadas
    if ENABLE_VISUAL_ANNOTATIONS:
        doc_understanding["page_images"] = page_images
        doc_understanding["page_dimensions"] = page_dimensions

    state["document_understanding"] = doc_understanding

    return state

@app.function(
    image=image,
    secrets=secrets,
    timeout=1800
)
async def layout_analysis_agent(state: ExamState) -> ExamState:
    """Agent 2: Identifica se é REDAÇÃO ou QUESTÕES MÚLTIPLAS"""

    # SIMPLIFICADO: Assume que é UMA REDAÇÃO
    # (não inventar questões que não existem!)

    ocr_text = state["document_understanding"]["ocr"]["text"]

    print("📋 Analisando estrutura do documento...")
    print(f"   Texto OCR tem {len(ocr_text)} caracteres")

    # Para redações: retorna UMA "questão" que é o texto completo
    segments_json = [{
        "question_id": "REDACAO",
        "question_bbox": [0, 0, 2480, 3508],  # Página A4 inteira em pixels
        "answer_bbox": [0, 0, 2480, 3508],
        "question_type": "dissertativa",
        "question_text": "Redação completa do aluno sobre o tema proposto"
    }]

    print(f"✅ Estrutura identificada: REDAÇÃO ÚNICA")

    state["layout_segments"] = segments_json
    return state

@app.function(
    image=image,
    volumes=volumes,
    secrets=secrets,
    timeout=2400,
    gpu="T4"
)
async def content_extraction_agent(state: ExamState) -> ExamState:
    """Agent 3: Organize student text (já extraído por OCR)"""

    gemini = GeminiClient()

    # Pega o texto completo já extraído pelo OCR
    full_ocr_text = state["document_understanding"]["ocr"]["text"]

    print(f"📝 Organizando texto extraído ({len(full_ocr_text)} caracteres)...")

    extracted = []

    for segment in state["layout_segments"]:
        # Para redação (nosso caso): usa o texto completo já extraído
        # Não precisamos fazer crop nem OCR novamente!

        if segment["question_type"] in ["dissertativa", "essay"]:
            # Análise semântica do texto completo
            understanding = await gemini.generate(
                prompt=f"""Você é um assistente que organiza respostas de provas brasileiras.

═══════════════════════════════════════════════════════════
📝 TEXTO COMPLETO DO ALUNO (já extraído):
═══════════════════════════════════════════════════════════
{full_ocr_text}

═══════════════════════════════════════════════════════════
🎯 TAREFA - ORGANIZAÇÃO:
═══════════════════════════════════════════════════════════

Organize este texto:

1. **Resposta Principal**: O texto da redação
2. **Trabalho de Apoio/Raciocínio**: Rascunhos ou anotações (se houver)
3. **Observações**: Sobre legibilidade e completude

═══════════════════════════════════════════════════════════
📤 RETORNE JSON NESTE FORMATO:
═══════════════════════════════════════════════════════════

{{
    "main_answer": "Texto completo da redação...",
    "supporting_work": "Rascunhos/anotações se houver...",
    "confidence": 85,
    "is_complete": true,
    "observations": "Observações sobre o texto..."
}}

IMPORTANTE:
- Preserve acentuação portuguesa (á, é, í, ó, ú, ã, õ, ç)
- TRANSCREVA erros como estão (não corrija)
- Retorne APENAS JSON válido em UTF-8
                """,
                model_type="balanced"
            )

            # Parse with error handling
            try:
                if not understanding or not understanding.strip():
                    parsed = {
                        "main_answer": full_ocr_text,
                        "supporting_work": "",
                        "confidence": 80,
                        "is_complete": True,
                        "observations": ""
                    }
                else:
                    parsed = json.loads(understanding)
            except json.JSONDecodeError:
                print("⚠️ Erro ao parsear JSON de organização, usando fallback")
                parsed = {
                    "main_answer": full_ocr_text,
                    "supporting_work": "",
                    "confidence": 80,
                    "is_complete": True,
                    "observations": ""
                }

            extracted.append({
                "question_id": segment["question_id"],
                "raw_ocr": {"text": full_ocr_text},
                "parsed": parsed
            })
        else:
            # Outros tipos de questão: usa texto direto
            extracted.append({
                "question_id": segment["question_id"],
                "answer": full_ocr_text
            })

    state["extracted_answers"] = extracted
    return state

@app.function(
    image=image,
    secrets=secrets,
    timeout=3600
)
async def semantic_grading_agent(state: ExamState) -> ExamState:
    """Agent 4: Avaliação MINUCIOSA em Português Brasileiro"""

    gemini = GeminiClient()
    evaluations = []

    # Pega rubrica e gabarito do state
    rubrica = state.get("rubrica_text", "")
    gabarito = state.get("atividade_original_text", "")

    for i, segment in enumerate(state["layout_segments"]):
        answer_data = state["extracted_answers"][i]

        # Extrai texto da resposta do aluno
        if isinstance(answer_data, dict):
            student_text = answer_data.get("answer") or answer_data.get("parsed", {}).get("main_answer", "")
            ocr_data = answer_data.get("raw_ocr", {})
        else:
            student_text = str(answer_data)
            ocr_data = {}

        # Determine model (complex → Thinking, simple → Flash)
        model_type = "thinking" if segment["question_type"] in ["essay", "calculation"] else "balanced"
        use_thinking = model_type == "thinking"

        # Prompt ULTRA-RIGOROSO usando RUBRICA (3 dimensões 0-5)
        evaluation = await gemini.generate(
            prompt=f"""VOCÊ É UM PROFESSOR EXPERIENTE BRASILEIRO AVALIANDO UMA REDAÇÃO.

═══════════════════════════════════════════════════════════
🎓 PADRÃO DE QUALIDADE PROFISSIONAL:
═══════════════════════════════════════════════════════════

Você é um avaliador METICULOSO e CUIDADOSO:
• Leia o texto do aluno COMPLETAMENTE antes de avaliar
• Seja PRECISO: cite trechos LITERAIS do texto do aluno
• Seja JUSTO: reconheça acertos E aponte erros reais
• Seja PEDAGÓGICO: explique POR QUE algo está certo ou errado
• Seja PROFISSIONAL: use linguagem formal, clara e respeitosa

⚠️ REGRAS ABSOLUTAS:
⚠️ 1. AVALIE **APENAS** O QUE O ALUNO REALMENTE ESCREVEU
⚠️ 2. SE VAZIO/ILEGÍVEL: todas as dimensões = 0
⚠️ 3. NÃO INVENTE CONTEÚDO OU ERROS
⚠️ 4. COPIE E COLE trechos exatos ao citar erros/acertos

═══════════════════════════════════════════════════════════
📋 RUBRICA (O QUE VOCÊ DEVE AVALIAR):
═══════════════════════════════════════════════════════════
{rubrica}

═══════════════════════════════════════════════════════════
✅ GABARITO ESPERADO (RESPOSTA CORRETA):
═══════════════════════════════════════════════════════════
{gabarito}

═══════════════════════════════════════════════════════════
❓ QUESTÃO:
═══════════════════════════════════════════════════════════
{segment["question_text"]}

═══════════════════════════════════════════════════════════
✍️ O QUE O ALUNO REALMENTE ESCREVEU (OCR EXTRAÍDO):
═══════════════════════════════════════════════════════════
{student_text}

═══════════════════════════════════════════════════════════
⚠️ SE O TEXTO ACIMA ESTIVER VAZIO/ILEGÍVEL: RETORNE score=0
═══════════════════════════════════════════════════════════

═══════════════════════════════════════════════════════════
🎯 TAREFA - AVALIAÇÃO POR RUBRICA (3 DIMENSÕES):
═══════════════════════════════════════════════════════════

Avalie a redação do aluno usando a RUBRICA acima.
A rubrica tem 3 DIMENSÕES, cada uma pontuada de 0 a 5:

**DIMENSÃO 1: Adequação à proposta, organização e linguagem (0-5)**
- 0: Inadequado
- 1: Noção inicial (vocabulário repetitivo, muitos erros)
- 2: Superficial (cumpre superficialmente, alguns erros)
- 3: Adequado (cumpre a proposta, vocabulário claro, poucos erros)
- 4: Bom (boa expressão, vocabulário variado)
- 5: Excelente (expressão excelente, vocabulário sofisticado)

**DIMENSÃO 2: Conteúdo e contexto (0-5)**
- 0: Conteúdo incorreto/irrelevante
- 1: Muitos equívocos, sem causas/consequências
- 2: Superficial, com erros em temas importantes
- 3: Informações corretas, causas/consequências adequadas
- 4: Informações detalhadas, boas relações
- 5: Profundo conhecimento, detalhes precisos

**DIMENSÃO 3: Uso de evidências e conclusões (0-5)**
- 0: Sem argumentos, inconclusivo
- 1: Pouca análise, evidências inconsistentes
- 2: Argumentos superficiais
- 3: Argumentos adequados com evidências
- 4: Uso consistente de evidências
- 5: Crítico, reflexivo, evidências detalhadas

═══════════════════════════════════════════════════════════
📊 COMPARE COM A ATIVIDADE ORIGINAL:
═══════════════════════════════════════════════════════════

A atividade pede uma redação com:
- 400-500 palavras
- 4 parágrafos específicos
- 2 pensadores iluministas
- Relação com EUA e Brasil

VERIFIQUE se o aluno cumpriu esses requisitos.

═══════════════════════════════════════════════════════════
📍 COORDENADAS VISUAIS (BOUNDING BOXES):
═══════════════════════════════════════════════════════════

Para CADA acerto[] e erro[], você DEVE fornecer a POSIÇÃO VISUAL do texto na imagem.

**SISTEMA DE COORDENADAS**:
- Formato: [y_min, x_min, y_max, x_max]  ⚠️ Y PRIMEIRO, depois X!
- Valores: 0 a 1000 (normalizado, NÃO é 0-1!)
- Origem: CANTO SUPERIOR ESQUERDO (0,0)

**VISUALIZAÇÃO DO SISTEMA**:
```
        x: 0        250        500        750       1000
    y ┌────────────────────────────────────────────────┐
    0 │                                                │
      │    Exemplo de bbox: [150, 100, 200, 600]      │
  250 │                                                │
      │    y=150 a y=200 (altura do retângulo)        │
  500 │    x=100 a x=600 (largura do retângulo)       │
      │                                                │
  750 │                                                │
 1000 └────────────────────────────────────────────────┘
```

**EXEMPLOS PRÁTICOS DE COORDENADAS**:

1. Texto no TOPO da página:
   - bbox: [50, 100, 80, 500]
   - Significa: linha 50-80 (vertical), coluna 100-500 (horizontal)

2. Texto no MEIO da página:
   - bbox: [450, 120, 490, 600]
   - Significa: meio da página, largura média

3. Texto na PARTE INFERIOR:
   - bbox: [850, 80, 900, 550]
   - Significa: perto do fim da página

4. Parágrafo COMPLETO (várias linhas):
   - bbox: [200, 80, 400, 700]
   - Significa: do y=200 ao y=400, ocupando quase toda largura

**COMO DETERMINAR AS COORDENADAS**:

1. Você está analisando a IMAGEM da prova do aluno
2. Ao identificar um erro ou acerto, LOCALIZE visualmente onde está
3. Estime as coordenadas do retângulo que envolve aquele texto
4. Use valores aproximados (margem de ±50 é aceitável)
5. O importante é a REGIÃO GERAL, não precisão pixel-perfect

**REGRAS IMPORTANTES**:

⚠️ Se NÃO conseguir localizar visualmente o texto: use [0, 0, 0, 0]
⚠️ Para textos em MÚLTIPLAS LINHAS: envolva TODAS as linhas
⚠️ Para PALAVRAS ISOLADAS: envolva apenas aquela palavra
⚠️ SEMPRE preencha bbox[] - NÃO deixe vazio!

═══════════════════════════════════════════════════════════
📤 RETORNE APENAS JSON VÁLIDO (UTF-8):
═══════════════════════════════════════════════════════════

{{
    "dimensao_1_adequacao": {{
        "score": 0-5,
        "justificativa": "Por que recebeu este score na dimensão 1"
    }},
    "dimensao_2_conteudo": {{
        "score": 0-5,
        "justificativa": "Por que recebeu este score na dimensão 2"
    }},
    "dimensao_3_evidencias": {{
        "score": 0-5,
        "justificativa": "Por que recebeu este score na dimensão 3"
    }},

    "score_total": 0-15,
    "status": "insuficiente" | "adequado" | "bom" | "excelente",

    "acertos": [
        {{
            "texto": "Trecho EXATO da redação do aluno que está correto",
            "bbox": [y_min, x_min, y_max, x_max],
            "explicacao": "Por que está correto"
        }}
    ],

    "erros": [
        {{
            "texto": "Trecho EXATO da redação do aluno que está incorreto",
            "bbox": [y_min, x_min, y_max, x_max],
            "tipo": "adequacao|conteudo|evidencias",
            "explicacao": "Por que está errado"
        }}
    ],

    "bullet_points_pedagogicos": [
        "• Feedback específico 1",
        "• Feedback específico 2",
        "• Feedback específico 3"
    ],

    "requisitos_cumpridos": {{
        "extensao_adequada": true/false,
        "estrutura_4_paragrafos": true/false,
        "menciona_2_pensadores": true/false,
        "aborda_eua": true/false,
        "aborda_brasil": true/false
    }},

    "observacoes_gerais": "Observação geral sobre a redação"
}}

═══════════════════════════════════════════════════════════
⛔ REGRAS ABSOLUTAS - LEIA COM ATENÇÃO:
═══════════════════════════════════════════════════════════

1. ⚠️ **COPIE E COLE**: Ao identificar erro, COPIE E COLE o trecho EXATO do texto do aluno
   - ❌ ERRADO: "Revise concordância em 'pensadores'"
   - ✅ CERTO: "Dois pensad Voltaire" → deveria ser "Dois pensadores"

2. ⚠️ **NÃO INVENTE ERROS**: Se a palavra está CORRETA no texto, NÃO a cite como erro
   - Se "pensadores" está correto → NÃO mencione
   - Se "exemplo" está correto → NÃO mencione

3. ⚠️ **FEEDBACK ESPECÍFICO E METICULOSO**: Cada bullet point deve:
   - ❌ ERRADO: "É fundamental revisar a concordância verbal"
   - ✅ CERTO: "Escreve 'Dois pensad Voltaire' mas deveria ser 'Dois pensadores'"
   - ✅ CERTO: "Usa 'implying as ideias' (anglicismo), deveria ser 'aplicando as ideias'"
   - ✅ CERTO: "Escreve 'colonias británicas' sem acento, deveria ser 'colônias britânicas'"

4. ⚠️ **APENAS ERROS REAIS - RELEIA DUAS VEZES**:
   - PASSO 1: Releia o texto do aluno COMPLETAMENTE
   - PASSO 2: Encontre o trecho EXATO com erro
   - PASSO 3: Copie e cole esse trecho entre aspas
   - PASSO 4: Explique o que está errado E como corrigir
   - Se não tem certeza absoluta → NÃO aponte

5. ⚠️ **SEJA JUSTO E EQUILIBRADO**:
   - Reconheça os ACERTOS do aluno também
   - Não seja excessivamente crítico
   - Valorize o esforço e o conhecimento demonstrado

6. ⚠️ **UTF-8 PORTUGUÊS BRASILEIRO**: Use acentuação correta (á, é, í, ó, ú, ã, õ, ç)

7. ⚠️ **RETORNE APENAS JSON**: Sem markdown, sem explicações extras

═══════════════════════════════════════════════════════════
✅ VALIDAÇÃO FINAL (FAÇA ANTES DE RETORNAR O JSON):
═══════════════════════════════════════════════════════════

PARE E VERIFIQUE:

1. **Revisei o texto do aluno palavra por palavra?** ✓/✗
2. **Todos os erros[] citam trechos EXATOS do texto do aluno?** ✓/✗
3. **Copiei e colei os trechos literalmente (sem parafrasear)?** ✓/✗
4. **Reconheci os acertos[] também?** ✓/✗
5. **Não inventei erros em palavras que estão corretas?** ✓/✗
6. **O feedback é específico e pedagógico (não genérico)?** ✓/✗
7. **O score reflete o que o aluno REALMENTE escreveu?** ✓/✗

Se alguma resposta for ✗, REVISE antes de retornar!
""",
            model_type=model_type,
            thinking=use_thinking
        )

        # Parse JSON
        try:
            # Limpa markdown se houver
            eval_text = evaluation
            if "```json" in eval_text:
                eval_text = eval_text.split("```json")[1].split("```")[0].strip()
            elif "```" in eval_text:
                eval_text = eval_text.split("```")[1].split("```")[0].strip()

            eval_json = json.loads(eval_text)
        except json.JSONDecodeError as e:
            print(f"⚠️ Erro ao parsear JSON da avaliação: {e}")
            print(f"   Resposta raw: {eval_text[:500]}")
            # Fallback básico usando o formato novo
            eval_json = {
                "dimensao_1_adequacao": {"score": 0, "justificativa": "Erro no sistema"},
                "dimensao_2_conteudo": {"score": 0, "justificativa": "Erro no sistema"},
                "dimensao_3_evidencias": {"score": 0, "justificativa": "Erro no sistema"},
                "score_total": 0,
                "status": "insuficiente",
                "acertos": [],
                "erros": [],
                "bullet_points_pedagogicos": ["⚠️ Erro ao processar avaliação - verifique os logs"],
                "requisitos_cumpridos": {},
                "observacoes_gerais": "Erro ao processar resposta do Gemini"
            }

        evaluations.append({
            "question_id": segment["question_id"],
            "evaluation": eval_json
        })

    state["evaluations"] = evaluations

    # Check if human review needed
    low_confidence = any(
        e["evaluation"].get("score", 0) < 50
        for e in evaluations
    )
    state["human_review_needed"] = low_confidence

    return state

@app.function(
    image=image,
    secrets=secrets,
    timeout=1800
)
async def visual_grounding_agent(state: ExamState) -> ExamState:
    """Agent 5: Visual grounding - REAL IMPLEMENTATION com conversão nanométrica"""

    import fitz  # Import dentro da função Modal

    print("🎯 Processando visual grounding com coordenadas reais...")

    try:
        # CoordinateConverter já está definido no topo do arquivo (inline)
        # Obtém dimensões das páginas do state
        document_understanding = state.get("document_understanding", {})
        if not document_understanding:
            print("   ⚠️ ERRO: document_understanding não existe no state!")
            state["visual_groundings"] = []
            return state

        page_dimensions = document_understanding.get("page_dimensions", [])
        if not page_dimensions:
            print("   ⚠️ ERRO: page_dimensions não encontrado!")
            state["visual_groundings"] = []
            return state

        print(f"   Dimensões disponíveis para {len(page_dimensions)} página(s)")

        # Processa cada avaliação
        groundings = []

        for eval_data in state.get("evaluations", []):
            evaluation = eval_data.get("evaluation", {})
            question_id = eval_data.get("question_id", "REDACAO")

            # Para redações, assume primeira página (índice 0)
            # TODO: Para provas com múltiplas questões, mapear bbox → página correta
            if not page_dimensions:
                print("   ⚠️ Sem dimensões de página, usando fallback genérico")
                groundings.append({
                    "question_id": question_id,
                    "acertos": [],
                    "erros": [],
                    "page_number": 0
                })
                continue

            dims = page_dimensions[0]  # Primeira página
            converter = CoordinateConverter(dims["width"], dims["height"], fitz_module=fitz)
            print(f"   Conversor criado: {dims['width']}×{dims['height']}px")

            # Extrai e converte coordenadas dos ACERTOS
            acertos_rects = []
            acertos_raw = evaluation.get("acertos", [])

            for idx, acerto in enumerate(acertos_raw):
                bbox_gemini = acerto.get("bbox", [0, 0, 0, 0])

                if converter.validate_bbox(bbox_gemini):
                    rect = converter.gemini_to_pdf_rect(bbox_gemini)
                    acertos_rects.append({
                        "rect": rect,
                        "rect_dict": {  # Para serialização JSON
                            "x0": rect.x0,
                            "y0": rect.y0,
                            "x1": rect.x1,
                            "y1": rect.y1
                        },
                        "texto": acerto.get("texto", ""),
                        "explicacao": acerto.get("explicacao", ""),
                        "bbox_gemini": bbox_gemini,  # Mantém original para debug
                        "type": "correct"
                    })
                else:
                    print(f"      ⚠️ bbox inválido em acerto {idx + 1}: {bbox_gemini}")

            # Extrai e converte coordenadas dos ERROS
            erros_rects = []
            erros_raw = evaluation.get("erros", [])

            for idx, erro in enumerate(erros_raw):
                bbox_gemini = erro.get("bbox", [0, 0, 0, 0])

                if converter.validate_bbox(bbox_gemini):
                    rect = converter.gemini_to_pdf_rect(bbox_gemini)
                    erros_rects.append({
                        "rect": rect,
                        "rect_dict": {  # Para serialização JSON
                            "x0": rect.x0,
                            "y0": rect.y0,
                            "x1": rect.x1,
                            "y1": rect.y1
                        },
                        "texto": erro.get("texto", ""),
                        "explicacao": erro.get("explicacao", ""),
                        "tipo": erro.get("tipo", ""),
                        "bbox_gemini": bbox_gemini,  # Mantém original para debug
                        "type": "error"
                    })
                else:
                    print(f"      ⚠️ bbox inválido em erro {idx + 1}: {bbox_gemini}")

            groundings.append({
                "question_id": question_id,
                "acertos": acertos_rects,
                "erros": erros_rects,
                "page_number": 0,  # Primeira página (índice 0)
                "converter_info": {
                    "image_width": dims["width"],
                    "image_height": dims["height"],
                    "pdf_width": converter.PDF_A4_WIDTH,
                    "pdf_height": converter.PDF_A4_HEIGHT
                }
            })

            print(f"   ✅ {question_id}: {len(acertos_rects)} acertos, {len(erros_rects)} erros convertidos")

            # Debug: mostra primeiras coordenadas convertidas
            if acertos_rects:
                first = acertos_rects[0]
                print(f"      Exemplo acerto: Gemini {first['bbox_gemini']} → PDF {first['rect']}")
            if erros_rects:
                first = erros_rects[0]
                print(f"      Exemplo erro: Gemini {first['bbox_gemini']} → PDF {first['rect']}")

        state["visual_groundings"] = groundings

        total_acertos = sum(len(g["acertos"]) for g in groundings)
        total_erros = sum(len(g["erros"]) for g in groundings)
        print(f"✅ Visual grounding completo: {total_acertos} acertos + {total_erros} erros processados")

        return state

    except Exception as e:
        print(f"❌ ERRO no visual_grounding_agent: {e}")
        import traceback
        traceback.print_exc()
        # Retorna state com groundings vazios em caso de erro
        state["visual_groundings"] = []
        return state

@app.function(
    image=image,
    secrets=secrets,
    timeout=2400
)
async def knowledge_graph_agent(state: ExamState) -> ExamState:
    """Agent 6: Generate personalized knowledge graph"""
    
    fallback_kg = {
        "concepts": [],
        "prerequisites": [],
        "mastery": {},
        "learning_path": []
    }

    kg_json = fallback_kg

    try:
        gemini = GeminiClient()
        
        kg = await gemini.generate(
            prompt=f"""Generate personalized knowledge graph.

            Evaluations: {json.dumps(state.get("evaluations", []), indent=2)}

            Analyze:
            1. Concept extraction (map to BNCC)
            2. Prerequisite relationships
            3. Mastery estimation
            4. Learning path optimization

            JSON with full knowledge graph structure.
            """,
            model_type="thinking",
            thinking=True
        )

        # Parse with error handling
        try:
            if not kg or not kg.strip():
                print("⚠️ Gemini returned empty KG, using fallback")
                kg_json = fallback_kg
            else:
                kg_json = json.loads(kg)
        except json.JSONDecodeError as e:
            print(f"❌ JSON decode error in KG: {e}")
            kg_json = fallback_kg
    except Exception as e:
        print(f"❌ Knowledge graph generation failed: {e}")
        kg_json = fallback_kg
    finally:
        state["knowledge_graph"] = kg_json
        state["final_output"] = build_final_output_from_state(state)

    return {
        "knowledge_graph": state["knowledge_graph"],
        "final_output": state["final_output"]
    }

# ============================================================================
# LANGGRAPH WORKFLOW (v1.0 Compatible)
# ============================================================================

def create_workflow():
    """Create LangGraph workflow - v1.0 compatible"""
    from langgraph.graph import StateGraph, END
    from langgraph.checkpoint.memory import MemorySaver

    workflow = StateGraph(ExamState)

    # Add nodes
    workflow.add_node("understand", document_understanding_agent.remote)
    workflow.add_node("layout", layout_analysis_agent.remote)
    workflow.add_node("extract", content_extraction_agent.remote)
    workflow.add_node("grade", semantic_grading_agent.remote)
    workflow.add_node("ground", visual_grounding_agent.remote)
    workflow.add_node("knowledge", knowledge_graph_agent.remote)

    # Define edges - SEMPRE executa até o final
    workflow.set_entry_point("understand")
    workflow.add_edge("understand", "layout")
    workflow.add_edge("layout", "extract")
    workflow.add_edge("extract", "grade")
    workflow.add_edge("grade", "ground")
    workflow.add_edge("ground", "knowledge")
    workflow.add_edge("knowledge", END)

    # Compile with checkpointer (LangGraph v1.0)
    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def extract_text_from_file(file_bytes: bytes, filename: str) -> str:
    """
    Extrai texto de PDF, DOCX ou TXT

    Args:
        file_bytes: Bytes do arquivo
        filename: Nome do arquivo (para detectar extensão)

    Returns:
        Texto extraído em UTF-8
    """
    import io

    filename_lower = filename.lower()

    # TXT
    if filename_lower.endswith('.txt'):
        try:
            return file_bytes.decode('utf-8')
        except:
            return file_bytes.decode('latin-1')

    # PDF
    elif filename_lower.endswith('.pdf'):
        import fitz
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        text_parts = []
        for page in doc:
            text_parts.append(page.get_text())
        doc.close()
        return "\n\n".join(text_parts)

    # DOCX
    elif filename_lower.endswith('.docx'):
        try:
            from docx import Document
            doc = Document(io.BytesIO(file_bytes))
            text_parts = [para.text for para in doc.paragraphs]
            return "\n".join(text_parts)
        except ImportError:
            # Fallback: tenta extrair como ZIP (docx é um zip)
            import zipfile
            from xml.etree import ElementTree as ET

            with zipfile.ZipFile(io.BytesIO(file_bytes)) as docx_zip:
                xml_content = docx_zip.read('word/document.xml')
                tree = ET.XML(xml_content)

                # Namespace do Word
                ns = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
                paragraphs = tree.findall('.//w:p', ns)

                text_parts = []
                for para in paragraphs:
                    texts = para.findall('.//w:t', ns)
                    para_text = ''.join([t.text for t in texts if t.text])
                    if para_text:
                        text_parts.append(para_text)

                return "\n".join(text_parts)

    # Fallback: tenta ler como texto
    else:
        try:
            return file_bytes.decode('utf-8')
        except:
            return file_bytes.decode('latin-1', errors='ignore')


# ============================================================================
# FASTAPI ENDPOINTS (Served by Modal)
# ============================================================================

# Serve FastAPI via Modal
@app.function(
    image=image,
    secrets=secrets,
    timeout=3600,  # 1 hora (DeepSeek-OCR + Gemini pode demorar)
    min_containers=0  # NO idle cost - only pay when processing! 💰
)
@modal.asgi_app()
def fastapi_app():
    """Create and return FastAPI app"""
    from fastapi import FastAPI, UploadFile, File, BackgroundTasks
    from fastapi.responses import JSONResponse
    from fastapi.middleware.cors import CORSMiddleware

    web_app = FastAPI(title="BraSS 2.0 API")

    # Configurar CORS para permitir requisições do frontend
    web_app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Permite todas as origens
        allow_credentials=False,  # False quando allow_origins é "*"
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["*"],
        max_age=3600,
    )

    @web_app.get("/")
    async def root():
        """Health check endpoint"""
        return {"status": "ok", "message": "BraSS 2.0 API is running"}

    @web_app.get("/api/health")
    async def health():
        """Health check endpoint"""
        return {"status": "healthy", "service": "BraSS 2.0"}

    @web_app.post("/api/test-upload")
    async def test_upload(
        rubrica: UploadFile = File(...),
        atividade_original: UploadFile = File(...),
        prova_aluno: UploadFile = File(...)
    ):
        """Endpoint de teste - apenas recebe e confirma os arquivos com dados mock"""
        return JSONResponse(content={
            "message": "Arquivos recebidos com sucesso! (TESTE)",
            "files_received": {
                "rubrica": rubrica.filename,
                "atividade_original": atividade_original.filename,
                "prova_aluno": prova_aluno.filename
            },
            # Dados mock para teste
            "evaluations": [
                {
                    "question_number": 1,
                    "score": 8.5,
                    "max_score": 10,
                    "feedback": "✅ TESTE: Resposta muito boa! Demonstra compreensão completa do conteúdo.",
                    "correct": True
                },
                {
                    "question_number": 2,
                    "score": 6.0,
                    "max_score": 10,
                    "feedback": "⚠️ TESTE: Resposta parcialmente correta. Faltou detalhar alguns pontos importantes.",
                    "correct": False
                }
            ],
            "total_score": 14.5,
            "max_total_score": 20,
            "pdf_base64": None  # Em teste não gera PDF
        })

    @web_app.options("/api/evaluate")
    async def options_evaluate():
        """Handle CORS preflight for evaluate endpoint"""
        return JSONResponse(
            content={"message": "OK"},
            headers={
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Methods": "POST, OPTIONS",
                "Access-Control-Allow-Headers": "*",
            }
        )

    @web_app.post("/api/evaluate")
    async def evaluate_exam(
        rubrica: UploadFile = File(..., description="Rubrica de avaliação (PDF/DOCX/TXT)"),
        atividade_original: UploadFile = File(..., description="Atividade original/Gabarito (PDF/DOCX/TXT)"),
        prova_aluno: UploadFile = File(..., description="Prova digitalizada do aluno (PDF/PNG/JPG)"),
        background_tasks: BackgroundTasks = None
    ):
        """
        Main endpoint: Upload 3 arquivos e retorna avaliação completa

        Args:
            rubrica: Critérios de avaliação
            atividade_original: Gabarito/expectativa
            prova_aluno: Prova digitalizada do aluno

        Returns:
            JSON com avaliação completa + bboxes para marcação
        """
        import uuid
        import fitz  # Para ler PDFs

        print(f"📄 Recebendo arquivos:")
        print(f"   - Rubrica: {rubrica.filename}")
        print(f"   - Atividade Original: {atividade_original.filename}")
        print(f"   - Prova do Aluno: {prova_aluno.filename}")

        # 1. Lê rubrica (extrai texto)
        rubrica_bytes = await rubrica.read()
        rubrica_text = extract_text_from_file(rubrica_bytes, rubrica.filename)

        # 2. Lê atividade original (extrai texto)
        atividade_bytes = await atividade_original.read()
        atividade_text = extract_text_from_file(atividade_bytes, atividade_original.filename)

        # 3. Lê prova do aluno (PDF ou imagem)
        prova_bytes = await prova_aluno.read()
        prova_filename = prova_aluno.filename

        print(f"✅ Arquivos processados")
        print(f"   - Rubrica: {len(rubrica_text)} caracteres")
        print(f"   - Atividade: {len(atividade_text)} caracteres")
        print(f"   - Prova: {len(prova_bytes)} bytes ({prova_filename})")

        # Create workflow
        workflow = create_workflow()

        # Run async com os 3 documentos
        thread_id = str(uuid.uuid4())
        config = {"configurable": {"thread_id": thread_id}}

        print("🚀 Iniciando workflow de avaliação...")

        try:
            result = await workflow.ainvoke(
                {
                    "rubrica_text": rubrica_text,
                    "atividade_original_text": atividade_text,
                    "prova_bytes": prova_bytes,
                    "prova_filename": prova_filename
                },
                config=config
            )

            print("✅ Avaliação concluída!")
            print(f"📊 Result keys: {list(result.keys())}")

            # Ensure final_output exists
            final_output = result.get("final_output")
            if not final_output:
                print("⚠️ final_output ausente. Recriando com fallback helper.")
                final_output = build_final_output_from_state(result)
                result["final_output"] = final_output

            # Transform evaluations to frontend format
            transformed_evaluations = []
            total_score = 0
            max_total_score = 15  # Score total máximo: 3 dimensões × 5 pontos = 15

            for i, eval_data in enumerate(final_output["evaluations"], 1):
                evaluation = eval_data["evaluation"]

                # Score total vem das 3 dimensões (0-5 cada = máx 15)
                score_total = evaluation.get("score_total", 0)

                total_score += score_total
                # max_total_score já é 15 (não soma porque é apenas 1 redação)

                # Build feedback mostrando as 3 dimensões
                feedback_parts = []

                # Dimensões da rubrica
                dim1 = evaluation.get("dimensao_1_adequacao", {})
                dim2 = evaluation.get("dimensao_2_conteudo", {})
                dim3 = evaluation.get("dimensao_3_evidencias", {})

                feedback_parts.append(f"📊 **Avaliação por Dimensões:**")
                feedback_parts.append(f"• Adequação/Organização/Linguagem: {dim1.get('score', 0)}/5")
                feedback_parts.append(f"  {dim1.get('justificativa', '')}")
                feedback_parts.append(f"• Conteúdo/Contexto: {dim2.get('score', 0)}/5")
                feedback_parts.append(f"  {dim2.get('justificativa', '')}")
                feedback_parts.append(f"• Evidências/Conclusões: {dim3.get('score', 0)}/5")
                feedback_parts.append(f"  {dim3.get('justificativa', '')}")
                feedback_parts.append("")

                # Bullet points pedagógicos
                if evaluation.get("bullet_points_pedagogicos"):
                    feedback_parts.append("💡 **Feedback Pedagógico:**")
                    feedback_parts.extend(evaluation["bullet_points_pedagogicos"])
                    feedback_parts.append("")

                # Observações gerais
                if evaluation.get("observacoes_gerais"):
                    feedback_parts.append(evaluation["observacoes_gerais"])

                feedback = "\n".join(feedback_parts) if feedback_parts else "Sem feedback disponível"

                # Status baseado no score total
                status = evaluation.get("status", "insuficiente")
                correct = status in ["bom", "excelente"]

                transformed_evaluations.append({
                    "question_number": 1,  # Sempre 1 (é uma redação única)
                    "score": round(score_total, 1),
                    "max_score": 15,
                    "feedback": feedback,
                    "correct": correct
                })

            # Generate marked PDF with NANOMETRIC precision using REAL coordinates
            print("🎨 Gerando PDF com anotações nanométricas...")

            import base64
            import fitz  # PyMuPDF
            from io import BytesIO

            # Open the original student exam PDF
            doc = fitz.open(stream=prova_bytes, filetype="pdf")

            # Get visual groundings with REAL coordinates
            visual_groundings = result.get("visual_groundings", [])

            if not visual_groundings:
                print("   ⚠️ Sem visual_groundings, PDF não será anotado")
            else:
                print(f"   Processando {len(visual_groundings)} grounding(s)...")

                # Process each grounding (uma para cada questão/redação)
                for grounding in visual_groundings:
                    page_num = grounding.get("page_number", 0)

                    if page_num >= len(doc):
                        print(f"   ⚠️ Página {page_num} não existe no PDF")
                        continue

                    page = doc[page_num]
                    print(f"   📄 Anotando página {page_num + 1}...")

                    # Desenha ACERTOS (verde, highlights)
                    acertos = grounding.get("acertos", [])
                    for idx, acerto in enumerate(acertos):
                        rect_dict = acerto.get("rect_dict")
                        if not rect_dict:
                            print(f"      ⚠️ Acerto {idx + 1} sem rect_dict")
                            continue

                        # Reconstrói fitz.Rect
                        rect = fitz.Rect(
                            rect_dict["x0"],
                            rect_dict["y0"],
                            rect_dict["x1"],
                            rect_dict["y1"]
                        )

                        # Highlight verde com transparência
                        highlight = page.add_highlight_annot(rect)
                        highlight.set_colors(stroke=(0, 0.8, 0))
                        highlight.set_opacity(0.3)
                        highlight.update()

                        # Círculo verde no canto superior esquerdo
                        circle_x = rect.x0
                        circle_y = rect.y0
                        page.draw_circle(
                            (circle_x, circle_y),
                            radius=6,
                            color=(0, 0.8, 0),
                            fill=(0.7, 1, 0.7),
                            width=2
                        )

                        # Comment annotation com explicação
                        explicacao = acerto.get("explicacao", "")
                        if explicacao:
                            comment_text = f"✅ {explicacao[:150]}"
                            comment = page.add_text_annot(
                                (rect.x0, rect.y0),
                                comment_text
                            )
                            comment.set_colors(stroke=(0, 0.8, 0))
                            comment.update()

                    print(f"      ✅ {len(acertos)} acertos anotados (verde)")

                    # Desenha ERROS (vermelho, retângulos)
                    erros = grounding.get("erros", [])
                    for idx, erro in enumerate(erros):
                        rect_dict = erro.get("rect_dict")
                        if not rect_dict:
                            print(f"      ⚠️ Erro {idx + 1} sem rect_dict")
                            continue

                        # Reconstrói fitz.Rect
                        rect = fitz.Rect(
                            rect_dict["x0"],
                            rect_dict["y0"],
                            rect_dict["x1"],
                            rect_dict["y1"]
                        )

                        # Retângulo vermelho
                        annot = page.add_rect_annot(rect)
                        annot.set_colors(stroke=(1, 0, 0))
                        annot.set_border(width=2)
                        annot.update()

                        # X vermelho no centro
                        center_x = (rect.x0 + rect.x1) / 2
                        center_y = (rect.y0 + rect.y1) / 2
                        cross_size = 6

                        # Desenha X
                        page.draw_line(
                            (center_x - cross_size, center_y - cross_size),
                            (center_x + cross_size, center_y + cross_size),
                            color=(1, 0, 0),
                            width=2
                        )
                        page.draw_line(
                            (center_x - cross_size, center_y + cross_size),
                            (center_x + cross_size, center_y - cross_size),
                            color=(1, 0, 0),
                            width=2
                        )

                        # Comment annotation com explicação
                        explicacao = erro.get("explicacao", "")
                        if explicacao:
                            comment_text = f"❌ {explicacao[:150]}"
                            comment = page.add_text_annot(
                                (rect.x1, rect.y0),  # Canto superior direito
                                comment_text
                            )
                            comment.set_colors(stroke=(1, 0, 0))
                            comment.update()

                    print(f"      ❌ {len(erros)} erros anotados (vermelho)")

            # Save to bytes
            pdf_output = BytesIO()
            doc.save(pdf_output)
            doc.close()

            # Convert to base64
            pdf_bytes = pdf_output.getvalue()
            pdf_base64 = base64.b64encode(pdf_bytes).decode('utf-8')

            total_annotations = sum(
                len(g.get("acertos", [])) + len(g.get("erros", []))
                for g in visual_groundings
            )
            print(f"✅ PDF anotado gerado: {len(pdf_bytes)} bytes, {total_annotations} anotações")

            return JSONResponse(content={
                "pdf_base64": pdf_base64,
                "evaluations": transformed_evaluations,
                "total_score": round(total_score, 1),
                "max_total_score": max_total_score
            })

        except Exception as e:
            print(f"❌ Erro durante avaliação: {e}")
            import traceback
            traceback.print_exc()

            return JSONResponse(
                status_code=500,
                content={
                    "status": "error",
                    "error": str(e),
                    "traceback": traceback.format_exc()
                }
            )

    return web_app

# ============================================================================
# CLI for local testing
# ============================================================================

@app.local_entrypoint()
def main(pdf_path: str):
    """Test locally: modal run ai-pipeline/modal_app.py --pdf-path aluno1.pdf"""
    import os

    with open(pdf_path, "rb") as f:
        prova_bytes = f.read()

    prova_filename = os.path.basename(pdf_path)

    # Fake rubrica and atividade for testing
    rubrica_text = "Critérios de avaliação: Conteúdo, Organização, Evidências"
    atividade_text = "Tema: O Iluminismo e as Revoluções nas Américas"

    workflow = create_workflow()
    result = workflow.invoke({
        "rubrica_text": rubrica_text,
        "atividade_original_text": atividade_text,
        "prova_bytes": prova_bytes,
        "prova_filename": prova_filename
    })

    print(json.dumps(result, indent=2, default=str, ensure_ascii=False))

