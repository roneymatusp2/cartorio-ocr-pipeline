"""
BraSS 2.0 - Brazilian Studies Smart System

SISTEMA ULTRA-SIMPLIFICADO usando SOMENTE Gemini 3.5 Flash

- Leitura perfeita com Gemini Vision
- Avaliação minuciosa em Português Brasileiro
- SEM anotações visuais (conforme pedido pela chefe)
- Foco total na PERFEIÇÃO da leitura e avaliação
"""

import modal
from typing import List, Dict, Any
import json
import base64
from io import BytesIO

# ============================================================================
# MODAL SETUP - Minimalista
# ============================================================================

app = modal.App("brass-gemini-only")

# Imagem super leve - só precisa de Gemini API
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("poppler-utils")  # Para converter PDF para imagem
    .pip_install(
        "google-generativeai>=0.8.3",
        "Pillow>=10.4.0",
        "PyMuPDF>=1.23.8",
        "python-docx>=1.1.0",
        "fastapi[standard]>=0.108.0",
        "pydantic>=2.9.0"
    )
)

secrets = [modal.Secret.from_name("GOOGLE_API_1")]  # NEW MODAL ACCOUNT 💰

# ============================================================================
# UTILITÁRIOS
# ============================================================================

def extract_text_from_file(file_bytes: bytes, filename: str) -> str:
    """Extrai texto de PDF, DOCX ou TXT"""
    import fitz  # PyMuPDF
    from docx import Document

    if filename.lower().endswith('.pdf'):
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        text = "\n\n".join([page.get_text() for page in doc])
        doc.close()
        return text

    elif filename.lower().endswith('.docx'):
        doc = Document(BytesIO(file_bytes))
        return "\n\n".join([para.text for para in doc.paragraphs])

    else:  # TXT
        return file_bytes.decode('utf-8')

def pdf_to_images(pdf_bytes: bytes) -> List[bytes]:
    """Converte PDF para imagens PNG (uma por página)"""
    import fitz
    from PIL import Image

    images = []
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")

    for page_num in range(len(doc)):
        page = doc[page_num]
        # Renderiza em alta resolução para OCR perfeito
        pix = page.get_pixmap(matrix=fitz.Matrix(300/72, 300/72))

        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        img_bytes = BytesIO()
        img.save(img_bytes, format='PNG', optimize=True, quality=95)
        images.append(img_bytes.getvalue())

    doc.close()
    return images

# ============================================================================
# GEMINI GRADER - Classe Única que faz TUDO
# ============================================================================

@app.cls(
    image=image,
    secrets=secrets,
    timeout=600,  # 10 minutos para processar tudo com calma
    cpu=2.0,
    memory=4096,
    min_containers=0,
    max_containers=10
)
class GeminiGrader:
    """
    Sistema completo de avaliação usando SOMENTE Gemini 3.5 Flash

    Faz:
    1. Leitura PERFEITA do texto da prova do aluno
    2. Avaliação MINUCIOSA comparando com rubrica e gabarito
    3. Feedback detalhado em Português Brasileiro
    """

    @modal.enter()
    def setup(self):
        """Inicializa Gemini API"""
        import google.generativeai as genai
        import os

        print("🚀 Inicializando Gemini 3.5 Flash...")

        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY não encontrada!")

        genai.configure(api_key=api_key)

        # Modelo único para tudo
        self.model = genai.GenerativeModel(
            model_name="gemini-3.5-flash",
            generation_config={
                "temperature": 0.1,  # Bem determinístico para avaliação
                "top_p": 0.95,
                "top_k": 40,
                "max_output_tokens": 8192,
            }
        )

        print("✅ Gemini pronto!")

    @modal.method()
    def extract_student_text(self, prova_bytes: bytes, filename: str) -> Dict[str, Any]:
        """
        PASSO 1: Extrai TODO o texto da prova do aluno com PERFEIÇÃO

        Usa Gemini Vision para ler a prova escaneada com máxima precisão
        """
        from PIL import Image

        print("📖 Iniciando leitura COMPLETA da prova do aluno...")

        # Se for PDF, converte para imagens
        if filename.lower().endswith('.pdf'):
            images = pdf_to_images(prova_bytes)
        else:
            # É uma imagem direta
            images = [prova_bytes]

        all_text = []

        for i, img_bytes in enumerate(images, 1):
            print(f"   📄 Lendo página {i}/{len(images)}...")

            img = Image.open(BytesIO(img_bytes))

            prompt = """
INSTRUÇÕES PARA LEITURA PERFEITA:

Você é um sistema de OCR de MÁXIMA PRECISÃO especializado em Português Brasileiro.

TAREFA:
- Leia TODO o texto manuscrito ou impresso nesta imagem
- Seja EXTREMAMENTE minucioso e preciso
- Preserve EXATAMENTE a estrutura: títulos, numerações, parágrafos
- Capture TODOS os acentos: á, é, í, ó, ú, â, ê, ô, ã, õ, ç
- Identifique claramente cada questão e sua resposta

FORMATO DE SAÍDA:
```
Questão [número]: [enunciado se visível]
Resposta do aluno:
[texto completo da resposta, preservando quebras de linha e estrutura]

---
[repita para cada questão encontrada]
```

IMPORTANTE:
- NÃO interprete ou avalie - apenas TRANSCREVA
- Se algo não estiver legível, marque: [ilegível]
- Se houver rabiscos ou correções, inclua: [texto riscado/corrigido]
- Mantenha a numeração EXATA das questões
"""

            response = self.model.generate_content([prompt, img])
            page_text = response.text

            all_text.append(f"=== PÁGINA {i} ===\n\n{page_text}")
            print(f"   ✅ Página {i} lida ({len(page_text)} caracteres)")

        full_text = "\n\n".join(all_text)

        print(f"✅ Leitura completa: {len(full_text)} caracteres totais")

        return {
            "full_text": full_text,
            "num_pages": len(images),
            "total_chars": len(full_text)
        }

    @modal.method()
    def grade_exam(
        self,
        rubrica_text: str,
        gabarito_text: str,
        student_text: str
    ) -> Dict[str, Any]:
        """
        PASSO 2: Avalia a prova com MÁXIMA MINUCIOSIDADE

        Compara resposta do aluno com gabarito usando critérios da rubrica
        """

        print("📊 Iniciando avaliação MINUCIOSA...")

        prompt = f"""
SISTEMA DE AVALIAÇÃO MINUCIOSA - Português Brasileiro

Você é um professor EXTREMAMENTE criterioso avaliando uma prova de Ciências Humanas.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📋 RUBRICA DE AVALIAÇÃO:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

{rubrica_text}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📝 GABARITO / EXPECTATIVA:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

{gabarito_text}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
✍️ RESPOSTAS DO ALUNO:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

{student_text}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🎯 SUA TAREFA:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Para CADA questão encontrada nas respostas do aluno:

1. IDENTIFIQUE a questão (número e enunciado)
2. COMPARE a resposta do aluno com o gabarito
3. ANALISE com base nos critérios da rubrica
4. CONSIDERE equivalências semânticas:
   - "cinco" = "5" = "5,0"
   - Sinônimos e paráfrases válidas
   - Erros ortográficos LEVES (aceitar se não mudarem sentido)
   - Acentuação: avaliar conforme rubrica (pode ser critério ou não)
5. ATRIBUA pontuação exata conforme rubrica
6. DÊ feedback DETALHADO e PEDAGÓGICO em português brasileiro

FORMATO DE SAÍDA (JSON):
```json
{{
  "evaluations": [
    {{
      "question_number": "1",
      "question_text": "[enunciado ou identificação da questão]",
      "student_answer": "[resposta completa do aluno]",
      "expected_answer": "[resposta esperada do gabarito]",
      "is_correct": true/false,
      "score": 0.0,
      "max_score": 0.0,
      "detailed_feedback": "[feedback pedagógico MINUCIOSO em português]",
      "criteria_analysis": {{
        "conceitos_corretos": ["lista de conceitos que o aluno acertou"],
        "conceitos_incorretos": ["lista de conceitos errados ou ausentes"],
        "pontos_positivos": ["o que o aluno fez bem"],
        "pontos_a_melhorar": ["o que pode melhorar"]
      }}
    }}
  ],
  "total_score": 0.0,
  "max_total_score": 0.0,
  "overall_feedback": "[avaliação geral do desempenho do aluno]",
  "strengths": ["pontos fortes gerais"],
  "improvements": ["áreas para desenvolvimento"]
}}
```

IMPORTANTE:
- Seja JUSTO mas RIGOROSO conforme a rubrica
- Valorize respostas corretas mesmo com erros menores de forma
- Dê feedback CONSTRUTIVO, não apenas "certo" ou "errado"
- Use linguagem pedagógica e encorajadora
- Forneça EXEMPLOS de como melhorar quando aplicável
"""

        response = self.model.generate_content(prompt)
        response_text = response.text

        # Extrai JSON da resposta
        import re
        json_match = re.search(r'```json\s*(.*?)\s*```', response_text, re.DOTALL)
        if json_match:
            result = json.loads(json_match.group(1))
        else:
            # Tenta parsear diretamente
            result = json.loads(response_text)

        print(f"✅ Avaliação concluída: {result['total_score']}/{result['max_total_score']}")

        return result

# ============================================================================
# API FASTAPI - Endpoint único super simples
# ============================================================================

@app.function(
    image=image,
    secrets=secrets,
    timeout=900,  # 15 minutos max
    cpu=1.0,
    memory=2048
)
@modal.asgi_app()
def fastapi_app():
    from fastapi import FastAPI, UploadFile, File, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    import asyncio

    web_app = FastAPI(
        title="BraSS Gemini Only API",
        description="Avaliação automática usando SOMENTE Gemini 3.5 Flash",
        version="2.0"
    )

    # CORS
    web_app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @web_app.post("/api/evaluate")
    async def evaluate_exam(
        rubrica: UploadFile = File(..., description="Rubrica de avaliação (PDF/DOCX/TXT)"),
        atividade_original: UploadFile = File(..., description="Gabarito/Expectativa (PDF/DOCX/TXT)"),
        prova_aluno: UploadFile = File(..., description="Prova do aluno (PDF/PNG/JPG)")
    ):
        """
        Endpoint único que faz TUDO:
        1. Lê os 3 arquivos
        2. Extrai texto da prova com Gemini Vision
        3. Avalia com Gemini comparando com rubrica e gabarito
        4. Retorna resultado completo
        """

        try:
            print("\n" + "="*60)
            print("🎓 NOVA AVALIAÇÃO INICIADA")
            print("="*60)

            # 1. Lê os arquivos
            rubrica_bytes = await rubrica.read()
            atividade_bytes = await atividade_original.read()
            prova_bytes = await prova_aluno.read()

            print(f"✅ Arquivos recebidos:")
            print(f"   - Rubrica: {rubrica.filename} ({len(rubrica_bytes)} bytes)")
            print(f"   - Gabarito: {atividade_original.filename} ({len(atividade_bytes)} bytes)")
            print(f"   - Prova: {prova_aluno.filename} ({len(prova_bytes)} bytes)")

            # 2. Extrai texto da rubrica e gabarito
            print("\n📋 Extraindo texto da rubrica e gabarito...")
            rubrica_text = extract_text_from_file(rubrica_bytes, rubrica.filename)
            gabarito_text = extract_text_from_file(atividade_bytes, atividade_original.filename)

            print(f"   ✅ Rubrica: {len(rubrica_text)} caracteres")
            print(f"   ✅ Gabarito: {len(gabarito_text)} caracteres")

            # 3. Instancia o grader
            grader = GeminiGrader()

            # 4. Extrai texto da prova do aluno com Gemini Vision (OCR PERFEITO)
            print("\n📖 Leitura da prova com Gemini Vision...")
            extraction_result = grader.extract_student_text.remote(
                prova_bytes,
                prova_aluno.filename
            )

            student_text = extraction_result["full_text"]
            print(f"   ✅ Texto extraído: {extraction_result['total_chars']} caracteres")

            # 5. Avalia com Gemini
            print("\n📊 Avaliação com Gemini...")
            evaluation_result = grader.grade_exam.remote(
                rubrica_text=rubrica_text,
                gabarito_text=gabarito_text,
                student_text=student_text
            )

            # 6. Retorna resultado
            print("\n✅ AVALIAÇÃO CONCLUÍDA COM SUCESSO!")
            print(f"   Nota: {evaluation_result['total_score']}/{evaluation_result['max_total_score']}")
            print("="*60 + "\n")

            return {
                "success": True,
                "extraction": {
                    "num_pages": extraction_result["num_pages"],
                    "total_chars": extraction_result["total_chars"],
                    "student_text": student_text[:500] + "..." if len(student_text) > 500 else student_text
                },
                "evaluation": evaluation_result,
                "metadata": {
                    "rubrica_filename": rubrica.filename,
                    "gabarito_filename": atividade_original.filename,
                    "prova_filename": prova_aluno.filename
                }
            }

        except Exception as e:
            print(f"\n❌ ERRO: {str(e)}")
            import traceback
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=str(e))

    @web_app.get("/")
    async def root():
        return {
            "service": "BraSS Gemini Only API",
            "version": "2.0",
            "status": "ready",
            "model": "gemini-3.5-flash",
            "features": [
                "OCR perfeito com Gemini Vision",
                "Avaliação minuciosa em Português Brasileiro",
                "Feedback pedagógico detalhado",
                "Análise de equivalências semânticas"
            ]
        }

    @web_app.get("/health")
    async def health():
        return {"status": "healthy"}

    return web_app
