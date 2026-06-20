"""
Teste APENAS do OCR (sem avaliação) para confirmar 2 páginas
"""

import modal
import os

app = modal.App("test-ocr-only")

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "google-generativeai>=0.8.3",
    "Pillow>=10.4.0",
    "PyMuPDF>=1.23.8"
)

secrets = [modal.Secret.from_name("gemini-api-key")]

@app.function(
    image=image,
    secrets=secrets,
    timeout=600
)
async def extract_all_pages_gemini(pdf_bytes: bytes, pdf_filename: str) -> dict:
    """Extrai texto de TODAS as páginas usando Gemini"""
    import google.generativeai as genai
    import fitz
    import io

    print(f"📄 Processando: {pdf_filename}")

    genai.configure(api_key=os.environ["GEMINI_API_KEY"])
    model = genai.GenerativeModel("gemini-3.5-flash")

    # Converte PDF para imagens
    page_images = []

    if pdf_filename.lower().endswith('.pdf'):
        print("🔄 Abrindo PDF...")
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        num_pages = len(doc)
        print(f"   Total de páginas: {num_pages}")

        for page_num in range(num_pages):
            print(f"   Convertendo página {page_num + 1}/{num_pages}...")
            page = doc[page_num]
            mat = fitz.Matrix(3, 3)  # DPI 900
            pix = page.get_pixmap(matrix=mat, alpha=False)
            image_bytes = pix.tobytes("png")
            page_images.append(image_bytes)

        doc.close()
    else:
        print("📷 Arquivo é imagem única")
        page_images = [pdf_bytes]

    # Extrai texto de TODAS as páginas
    print(f"🤖 Iniciando OCR com Gemini em {len(page_images)} página(s)...")
    all_text_pages = []

    for idx, img_bytes in enumerate(page_images):
        print(f"   OCR página {idx + 1}/{len(page_images)}...")

        from PIL import Image
        img = Image.open(io.BytesIO(img_bytes))

        ocr_prompt = f"""Extraia TODO o texto manuscrito desta imagem (PÁGINA {idx + 1} de {len(page_images)}).

INSTRUÇÕES CRÍTICAS:
- Transcreva EXATAMENTE o que está escrito
- Mantenha parágrafos e quebras de linha
- Preserve acentuação portuguesa (á, é, í, ó, ú, ã, õ, ç)
- Se algo for ilegível: [ILEGÍVEL]
- NÃO interprete, apenas transcreva
- Se for continuação da página anterior, continue normalmente

Retorne APENAS o texto extraído, sem comentários."""

        response = await model.generate_content_async([ocr_prompt, img])
        page_text = response.text

        all_text_pages.append(page_text)
        print(f"      ✅ {len(page_text)} caracteres extraídos")

    # Combina todo o texto
    full_ocr_text = "\n\n===== PÁGINA 2 =====\n\n".join(all_text_pages)
    print(f"✅ OCR completo: {len(full_ocr_text)} caracteres de {len(page_images)} página(s)")

    return {
        "num_pages": len(page_images),
        "total_chars": len(full_ocr_text),
        "text": full_ocr_text
    }


@app.local_entrypoint()
def main(pdf_path: str):
    """Testa OCR com arquivo local"""
    import os

    with open(pdf_path, "rb") as f:
        pdf_bytes = f.read()

    pdf_filename = os.path.basename(pdf_path)

    result = extract_all_pages_gemini.remote(pdf_bytes, pdf_filename)

    print("\n" + "=" * 80)
    print("RESULTADO DO OCR:")
    print("=" * 80)
    print(f"Número de páginas: {result['num_pages']}")
    print(f"Total de caracteres: {result['total_chars']}")
    print()
    print("TEXTO EXTRAÍDO:")
    print("-" * 80)
    print(result['text'])
    print("-" * 80)
