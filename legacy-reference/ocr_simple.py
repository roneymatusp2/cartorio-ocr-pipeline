"""
Modal app SIMPLES - só para testar OCR
"""

import modal
import os

app = modal.App("brass-ocr-test")

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "google-generativeai>=0.8.3",
    "Pillow>=10.4.0",
    "PyMuPDF>=1.23.8"
)

secrets = [modal.Secret.from_name("gemini-api-key")]

@app.function(
    image=image,
    secrets=secrets,
    timeout=300
)
def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """Extrai texto de PDF usando Gemini Vision"""
    import google.generativeai as genai
    import fitz
    from PIL import Image
    import io

    print("🔧 Configurando Gemini...")
    genai.configure(api_key=os.environ["GEMINI_API_KEY"])
    model = genai.GenerativeModel("gemini-3.5-flash")

    print("📄 Abrindo PDF...")
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    num_pages = len(doc)
    print(f"   Total de páginas: {num_pages}")

    all_text = []

    for page_num in range(num_pages):
        print(f"\n🔄 Processando página {page_num + 1}/{num_pages}...")

        page = doc[page_num]
        mat = fitz.Matrix(3, 3)  # DPI 900
        pix = page.get_pixmap(matrix=mat, alpha=False)
        image_bytes = pix.tobytes("png")

        print(f"   Imagem: {len(image_bytes):,} bytes")

        img = Image.open(io.BytesIO(image_bytes))

        print(f"   🤖 Enviando para Gemini Vision...")

        prompt = f"""Extraia TODO o texto manuscrito desta imagem (PÁGINA {page_num + 1} de {num_pages}).

INSTRUÇÕES:
- Transcreva EXATAMENTE o que está escrito
- Mantenha parágrafos
- Preserve acentuação (á, é, í, ó, ú, ã, õ, ç)
- Se ilegível: [ILEGÍVEL]
- NÃO interprete, apenas transcreva
- Se for continuação de texto da página anterior, continue normalmente

Retorne APENAS o texto extraído."""

        response = model.generate_content([prompt, img])
        page_text = response.text

        print(f"   ✅ Extraído: {len(page_text)} caracteres")

        all_text.append(page_text)

    doc.close()

    # Junta todas as páginas
    texto = "\n\n".join(all_text)

    print(f"\n✅ TOTAL: {len(texto)} caracteres de {num_pages} página(s)")

    return texto


@app.local_entrypoint()
def main(pdf_path: str):
    """Testa com arquivo local"""
    with open(pdf_path, "rb") as f:
        pdf_bytes = f.read()

    texto = extract_text_from_pdf.remote(pdf_bytes)

    print("=" * 80)
    print("TEXTO EXTRAÍDO:")
    print("=" * 80)
    print(texto)
    print("=" * 80)

    # Salva
    output = "texto_extraido.txt"
    with open(output, "w", encoding="utf-8") as f:
        f.write(texto)

    print(f"\n💾 Salvo em: {output}")
