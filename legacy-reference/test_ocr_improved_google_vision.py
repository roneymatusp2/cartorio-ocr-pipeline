"""
Teste com OCR MELHORADO - Mais DPI, pré-processamento
"""
import json
import fitz  # PyMuPDF
from pathlib import Path
from google.cloud import vision
from google.oauth2 import service_account
from PIL import Image, ImageEnhance, ImageFilter
import io

# Configurar credenciais
creds_file = Path(__file__).parent / "form2-476013-21c508133837.json"
credentials = service_account.Credentials.from_service_account_file(str(creds_file))
client = vision.ImageAnnotatorClient(credentials=credentials)

def preprocess_image(img_bytes, enhance=True):
    """Pré-processar imagem para melhor OCR"""
    img = Image.open(io.BytesIO(img_bytes))

    if enhance:
        # Converter para RGB se necessário
        if img.mode != 'RGB':
            img = img.convert('RGB')

        # Aumentar contraste
        enhancer = ImageEnhance.Contrast(img)
        img = enhancer.enhance(1.5)

        # Aumentar nitidez
        img = img.filter(ImageFilter.SHARPEN)

    # Converter de volta para bytes
    output = io.BytesIO()
    img.save(output, format='PNG')
    return output.getvalue()

# Abrir PDF da prova do aluno
pdf_path = Path(__file__).parent.parent / "example" / "Scan_rpg_2025-11-03-15-43-09.pdf"
print(f"📄 Abrindo: {pdf_path}")

doc = fitz.open(pdf_path)
print(f"📊 Total de páginas: {len(doc)}\n")

# Testar diferentes configurações
configs = [
    {"name": "DPI 300 (original)", "dpi": 300, "preprocess": False},
    {"name": "DPI 600", "dpi": 600, "preprocess": False},
    {"name": "DPI 600 + Pré-processamento", "dpi": 600, "preprocess": True},
]

results = {}

for config in configs:
    print("="*80)
    print(f"🧪 TESTANDO: {config['name']}")
    print("="*80)

    page = doc[0]  # Testar apenas primeira página

    # Converter com DPI especificado
    pix = page.get_pixmap(dpi=config['dpi'])
    img_bytes = pix.tobytes("png")

    # Pré-processar se necessário
    if config['preprocess']:
        print("🎨 Aplicando pré-processamento...")
        img_bytes = preprocess_image(img_bytes, enhance=True)

    print(f"🖼️  Tamanho: {len(img_bytes) / 1024 / 1024:.2f} MB")
    print("🔍 Enviando para Google Cloud Vision API...")

    # Usar document_text_detection em vez de text_detection
    # É otimizado para documentos densos
    image = vision.Image(content=img_bytes)
    response = client.document_text_detection(image=image)

    if response.error.message:
        print(f"❌ ERRO: {response.error.message}")
        continue

    # Extrair texto completo
    if response.full_text_annotation:
        full_text = response.full_text_annotation.text

        print(f"✅ OCR CONCLUÍDO!")
        print(f"📏 Caracteres: {len(full_text)}")
        print(f"📝 Palavras: {len(full_text.split())}")

        # Contar erros óbvios
        errors = 0
        if 'рска' in full_text or 'дие' in full_text or '。' in full_text:
            errors += full_text.count('рска') + full_text.count('дие') + full_text.count('。')

        print(f"⚠️  Caracteres estranhos detectados: {errors}")

        results[config['name']] = {
            'text': full_text,
            'length': len(full_text),
            'words': len(full_text.split()),
            'errors': errors
        }

        print(f"\n📝 PRIMEIRAS 300 CARACTERES:")
        print("-" * 80)
        print(full_text[:300])
        print("-" * 80)
    else:
        print("⚠️ Nenhum texto detectado")

    print()

doc.close()

# Comparar resultados
print("\n" + "="*80)
print("📊 COMPARAÇÃO DE RESULTADOS")
print("="*80)

best_config = None
best_score = float('inf')

for name, result in results.items():
    score = result['errors']
    print(f"\n{name}:")
    print(f"  📏 Caracteres: {result['length']}")
    print(f"  📝 Palavras: {result['words']}")
    print(f"  ⚠️  Erros: {result['errors']}")

    if score < best_score:
        best_score = score
        best_config = name

print("\n" + "="*80)
print(f"🏆 MELHOR CONFIGURAÇÃO: {best_config}")
print("="*80)

# Salvar melhor resultado
if best_config and best_config in results:
    output_file = Path(__file__).parent.parent / "output_test" / "TEXTO_ALUNO_MELHORADO.txt"
    output_file.parent.mkdir(exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(results[best_config]['text'])
    print(f"💾 Melhor resultado salvo em: {output_file}")
