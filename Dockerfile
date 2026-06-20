FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install -r requirements.txt

COPY cartorio_ocr ./cartorio_ocr
COPY services ./services
COPY standalone_ocr_api.py .

EXPOSE 8081

CMD ["uvicorn", "standalone_ocr_api:app", "--host", "0.0.0.0", "--port", "8081"]

