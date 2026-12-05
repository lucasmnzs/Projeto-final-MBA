# API de risco de reinternação em 30 dias (FastAPI + LightGBM)
FROM python:3.12-slim

# libgomp1: biblioteca de paralelismo (OpenMP) exigida pelo LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY api/requirements.txt api/requirements.txt
RUN pip install -r api/requirements.txt

# Código, modelo e o mapa de códigos (as mesmas regras de limpeza do treino)
COPY src/ src/
COPY api/ api/
COPY data/raw/IDS_mapping.csv data/raw/IDS_mapping.csv

# Usuário sem privilégios de administrador
RUN useradd --create-home appuser
USER appuser

# O Render define a porta na variável PORT; localmente, 8000
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://localhost:{os.getenv(\"PORT\", \"8000\")}/saude')"
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
