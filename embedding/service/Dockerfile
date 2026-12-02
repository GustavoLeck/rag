# Serviço de embedding do módulo embedding/ (provedor "service"): voyage-4-nano na CPU.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models

WORKDIR /app

# torch só com CPU (bem menor que a build com CUDA)
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app.py .

EXPOSE 8000

# O modelo (~700 MB) é baixado do Hugging Face na primeira subida e fica no volume /models.
HEALTHCHECK --interval=15s --timeout=10s --start-period=15m --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=5)"

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
