FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GATEWAY_MODE=active \
    PORT=8000

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir fastapi uvicorn pydantic numpy

COPY privacy_gateway /app/privacy_gateway

EXPOSE 8000 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"8000\")}/health')" || exit 1

CMD ["sh", "-c", "uvicorn privacy_gateway.server:app --host 0.0.0.0 --port ${PORT:-8000}"]
