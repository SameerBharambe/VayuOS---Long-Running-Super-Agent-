FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml README.md figma.config.json .mcp.json ./
COPY domain_pack ./domain_pack
COPY config ./config
COPY ingest ./ingest
COPY gateway ./gateway
COPY ui ./ui
COPY bridge ./bridge
COPY ontology ./ontology
COPY runtime ./runtime
COPY memory ./memory
COPY serving ./serving
COPY eval ./eval
COPY compliance ./compliance
COPY billing ./billing
COPY wiki ./wiki
COPY vendor ./vendor
COPY .agents ./.agents

RUN pip install --upgrade pip && pip install .

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=3)"

CMD ["uvicorn", "gateway.main:create_os_app", "--factory", "--host", "0.0.0.0", "--port", "8080"]
