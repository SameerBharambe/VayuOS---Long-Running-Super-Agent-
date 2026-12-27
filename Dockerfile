FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DO_NOT_TRACK=1 \
    VAYUOS_BIND_HOST=127.0.0.1 \
    VAYUOS_PORT=8080 \
    VAYUOS_LOCAL_ONLY=1 \
    VAYUOS_DATA_DIR=/data

ARG APP_UID=10001
ARG APP_GID=10001
ARG INSTALL_OTEL=0

WORKDIR /app

RUN groupadd --system --gid ${APP_GID} vayuos \
    && useradd --system --uid ${APP_UID} --gid vayuos --create-home --home-dir /home/vayuos --shell /usr/sbin/nologin vayuos \
    && mkdir -p /data \
    && chown -R vayuos:vayuos /data

COPY --chown=vayuos:vayuos pyproject.toml README.md figma.config.json .mcp.json ./
COPY --chown=vayuos:vayuos LICENSE THIRD_PARTY_NOTICES.md ./
COPY --chown=vayuos:vayuos domain_pack ./domain_pack
COPY --chown=vayuos:vayuos config ./config
COPY --chown=vayuos:vayuos ingest ./ingest
COPY --chown=vayuos:vayuos gateway ./gateway
COPY --chown=vayuos:vayuos ui ./ui
COPY --chown=vayuos:vayuos bridge ./bridge
COPY --chown=vayuos:vayuos ontology ./ontology
COPY --chown=vayuos:vayuos runtime ./runtime
COPY --chown=vayuos:vayuos memory ./memory
COPY --chown=vayuos:vayuos serving ./serving
COPY --chown=vayuos:vayuos eval ./eval
COPY --chown=vayuos:vayuos compliance ./compliance
COPY --chown=vayuos:vayuos billing ./billing
COPY --chown=vayuos:vayuos wiki ./wiki
COPY --chown=vayuos:vayuos vendor ./vendor
COPY --chown=vayuos:vayuos .agents ./.agents

# Install only from project metadata; no secrets are baked into the image.
# Set INSTALL_OTEL=1 to include the optional OpenTelemetry SDK for Phoenix export.
RUN python -m pip install --upgrade pip \
    && if [ "$INSTALL_OTEL" = "1" ]; then python -m pip install ".[otel]"; else python -m pip install .; fi \
    && chown -R vayuos:vayuos /app

USER vayuos

EXPOSE 8080
VOLUME ["/data"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=3)"

# Loopback bind keeps the server private unless a local proxy forwards to it.
CMD ["uvicorn", "gateway.main:create_os_app", "--factory", "--host", "127.0.0.1", "--port", "8080"]
