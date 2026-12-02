# API do agente + CLI de ingestão (ragdocs).
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.12 /uv /uvx /bin/

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# Dependências primeiro (camada em cache enquanto o lockfile não muda)
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-install-project

COPY src ./src
COPY embedding ./embedding
COPY tests ./tests
RUN uv sync --frozen

EXPOSE 8000
ENTRYPOINT ["ragdocs"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
