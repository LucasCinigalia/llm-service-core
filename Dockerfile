# syntax=docker/dockerfile:1
#
# Imagem de produção em dois estágios:
#   builder  → tem o uv; resolve e instala as dependências num virtualenv (/app/.venv)
#   runtime  → só o Python e o virtualenv pronto; sem uv, sem código-fonte, sem deps de dev
#
#   docker build -t llm-service-core .
#   docker run --rm -p 8000:8000 llm-service-core

ARG PYTHON_VERSION=3.13

# Binário do uv numa versão fixa (a mesma do `uv_build` no pyproject) — builds reproduzíveis.
FROM ghcr.io/astral-sh/uv:0.11.32 AS uv

# ---------------------------------------------------------------------------
# Estágio 1: builder
# ---------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS builder

COPY --from=uv /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0 \
    UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /app

# 1) Só as dependências, a partir do lock. Esta camada depende apenas de pyproject.toml e
#    uv.lock: mudar o código NÃO invalida o cache dela (o passo mais lento do build).
#    O cache do uv fica num "cache mount", reaproveitado entre builds e fora da imagem.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-dev --no-install-project

# 2) O nosso pacote. `--no-editable` instala o `app` DENTRO do virtualenv (como um pacote
#    comum, com os prompts .md junto), então o runtime não precisa do diretório src/.
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable

# ---------------------------------------------------------------------------
# Estágio 2: runtime
# ---------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS runtime

# Usuário sem privilégios, com UID fixo (útil para políticas como runAsNonRoot no Kubernetes).
RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app

# Só o virtualenv sai do builder. Ele pertence ao root: o processo (usuário app) não consegue
# alterar o próprio código nem as dependências.
COPY --from=builder /app/.venv /app/.venv

ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    ENVIRONMENT=production

WORKDIR /app
USER app
EXPOSE 8000

# Liveness: o /health não toca em dependências externas (ver /health/ready).
# A imagem slim não tem curl; o próprio Python faz a requisição.
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"]

# Forma exec (lista): o uvicorn é o PID 1 e recebe o SIGTERM do `docker stop` / Kubernetes,
# fazendo o shutdown gracioso (lifespan fecha providers, cache e rate limiter).
# Um processo por container: para escalar, mais réplicas (não mais workers).
CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
