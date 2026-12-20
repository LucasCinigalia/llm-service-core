"""Ponto de entrada da aplicação (app factory).

Rodar localmente::

    uv run uvicorn app.main:create_app --factory --reload --no-access-log
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app import __version__
from app.api.errors import register_exception_handlers
from app.api.middleware import RequestContextMiddleware
from app.api.rate_limit import RateLimitMiddleware
from app.api.routes import chat, chat_stream, health
from app.core.config import Environment, Settings, get_settings
from app.core.logging import configure_logging, get_logger
from app.domain.ports import Cache, LLMProvider, RateLimiter
from app.infra.cache.factory import build_cache
from app.infra.llm.factory import build_llm_provider
from app.infra.ratelimit.factory import build_rate_limiter

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Startup (antes do ``yield``) e shutdown (depois). Aqui entram pools e clientes HTTP."""
    settings: Settings = app.state.settings
    logger.info(
        "app_started",
        version=__version__,
        environment=settings.environment,
        llm_provider=app.state.llm_provider.name,
    )
    yield
    await app.state.llm_provider.aclose()
    if app.state.cache is not None:
        await app.state.cache.aclose()
    if app.state.rate_limiter is not None:
        await app.state.rate_limiter.aclose()
    logger.info("app_stopped")


def create_app(
    settings: Settings | None = None,
    *,
    llm_provider: LLMProvider | None = None,
    cache: Cache | None = None,
    rate_limiter: RateLimiter | None = None,
) -> FastAPI:
    """Monta a aplicação (composition root).

    ``llm_provider``, ``cache`` e ``rate_limiter`` permitem injetar instâncias prontas — usado
    nos testes. Sem eles, tudo vem da configuração (``LLM__*``, ``CACHE__*``, ``RATE_LIMIT__*``).
    """
    settings = settings or get_settings()
    configure_logging(settings.log_level, json_logs=settings.json_logs, service=settings.app_name)

    # Documentação interativa (/docs) desligada em produção: não expor a superfície da API.
    is_production = settings.environment is Environment.PRODUCTION
    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        lifespan=lifespan,
        docs_url=None if is_production else "/docs",
        redoc_url=None,
        openapi_url=None if is_production else "/openapi.json",
    )
    app.state.settings = settings
    app.state.cache = cache if cache is not None else build_cache(settings.cache)
    app.state.llm_provider = llm_provider or build_llm_provider(
        settings.llm, cache=app.state.cache, cache_settings=settings.cache
    )

    app.state.rate_limiter = (
        rate_limiter if rate_limiter is not None else build_rate_limiter(settings.rate_limit)
    )
    if app.state.rate_limiter is not None:
        # Adicionado ANTES do RequestContextMiddleware, portanto fica DENTRO dele (o último
        # adicionado é o mais externo): o 429 já sai com request_id e no log de acesso.
        app.add_middleware(
            RateLimitMiddleware, limiter=app.state.rate_limiter, settings=settings.rate_limit
        )
    app.add_middleware(RequestContextMiddleware)
    register_exception_handlers(app)
    app.include_router(health.router)
    app.include_router(chat.router)
    app.include_router(chat_stream.router)

    return app
