"""Health check: usado por load balancers e orquestradores (ECS, Kubernetes, Docker)."""

from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel

from app import __version__
from app.api.dependencies import CacheDep, SettingsDep
from app.core.config import Environment

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    version: str
    environment: Environment


@router.get("/health")
async def health(settings: SettingsDep) -> HealthResponse:
    """Liveness: o processo está de pé e respondendo."""
    return HealthResponse(version=__version__, environment=settings.environment)


class ReadinessResponse(BaseModel):
    # degraded = atende, mas sem algo opcional (ex.: cache fora: respostas vêm todas do LLM).
    status: Literal["ok", "degraded"]
    checks: dict[str, Literal["ok", "unavailable", "disabled"]]


@router.get("/health/ready")
async def readiness(cache: CacheDep) -> ReadinessResponse:
    """Readiness: a instância está pronta para receber tráfego?

    O cache é OPCIONAL (fail open): sem ele a aplicação funciona, só fica mais lenta e cara.
    Por isso o Redis fora responde 200 "degraded", e NÃO 503 — senão todas as réplicas sairiam
    do load balancer ao mesmo tempo por causa de uma dependência dispensável. Dependências
    críticas (ex.: o banco do Projeto 1) é que devem levar a 503.
    """
    if cache is None:
        cache_status: Literal["ok", "unavailable", "disabled"] = "disabled"
    else:
        cache_status = "ok" if await cache.ping() else "unavailable"
    return ReadinessResponse(
        status="degraded" if cache_status == "unavailable" else "ok",
        checks={"cache": cache_status},
    )
