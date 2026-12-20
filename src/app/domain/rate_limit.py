"""Modelos de domínio de rate limiting."""

from pydantic import Field

from app.domain.llm import DomainModel


class RateLimitDecision(DomainModel):
    allowed: bool
    limit: int = Field(ge=1)
    remaining: int = Field(ge=0)  # quantas ainda cabem na janela atual (estimativa)
    reset_after_seconds: float = Field(ge=0)  # quando a janela atual termina
    retry_after_seconds: float | None = Field(default=None, ge=0)  # só quando bloqueada
