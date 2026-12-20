"""Constrói o rate limiter configurado (ou nenhum)."""

from app.core.config import RateLimitSettings
from app.domain.ports import RateLimiter
from app.infra.ratelimit.memory import InMemoryRateLimiter
from app.infra.ratelimit.redis_limiter import RedisRateLimiter


def build_rate_limiter(settings: RateLimitSettings) -> RateLimiter | None:
    if not settings.enabled:
        return None
    match settings.backend:
        case "memory":
            return InMemoryRateLimiter()
        case "redis":
            return RedisRateLimiter.from_url(settings.redis_url)
