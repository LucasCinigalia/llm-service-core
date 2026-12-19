"""Constrói o cache configurado (ou nenhum)."""

from app.core.config import CacheSettings
from app.domain.ports import Cache
from app.infra.cache.memory import InMemoryCache
from app.infra.cache.redis_cache import RedisCache


def build_cache(settings: CacheSettings) -> Cache | None:
    match settings.backend:
        case "none":
            return None
        case "memory":
            return InMemoryCache()
        case "redis":
            return RedisCache.from_url(settings.redis_url)
