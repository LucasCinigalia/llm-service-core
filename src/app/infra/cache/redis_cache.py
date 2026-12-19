"""Cache no Redis: compartilhado entre réplicas, sobrevive a reinícios da aplicação.

O Redis expira as chaves sozinho (``SET ... EX``) e tem política de descarte quando a memória
enche (configurada no servidor: ``maxmemory-policy allkeys-lru`` é a usual para cache).
"""

import redis.asyncio as redis
from redis.exceptions import RedisError

from app.core.errors import CacheUnavailableError
from app.core.logging import get_logger

logger = get_logger(__name__)


class RedisCache:
    def __init__(self, client: redis.Redis) -> None:
        self._client = client

    @classmethod
    def from_url(cls, url: str, *, timeout_seconds: float = 0.5) -> "RedisCache":
        # Timeout CURTO de propósito: cache é otimização. Se o Redis estiver lento, é melhor
        # desistir dele rápido e chamar o LLM do que deixar o usuário esperando pelo cache.
        client = redis.Redis.from_url(
            url,
            socket_timeout=timeout_seconds,
            socket_connect_timeout=timeout_seconds,
            decode_responses=True,  # trabalhamos com str, não bytes
        )
        return cls(client)

    async def get(self, key: str) -> str | None:
        try:
            value = await self._client.get(key)
        except RedisError as exc:
            raise _unavailable(exc) from exc
        # Com decode_responses=True o Redis devolve str; os tipos da biblioteca não sabem disso.
        return value.decode() if isinstance(value, bytes) else value

    async def set(self, key: str, value: str, *, ttl_seconds: int) -> None:
        try:
            await self._client.set(key, value, ex=ttl_seconds)
        except RedisError as exc:
            raise _unavailable(exc) from exc

    async def ping(self) -> bool:
        try:
            return bool(await self._client.ping())
        except RedisError:
            return False

    async def aclose(self) -> None:
        await self._client.aclose()


def _unavailable(exc: RedisError) -> CacheUnavailableError:
    logger.warning("cache_error", backend="redis", error_type=type(exc).__name__)
    return CacheUnavailableError("The cache is unavailable.")
