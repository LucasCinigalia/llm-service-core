"""Rate limiter no Redis: o limite vale para TODAS as réplicas da aplicação juntas.

Dois contadores por cliente e janela (``INCR``), cada um expirando sozinho. Uma transação
(``MULTI``/``EXEC``) faz o incremento e as leituras de forma atômica: duas réplicas contando o
mesmo cliente ao mesmo tempo não perdem incrementos (o ``INCR`` do Redis é atômico).
"""

import time
from collections.abc import Callable

import redis.asyncio as redis
from redis.exceptions import RedisError

from app.core.errors import CacheUnavailableError
from app.domain.rate_limit import RateLimitDecision
from app.infra.ratelimit.sliding_window import decide, window_start


class RedisRateLimiter:
    def __init__(
        self,
        client: redis.Redis,
        *,
        key_prefix: str = "ratelimit:v1:",
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._client = client
        self._key_prefix = key_prefix
        self._clock = clock

    @classmethod
    def from_url(
        cls,
        url: str,
        *,
        timeout_seconds: float = 0.5,
        key_prefix: str = "ratelimit:v1:",
        clock: Callable[[], float] = time.time,
    ) -> "RedisRateLimiter":
        client = redis.Redis.from_url(
            url,
            socket_timeout=timeout_seconds,
            socket_connect_timeout=timeout_seconds,
            decode_responses=True,
        )
        return cls(client, key_prefix=key_prefix, clock=clock)

    async def hit(self, key: str, *, limit: int, window_seconds: int) -> RateLimitDecision:
        now = self._clock()
        start = window_start(now, window_seconds)
        current_key = f"{self._key_prefix}{key}:{start}"
        previous_key = f"{self._key_prefix}{key}:{start - window_seconds}"
        try:
            async with self._client.pipeline(transaction=True) as pipe:
                pipe.incr(current_key)
                # Guardamos por 2 janelas: a atual ainda será a "anterior" da próxima.
                pipe.expire(current_key, window_seconds * 2)
                pipe.get(previous_key)
                current, _, previous = await pipe.execute()
        except RedisError as exc:
            # O mesmo erro do cache: o Redis (dependência opcional) não respondeu.
            msg = "The rate limiter store is unavailable."
            raise CacheUnavailableError(msg) from exc
        return decide(
            previous=int(previous or 0),
            current=int(current),
            now=now,
            limit=limit,
            window_seconds=window_seconds,
        )

    async def aclose(self) -> None:
        await self._client.aclose()
