"""Contrato do port ``Cache``: a mesma suíte para todas as implementações.

- ``memory``: InMemoryCache;
- ``fakeredis``: RedisCache sobre um Redis simulado em memória (sempre roda, inclusive no CI);
- ``redis``: RedisCache sobre um Redis DE VERDADE em ``REDIS_URL`` (ou localhost:6379, base 15).
  Marcado como ``integration``: é pulado se não houver Redis acessível.
"""

import os
from collections.abc import AsyncIterator

import fakeredis
import pytest

from app.domain.ports import Cache
from app.infra.cache.memory import InMemoryCache
from app.infra.cache.redis_cache import RedisCache

REAL_REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/15")


async def _real_redis() -> RedisCache:
    cache = RedisCache.from_url(REAL_REDIS_URL)
    if not await cache.ping():
        await cache.aclose()
        pytest.skip(f"no Redis reachable at {REAL_REDIS_URL}")
    return cache


@pytest.fixture(
    params=["memory", "fakeredis", pytest.param("redis", marks=pytest.mark.integration)]
)
async def cache(request: pytest.FixtureRequest) -> AsyncIterator[Cache]:
    implementation: Cache
    match request.param:
        case "memory":
            implementation = InMemoryCache()
        case "fakeredis":
            implementation = RedisCache(fakeredis.FakeAsyncRedis(decode_responses=True))
        case _:
            implementation = await _real_redis()
    yield implementation
    await implementation.aclose()


@pytest.fixture
def key(request: pytest.FixtureRequest) -> str:
    # Chave única por teste: no Redis real, testes não interferem uns nos outros.
    return f"test:{request.node.name}"


async def test_missing_key_returns_none(cache: Cache, key: str) -> None:
    assert await cache.get(f"{key}:never-set") is None


async def test_stores_and_returns_text(cache: Cache, key: str) -> None:
    await cache.set(key, '{"content": "Olá, ação!"}', ttl_seconds=60)

    assert await cache.get(key) == '{"content": "Olá, ação!"}'  # UTF-8 preservado


async def test_overwrites_existing_values(cache: Cache, key: str) -> None:
    await cache.set(key, "primeiro", ttl_seconds=60)
    await cache.set(key, "segundo", ttl_seconds=60)

    assert await cache.get(key) == "segundo"


async def test_ping_reports_availability(cache: Cache) -> None:
    assert await cache.ping() is True
