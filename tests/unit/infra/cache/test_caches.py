import fakeredis
import pytest

from app.core.config import CacheSettings
from app.core.errors import CacheUnavailableError
from app.infra.cache.factory import build_cache
from app.infra.cache.memory import InMemoryCache
from app.infra.cache.redis_cache import RedisCache


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


async def test_memory_cache_expires_entries_after_the_ttl() -> None:
    clock = FakeClock()
    cache = InMemoryCache(clock=clock)
    await cache.set("k", "v", ttl_seconds=60)

    clock.now += 59.9
    assert await cache.get("k") == "v"
    clock.now += 0.1
    assert await cache.get("k") is None  # expirou exatamente no TTL


async def test_redis_cache_sets_the_ttl_on_the_key() -> None:
    client = fakeredis.FakeAsyncRedis(decode_responses=True)
    cache = RedisCache(client)

    await cache.set("k", "v", ttl_seconds=120)

    assert 0 < await client.ttl("k") <= 120  # o próprio Redis vai apagar a chave


async def test_unreachable_redis_raises_our_error_quickly() -> None:
    cache = RedisCache.from_url("redis://127.0.0.1:1/0", timeout_seconds=0.2)  # porta fechada

    with pytest.raises(CacheUnavailableError):
        await cache.get("k")
    with pytest.raises(CacheUnavailableError):
        await cache.set("k", "v", ttl_seconds=1)
    assert await cache.ping() is False  # readiness: "não está pronto", sem exceção
    await cache.aclose()


@pytest.mark.parametrize(
    ("backend", "expected"),
    [("none", type(None)), ("memory", InMemoryCache), ("redis", RedisCache)],
)
async def test_factory_builds_the_configured_backend(backend: str, expected: type) -> None:
    cache = build_cache(CacheSettings(backend=backend))

    assert isinstance(cache, expected)
    if cache is not None:
        await cache.aclose()
