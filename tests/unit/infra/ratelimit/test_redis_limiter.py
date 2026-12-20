import fakeredis
import pytest

from app.core.errors import CacheUnavailableError
from app.infra.ratelimit.redis_limiter import RedisRateLimiter


async def test_counters_expire_on_their_own() -> None:
    client = fakeredis.FakeAsyncRedis(decode_responses=True)
    limiter = RedisRateLimiter(client, key_prefix="rl:", clock=lambda: 1_800_000_030.0)

    await limiter.hit("client-a", limit=10, window_seconds=60)

    [key] = await client.keys("rl:*")
    assert key == "rl:client-a:1800000000"  # chave = cliente + início da janela
    assert 60 < await client.ttl(key) <= 120  # vive 2 janelas: depois, o Redis apaga


async def test_unreachable_redis_raises_our_error() -> None:
    limiter = RedisRateLimiter.from_url("redis://127.0.0.1:1/0", timeout_seconds=0.2)

    with pytest.raises(CacheUnavailableError):
        await limiter.hit("client-a", limit=10, window_seconds=60)
    await limiter.aclose()
