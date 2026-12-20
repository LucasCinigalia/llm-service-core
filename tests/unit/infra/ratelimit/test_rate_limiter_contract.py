"""Contrato do port ``RateLimiter``: memória, fakeredis e Redis real (``integration``)."""

import os
import uuid
from collections.abc import AsyncIterator

import fakeredis
import pytest

from app.domain.ports import RateLimiter
from app.infra.ratelimit.memory import InMemoryRateLimiter
from app.infra.ratelimit.redis_limiter import RedisRateLimiter

REAL_REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/15")


class Clock:
    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock(now=1_800_000_000.0)  # início exato de uma janela de 60 s


@pytest.fixture(
    params=["memory", "fakeredis", pytest.param("redis", marks=pytest.mark.integration)]
)
async def limiter(request: pytest.FixtureRequest, clock: Clock) -> AsyncIterator[RateLimiter]:
    implementation: RateLimiter
    # Prefixo único por teste: no Redis real, as execuções não se misturam.
    prefix = f"test-ratelimit:{uuid.uuid4().hex}:"
    match request.param:
        case "memory":
            implementation = InMemoryRateLimiter(clock=clock)
        case "fakeredis":
            client = fakeredis.FakeAsyncRedis(decode_responses=True)
            implementation = RedisRateLimiter(client, key_prefix=prefix, clock=clock)
        case _:
            implementation = RedisRateLimiter.from_url(
                REAL_REDIS_URL, key_prefix=prefix, clock=clock
            )
            try:
                await implementation.hit("ping", limit=1, window_seconds=60)
            except Exception:
                await implementation.aclose()
                pytest.skip(f"no Redis reachable at {REAL_REDIS_URL}")
    yield implementation
    await implementation.aclose()


async def hits(limiter: RateLimiter, key: str, count: int) -> list[bool]:
    return [(await limiter.hit(key, limit=3, window_seconds=60)).allowed for _ in range(count)]


async def test_allows_the_limit_then_blocks(limiter: RateLimiter) -> None:
    assert await hits(limiter, "client-a", 5) == [True, True, True, False, False]


async def test_blocked_decision_says_when_to_retry(limiter: RateLimiter) -> None:
    await hits(limiter, "client-a", 3)

    decision = await limiter.hit("client-a", limit=3, window_seconds=60)

    assert decision.allowed is False
    assert decision.remaining == 0
    assert decision.retry_after_seconds is not None
    assert decision.retry_after_seconds > 0


async def test_clients_are_limited_independently(limiter: RateLimiter) -> None:
    await hits(limiter, "client-a", 3)

    assert await hits(limiter, "client-b", 1) == [True]


async def test_old_traffic_stops_counting_as_time_passes(
    limiter: RateLimiter, clock: Clock
) -> None:
    await hits(limiter, "client-a", 3)

    clock.now += 60 + 45  # 45 s na janela seguinte: só 25% da anterior ainda pesa
    assert await hits(limiter, "client-a", 2) == [True, True]  # 3 x 0,25 + 2 = 2,75

    clock.now += 120  # duas janelas depois: o passado não conta mais
    assert await hits(limiter, "client-a", 3) == [True, True, True]
