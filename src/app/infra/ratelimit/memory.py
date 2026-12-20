"""Rate limiter em memória do processo (dev/testes; não serve com várias réplicas)."""

import time
from collections.abc import Callable

from app.domain.rate_limit import RateLimitDecision
from app.infra.ratelimit.sliding_window import decide, window_start


class InMemoryRateLimiter:
    def __init__(self, *, clock: Callable[[], float] = time.time) -> None:
        # time.time (e não monotonic): as janelas são alinhadas ao relógio, como no Redis,
        # para que as duas implementações se comportem igual.
        self._clock = clock
        self._counters: dict[tuple[str, int], int] = {}  # (chave, início da janela) → contagem

    async def hit(self, key: str, *, limit: int, window_seconds: int) -> RateLimitDecision:
        now = self._clock()
        start = window_start(now, window_seconds)
        self._forget_old_windows(start - window_seconds)
        current = self._counters.get((key, start), 0) + 1
        self._counters[(key, start)] = current
        previous = self._counters.get((key, start - window_seconds), 0)
        return decide(
            previous=previous, current=current, now=now, limit=limit, window_seconds=window_seconds
        )

    async def aclose(self) -> None:
        self._counters.clear()

    def _forget_old_windows(self, oldest_kept: int) -> None:
        for stale in [k for k in self._counters if k[1] < oldest_kept]:
            del self._counters[stale]
