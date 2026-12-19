"""Cache em memória do processo: para desenvolvimento e testes, sem precisar de Redis.

Limitações (por isso não serve para produção com mais de uma réplica): cada processo tem o
seu próprio cache, ele some quando o processo reinicia e não há limite de tamanho.
"""

import time
from collections.abc import Callable


class InMemoryCache:
    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        # monotonic: não volta no tempo se o relógio do sistema for ajustado (NTP, fuso).
        self._clock = clock
        self._entries: dict[str, tuple[str, float]] = {}  # chave → (valor, expira_em)

    async def get(self, key: str) -> str | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        value, expires_at = entry
        if self._clock() >= expires_at:
            del self._entries[key]  # expiração "preguiçosa": removida ao ser lida
            return None
        return value

    async def set(self, key: str, value: str, *, ttl_seconds: int) -> None:
        self._entries[key] = (value, self._clock() + ttl_seconds)

    async def ping(self) -> bool:
        return True

    async def aclose(self) -> None:
        self._entries.clear()
