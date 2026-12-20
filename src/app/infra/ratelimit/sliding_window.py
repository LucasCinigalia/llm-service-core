"""Algoritmo de janela deslizante aproximada ("sliding window counter").

Comparação dos algoritmos clássicos (limite de 100 req/min como exemplo):

- **Janela fixa** (contador por minuto do relógio): simples, mas permite RAJADAS na virada —
  100 req às 10:00:59 + 100 req às 10:01:00 = 200 req em 2 segundos.
- **Log deslizante** (guarda o horário de cada requisição): exato, mas a memória cresce com o
  tráfego (100 timestamps por cliente, e muito mais em limites altos).
- **Janela deslizante aproximada** (este): dois contadores por cliente — o minuto atual e o
  anterior — e o anterior pesa pela fração que ainda "cabe" na janela que desliza::

        estimativa = anterior x (1 - fração_decorrida) + atual

  Memória constante, sem rajada na virada, e erro pequeno (supõe o minuto anterior uniforme).
  É o que o Cloudflare usa em escala.
- **Token bucket**: ótimo para permitir rajadas controladas; o mais comum em gateways.

Esta função é pura (sem relógio, sem Redis): os adapters só buscam os contadores e chamam aqui.
"""

import math

from app.domain.rate_limit import RateLimitDecision


def window_start(now: float, window_seconds: int) -> int:
    """Início da janela fixa que contém ``now`` (múltiplo de ``window_seconds``)."""
    return int(now // window_seconds) * window_seconds


def decide(
    *, previous: int, current: int, now: float, limit: int, window_seconds: int
) -> RateLimitDecision:
    """Decide sobre uma requisição JÁ contada em ``current``.

    ``previous`` e ``current``: requisições na janela fixa anterior e na atual.
    """
    elapsed = now - window_start(now, window_seconds)
    weight = 1 - elapsed / window_seconds  # quanto da janela anterior ainda está "dentro"
    estimate = previous * weight + current
    reset_after = window_seconds - elapsed
    allowed = estimate <= limit

    retry_after: float | None = None
    if not allowed:
        if current > limit or previous == 0:
            # Nem com a janela anterior zerada caberia: espera a janela atual terminar.
            retry_after = reset_after
        else:
            # O peso da janela anterior cai com o tempo: em quanto tempo a estimativa
            # chega ao limite?  previous x (1 - (elapsed + x)/W) + current = limit
            target_weight = (limit - current) / previous
            retry_after = max(0.0, (1 - target_weight) * window_seconds - elapsed)

    return RateLimitDecision(
        allowed=allowed,
        limit=limit,
        remaining=max(0, math.floor(limit - estimate)),
        reset_after_seconds=reset_after,
        retry_after_seconds=retry_after,
    )
