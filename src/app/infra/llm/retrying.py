"""Decorator de retry para qualquer ``LLMProvider``.

``RetryingLLMProvider`` **é** um ``LLMProvider`` que **embrulha** outro (padrão Decorator): para o
resto da aplicação não muda nada, mas falhas transitórias passam a ser tentadas de novo.

Regras:
- só tenta de novo erros com ``retryable=True`` (timeout, 429, 5xx/529, conexão). Erros
  permanentes (chave inválida, request rejeitado) falhariam de novo — e custariam de novo;
- espera com **backoff exponencial + full jitter**: ``aleatório(0, inicial * 2^(tentativa-1))``,
  limitado a ``max_delay``. O jitter espalha as retentativas de muitos clientes no tempo;
- se o provedor disser quanto esperar (``Retry-After``), espera **pelo menos** isso;
- no streaming, só tenta de novo **antes do primeiro evento**: depois que texto já foi entregue,
  repetir duplicaria a resposta para quem está lendo.
"""

import asyncio
import random
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import aclosing

from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception,
    stop_after_attempt,
)

from app.core.errors import AppError
from app.core.logging import get_logger
from app.domain.llm import ChatRequest, ChatResponse, StreamEvent
from app.domain.ports import LLMProvider

logger = get_logger(__name__)

Sleep = Callable[[float], Awaitable[None]]
Jitter = Callable[[float], float]


def full_jitter(backoff: float) -> float:
    """Um valor aleatório entre 0 e o backoff ("full jitter")."""
    # `random` não é usado para segurança aqui, só para espalhar as tentativas no tempo.
    return random.uniform(0, backoff)  # noqa: S311


def _is_retryable(exc: BaseException) -> bool:
    return isinstance(exc, AppError) and exc.retryable


class RetryingLLMProvider:
    def __init__(
        self,
        inner: LLMProvider,
        *,
        max_attempts: int = 3,
        initial_delay_seconds: float = 1.0,
        max_delay_seconds: float = 20.0,
        # Injetáveis: nos testes, não esperamos de verdade e o jitter é determinístico.
        sleep: Sleep = asyncio.sleep,
        jitter: Jitter = full_jitter,
    ) -> None:
        self._inner = inner
        self._max_attempts = max_attempts
        self._initial_delay = initial_delay_seconds
        self._max_delay = max_delay_seconds
        self._sleep = sleep
        self._jitter = jitter

    @property
    def inner(self) -> LLMProvider:
        return self._inner

    @property
    def name(self) -> str:
        return self._inner.name  # transparente: logs e respostas mostram o provider real

    async def chat(self, request: ChatRequest) -> ChatResponse:
        response: ChatResponse = await self._retrying()(self._inner.chat, request)
        return response

    async def stream(self, request: ChatRequest) -> AsyncGenerator[StreamEvent, None]:
        # Tentamos de novo apenas a ABERTURA do stream (até o 1º evento chegar).
        opened: tuple[StreamEvent, AsyncGenerator[StreamEvent, None]] = await self._retrying()(
            self._open_stream, request
        )
        first, events = opened
        async with aclosing(events):
            yield first
            async for event in events:
                yield event  # falhas daqui em diante sobem direto, sem retry

    async def aclose(self) -> None:
        await self._inner.aclose()

    async def _open_stream(
        self, request: ChatRequest
    ) -> tuple[StreamEvent, AsyncGenerator[StreamEvent, None]]:
        events = self._inner.stream(request)
        try:
            first = await anext(events)
        except BaseException:
            await events.aclose()
            raise
        return first, events

    def _retrying(self) -> AsyncRetrying:
        return AsyncRetrying(
            stop=stop_after_attempt(self._max_attempts),
            wait=self._wait,
            retry=retry_if_exception(_is_retryable),
            before_sleep=self._log_retry,
            sleep=self._sleep,
            reraise=True,  # depois da última tentativa, sobe o NOSSO erro (não um RetryError)
        )

    def _wait(self, state: RetryCallState) -> float:
        backoff = min(self._max_delay, self._initial_delay * 2 ** (state.attempt_number - 1))
        delay = self._jitter(backoff)
        exc = state.outcome.exception() if state.outcome else None
        if isinstance(exc, AppError) and exc.retry_after_seconds is not None:
            # O provedor disse quanto esperar: respeitamos (ainda limitado a max_delay).
            delay = max(delay, min(exc.retry_after_seconds, self._max_delay))
        return delay

    def _log_retry(self, state: RetryCallState) -> None:
        exc = state.outcome.exception() if state.outcome else None
        logger.warning(
            "llm_retry_scheduled",
            provider=self.name,
            attempt=state.attempt_number,
            max_attempts=self._max_attempts,
            delay_s=round(state.upcoming_sleep, 3),
            error_code=exc.code if isinstance(exc, AppError) else type(exc).__name__,
        )
