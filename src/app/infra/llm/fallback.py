"""Decorator de fallback: tenta uma lista de providers, em ordem.

``FallbackLLMProvider`` **é** um ``LLMProvider`` que embrulha vários. Se o primeiro falha com um
erro **transitório** (fora do ar, sobrecarregado, rate limit, timeout), passa para o próximo.

Regras:
- só troca de provider em erros com ``retryable=True``. Um request inválido ou uma chave errada
  falhariam igual (ou esconderiam um problema de configuração) — o erro sobe direto;
- ao trocar, remove ``request.model``: nomes de modelo são de cada provider
  (``claude-haiku-5-5`` não existe na OpenAI); o reserva usa o seu modelo configurado;
- no streaming, só troca **antes do primeiro evento** (como o retry): trocar no meio misturaria
  duas respostas diferentes;
- se todos falharem, sobe o erro do **último** — a tentativa mais recente.

Composição montada pelo factory: ``Fallback(Retrying(principal), Retrying(reserva))`` — cada
provider esgota suas retentativas antes de passar a vez.
"""

import asyncio
from collections.abc import AsyncGenerator, Sequence
from contextlib import aclosing

from app.core.errors import AppError
from app.core.logging import get_logger
from app.domain.llm import ChatRequest, ChatResponse, StreamEvent
from app.domain.ports import LLMProvider

logger = get_logger(__name__)


class FallbackLLMProvider:
    def __init__(self, providers: Sequence[LLMProvider]) -> None:
        if len(providers) < 2:
            msg = "FallbackLLMProvider needs at least two providers"
            raise ValueError(msg)
        self._providers = tuple(providers)

    @property
    def providers(self) -> tuple[LLMProvider, ...]:
        return self._providers

    @property
    def name(self) -> str:
        # Quem de fato respondeu está em ChatResponse.provider.
        return "fallback(" + ",".join(provider.name for provider in self._providers) + ")"

    async def chat(self, request: ChatRequest) -> ChatResponse:
        for index, provider in enumerate(self._providers):
            try:
                return await provider.chat(_for_position(request, index))
            except AppError as exc:
                self._raise_unless_fallback(exc, index)
        raise _unreachable()

    async def stream(self, request: ChatRequest) -> AsyncGenerator[StreamEvent, None]:
        for index, provider in enumerate(self._providers):
            events = provider.stream(_for_position(request, index))
            try:
                first = await anext(events)  # só a abertura do stream pode trocar de provider
            except AppError as exc:
                await events.aclose()
                self._raise_unless_fallback(exc, index)
                continue
            async with aclosing(events):
                yield first
                async for event in events:
                    yield event
            return
        raise _unreachable()

    async def aclose(self) -> None:
        # Fecha todos, mesmo que algum falhe ao fechar (return_exceptions).
        await asyncio.gather(*(p.aclose() for p in self._providers), return_exceptions=True)

    def _raise_unless_fallback(self, exc: AppError, index: int) -> None:
        is_last = index == len(self._providers) - 1
        if not exc.retryable or is_last:
            raise exc
        logger.warning(
            "llm_fallback",
            from_provider=self._providers[index].name,
            to_provider=self._providers[index + 1].name,
            error_code=exc.code,
        )


def _for_position(request: ChatRequest, index: int) -> ChatRequest:
    """O principal recebe o request como veio; os reservas, sem o modelo do principal."""
    if index == 0 or request.model is None:
        return request
    return request.model_copy(update={"model": None})


def _unreachable() -> AssertionError:
    # O laço sempre retorna ou levanta (o último provider levanta em _raise_unless_fallback).
    return AssertionError("FallbackLLMProvider loop ended without result")
