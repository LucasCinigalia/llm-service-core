"""Ports: interfaces que o núcleo precisa e que a infraestrutura implementa.

Usamos ``typing.Protocol`` (tipagem estrutural): qualquer classe com os mesmos métodos e
assinaturas *é* um ``LLMProvider`` para o mypy, sem precisar herdar desta classe. Os adapters em
``app.infra`` não importam nada daqui além dos modelos — o acoplamento fica mínimo.
"""

from collections.abc import AsyncGenerator
from typing import Protocol

from app.domain.llm import ChatRequest, ChatResponse, StreamEvent
from app.domain.rate_limit import RateLimitDecision


class LLMProvider(Protocol):
    @property
    def name(self) -> str:
        """Identificador do provedor (ex.: ``"anthropic"``), usado em logs e respostas."""
        ...

    async def chat(self, request: ChatRequest) -> ChatResponse:
        """Envia a conversa e devolve a resposta completa (sem streaming)."""
        ...

    def stream(self, request: ChatRequest) -> AsyncGenerator[StreamEvent, None]:
        """Envia a conversa e devolve a resposta aos poucos, conforme é gerada.

        Contrato: zero ou mais ``TextDelta`` seguidos de exatamente um ``StreamCompleted``, cujo
        ``response.content`` é a concatenação dos deltas. Implementações são *async generators*
        (``async def`` com ``yield``). Devolver ``AsyncGenerator`` (e não só ``AsyncIterator``)
        garante ``aclose()``: quem consome pode encerrar o stream no meio e liberar a conexão.
        """
        ...

    async def aclose(self) -> None:
        """Libera recursos (conexões HTTP). Chamado no shutdown da aplicação."""
        ...


class Cache(Protocol):
    """Armazenamento chave → valor (texto) com expiração. Implementações: memória, Redis.

    Falhas de acesso levantam ``CacheUnavailableError``; quem usa decide se segue sem cache.
    """

    async def get(self, key: str) -> str | None:
        """O valor da chave, ou ``None`` se não existir (ou tiver expirado)."""
        ...

    async def set(self, key: str, value: str, *, ttl_seconds: int) -> None:
        """Grava o valor; ele expira sozinho depois de ``ttl_seconds``."""
        ...

    async def ping(self) -> bool:
        """O cache está acessível? Usado pelo health check de readiness."""
        ...

    async def aclose(self) -> None: ...


class RateLimiter(Protocol):
    """Conta requisições por chave (ex.: cliente) numa janela de tempo e decide se passam."""

    async def hit(self, key: str, *, limit: int, window_seconds: int) -> RateLimitDecision:
        """Registra uma requisição para ``key`` e diz se ela está dentro do limite."""
        ...

    async def aclose(self) -> None: ...
