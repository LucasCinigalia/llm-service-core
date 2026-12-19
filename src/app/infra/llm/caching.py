"""Decorator de cache de respostas para qualquer ``LLMProvider``.

Mesma pergunta (mesmo request) → mesma resposta, sem chamar o provider: zero custo e latência
de milissegundos. Fica por FORA de retry e fallback: ``Caching(Fallback(Retrying(...)))``.

Quando cachear (D-027):
- **só requests sem ferramentas** — num loop de tools a resposta depende de dados externos
  (o status de um pedido muda) e as ferramentas podem ter efeitos (cancelar um pedido);
- **só respostas completas** (``END_TURN``/``STOP_SEQUENCE``) — nada cortado, recusado ou
  pedindo ferramentas;
- **streaming não usa cache** (passa direto) — mantém o escopo pequeno;
- o critério "só com temperature=0" não serve: o Claude nem aceita ``temperature``, e nenhum
  modelo é determinístico de fato. O cache é uma ESCOLHA de produto (``CACHE__BACKEND``): ideal
  para classificação/extração repetidas, ruim para conversa criativa.

Se o cache falhar, segue sem ele (*fail open*): cache é otimização, nunca motivo de erro.
"""

import hashlib
from collections.abc import AsyncGenerator

from app.core.errors import CacheUnavailableError
from app.core.logging import get_logger
from app.domain.llm import ChatRequest, ChatResponse, StopReason, StreamEvent
from app.domain.ports import Cache, LLMProvider

logger = get_logger(__name__)

_STORABLE = {StopReason.END_TURN, StopReason.STOP_SEQUENCE}


class CachingLLMProvider:
    def __init__(
        self,
        inner: LLMProvider,
        cache: Cache,
        *,
        ttl_seconds: int,
        key_prefix: str = "llm-cache:v1:",
        namespace: str = "",
    ) -> None:
        self._inner = inner
        self._cache = cache
        self._ttl_seconds = ttl_seconds
        self._key_prefix = key_prefix
        # Configuração que muda a resposta sem aparecer no request (providers, modelos padrão,
        # effort): entra na chave, então mudar a configuração não serve respostas antigas.
        self._namespace = namespace

    @property
    def inner(self) -> LLMProvider:
        return self._inner

    @property
    def name(self) -> str:
        return self._inner.name

    def cache_key(self, request: ChatRequest) -> str:
        # hashlib, e não hash(): o hash() do Python muda a cada processo (PYTHONHASHSEED), então
        # duas réplicas — ou a mesma depois de reiniciar — gerariam chaves diferentes.
        # prompt_ref fica fora: é metadado e não muda o que é enviado ao modelo.
        payload = self._namespace + "\n" + request.model_dump_json(exclude={"prompt_ref"})
        return self._key_prefix + hashlib.sha256(payload.encode()).hexdigest()

    async def chat(self, request: ChatRequest) -> ChatResponse:
        if request.tools:
            return await self._inner.chat(request)

        key = self.cache_key(request)
        cached = await self._read(key)
        if cached is not None:
            logger.info("llm_cache_hit", key=key[-12:])
            return cached

        response = await self._inner.chat(request)
        if response.stop_reason in _STORABLE and not response.tool_calls:
            await self._write(key, response)
        return response

    async def stream(self, request: ChatRequest) -> AsyncGenerator[StreamEvent, None]:
        async for event in self._inner.stream(request):
            yield event

    async def aclose(self) -> None:
        # O cache é compartilhado (health check, outros usos) e fechado pela aplicação.
        await self._inner.aclose()

    async def _read(self, key: str) -> ChatResponse | None:
        try:
            raw = await self._cache.get(key)
        except CacheUnavailableError:
            logger.warning("llm_cache_unavailable", operation="get")
            return None
        if raw is None:
            return None
        return ChatResponse.model_validate_json(raw).model_copy(update={"cache_hit": True})

    async def _write(self, key: str, response: ChatResponse) -> None:
        try:
            # Sem o custo: ele é calculado pelo ChatService (e é zero num acerto de cache).
            # Sem campos calculados (total_tokens): eles são SAÍDA; na leitura, extra="forbid"
            # os rejeitaria e o cache nunca acertaria.
            value = response.model_copy(update={"cost": None}).model_dump_json(
                exclude_computed_fields=True
            )
            await self._cache.set(key, value, ttl_seconds=self._ttl_seconds)
        except CacheUnavailableError:
            logger.warning("llm_cache_unavailable", operation="set")
