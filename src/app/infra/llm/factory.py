"""Escolhe, constrói e compõe o provider de LLM a partir da configuração.

É o único lugar que conhece *todos* os adapters e decorators. A composição final é::

    Caching( Fallback( Retrying(principal), Retrying(reserva 1), ... ) )

O cache (se configurado) fica por FORA: um acerto não passa por retry/fallback nem chama
ninguém. Sem LLM__FALLBACK_PROVIDERS não há Fallback; com CACHE__BACKEND=none não há Caching.

Cada provider esgota as próprias retentativas antes de passar a vez ao próximo.

Adicionar um provider novo = criar o adapter e registrar em ``build_base_provider``; nenhum
service ou rota muda.
"""

from app.core.config import CacheSettings, LLMProviderName, LLMSettings
from app.domain.ports import Cache, LLMProvider
from app.infra.llm.anthropic_provider import AnthropicProvider
from app.infra.llm.caching import CachingLLMProvider
from app.infra.llm.fake import FakeLLMProvider
from app.infra.llm.fallback import FallbackLLMProvider
from app.infra.llm.openai_provider import OpenAIProvider
from app.infra.llm.retrying import RetryingLLMProvider


class ProviderNotAvailableError(RuntimeError):
    """Erro de configuração: o provider pedido não pode ser construído."""


def build_llm_provider(
    settings: LLMSettings,
    *,
    cache: Cache | None = None,
    cache_settings: CacheSettings | None = None,
) -> LLMProvider:
    """O provider que a aplicação usa: os adapters configurados, embrulhados nos decorators."""
    chain = [settings.default_provider, *settings.fallback_providers]
    providers = [_with_retry(build_base_provider(name, settings), settings) for name in chain]
    provider = providers[0] if len(providers) == 1 else FallbackLLMProvider(providers)
    if cache is None:
        return provider
    cache_settings = cache_settings or CacheSettings()
    return CachingLLMProvider(
        provider,
        cache,
        ttl_seconds=cache_settings.ttl_seconds,
        key_prefix=cache_settings.key_prefix,
        namespace=_cache_namespace(chain, settings),
    )


def _cache_namespace(chain: list[LLMProviderName], settings: LLMSettings) -> str:
    """O que muda a resposta sem estar no request: providers, modelos padrão e effort."""
    parts = {
        "anthropic": f"anthropic:{settings.anthropic_model}:effort={settings.anthropic_effort}",
        "openai": f"openai:{settings.openai_model}:effort={settings.openai_reasoning_effort}",
        "fake": "fake",
    }
    return "|".join(parts[name] for name in chain)


def _with_retry(provider: LLMProvider, settings: LLMSettings) -> LLMProvider:
    if settings.retry_max_attempts <= 1:
        return provider
    return RetryingLLMProvider(
        provider,
        max_attempts=settings.retry_max_attempts,
        initial_delay_seconds=settings.retry_initial_delay_seconds,
        max_delay_seconds=settings.retry_max_delay_seconds,
    )


def build_base_provider(name: LLMProviderName, settings: LLMSettings) -> LLMProvider:
    """Só o adapter, sem decorators."""
    match name:
        case "fake":
            return FakeLLMProvider()
        case "anthropic":
            if settings.anthropic_api_key is None:  # já validado em LLMSettings; checagem p/ mypy
                msg = "LLM__ANTHROPIC_API_KEY is required for the anthropic provider"
                raise ProviderNotAvailableError(msg)
            return AnthropicProvider(
                api_key=settings.anthropic_api_key.get_secret_value(),
                model=settings.anthropic_model,
                effort=settings.anthropic_effort,
                timeout_seconds=settings.request_timeout_seconds,
                max_retries=settings.sdk_max_retries,
                refusal_fallback=settings.anthropic_refusal_fallback,
            )
        case "openai":
            # Já validados em LLMSettings; a checagem aqui é para o mypy (tipos opcionais).
            if settings.openai_api_key is None or not settings.openai_model:
                msg = "LLM__OPENAI_API_KEY and LLM__OPENAI_MODEL are required for openai"
                raise ProviderNotAvailableError(msg)
            return OpenAIProvider(
                api_key=settings.openai_api_key.get_secret_value(),
                model=settings.openai_model,
                base_url=settings.openai_base_url,
                reasoning_effort=settings.openai_reasoning_effort,
                timeout_seconds=settings.request_timeout_seconds,
                max_retries=settings.sdk_max_retries,
            )
