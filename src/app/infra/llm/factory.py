"""Escolhe, constrói e compõe o provider de LLM a partir da configuração.

É o único lugar que conhece *todos* os adapters e decorators. A composição final é::

    RetryingLLMProvider( <adapter: anthropic | openai | fake> )

Adicionar um provider novo = criar o adapter e registrar em ``build_base_provider``; nenhum
service ou rota muda.
"""

from app.core.config import LLMProviderName, LLMSettings
from app.domain.ports import LLMProvider
from app.infra.llm.anthropic_provider import AnthropicProvider
from app.infra.llm.fake import FakeLLMProvider
from app.infra.llm.openai_provider import OpenAIProvider
from app.infra.llm.retrying import RetryingLLMProvider


class ProviderNotAvailableError(RuntimeError):
    """Erro de configuração: o provider pedido não pode ser construído."""


def build_llm_provider(settings: LLMSettings) -> LLMProvider:
    """O provider que a aplicação usa: o adapter configurado, embrulhado nos decorators."""
    provider = build_base_provider(settings.default_provider, settings)
    if settings.retry_max_attempts > 1:
        provider = RetryingLLMProvider(
            provider,
            max_attempts=settings.retry_max_attempts,
            initial_delay_seconds=settings.retry_initial_delay_seconds,
            max_delay_seconds=settings.retry_max_delay_seconds,
        )
    return provider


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
