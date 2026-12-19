import pytest
from pydantic import SecretStr

from app.core.config import LLMSettings
from app.domain.llm import ChatRequest, Message, Role
from app.infra.cache.memory import InMemoryCache
from app.infra.llm.anthropic_provider import AnthropicProvider
from app.infra.llm.caching import CachingLLMProvider
from app.infra.llm.factory import (
    ProviderNotAvailableError,
    build_base_provider,
    build_llm_provider,
)
from app.infra.llm.fake import FakeLLMProvider
from app.infra.llm.fallback import FallbackLLMProvider
from app.infra.llm.openai_provider import OpenAIProvider
from app.infra.llm.retrying import RetryingLLMProvider


def test_builds_fake_provider_by_default_wrapped_in_retry() -> None:
    provider = build_llm_provider(LLMSettings())

    assert isinstance(provider, RetryingLLMProvider)
    assert isinstance(provider.inner, FakeLLMProvider)


def test_retry_can_be_disabled() -> None:
    provider = build_llm_provider(LLMSettings(retry_max_attempts=1))

    assert isinstance(provider, FakeLLMProvider)


async def test_builds_anthropic_provider_when_configured() -> None:
    settings = LLMSettings(default_provider="anthropic", anthropic_api_key=SecretStr("sk-ant"))

    provider = build_base_provider("anthropic", settings)

    assert isinstance(provider, AnthropicProvider)
    await provider.aclose()


async def test_builds_openai_provider_when_configured() -> None:
    settings = LLMSettings(
        default_provider="openai", openai_api_key=SecretStr("sk"), openai_model="gpt-test"
    )

    provider = build_base_provider("openai", settings)

    assert isinstance(provider, OpenAIProvider)
    await provider.aclose()


def test_factory_double_checks_required_openai_settings() -> None:
    # model_construct pula a validação: simula settings montadas sem passar pelo validator.
    settings = LLMSettings.model_construct(default_provider="openai", openai_api_key=None)

    with pytest.raises(ProviderNotAvailableError, match="LLM__OPENAI_MODEL"):
        build_llm_provider(settings)


async def test_composes_fallback_of_retrying_providers() -> None:
    settings = LLMSettings(
        default_provider="anthropic",
        anthropic_api_key=SecretStr("sk-ant"),
        openai_api_key=SecretStr("sk-oai"),
        fallback_providers=["openai"],
    )

    provider = build_llm_provider(settings)

    # Fallback( Retrying(anthropic), Retrying(openai) )
    assert isinstance(provider, FallbackLLMProvider)
    primary, backup = provider.providers
    assert isinstance(primary, RetryingLLMProvider)
    assert isinstance(primary.inner, AnthropicProvider)
    assert isinstance(backup, RetryingLLMProvider)
    assert isinstance(backup.inner, OpenAIProvider)
    assert provider.name == "fallback(anthropic,openai)"
    await provider.aclose()


async def test_wraps_everything_in_the_cache_when_one_is_given() -> None:
    settings = LLMSettings(
        default_provider="anthropic",
        anthropic_api_key=SecretStr("sk-ant"),
        anthropic_effort="low",
    )

    provider = build_llm_provider(settings, cache=InMemoryCache())

    # Caching( Retrying(anthropic) )
    assert isinstance(provider, CachingLLMProvider)
    assert isinstance(provider.inner, RetryingLLMProvider)
    assert isinstance(provider.inner.inner, AnthropicProvider)
    await provider.aclose()


def test_cache_namespace_follows_the_configuration() -> None:
    def key_for(**overrides: object) -> str:
        settings = LLMSettings(
            default_provider="anthropic", anthropic_api_key=SecretStr("sk-ant"), **overrides
        )
        provider = build_llm_provider(settings, cache=InMemoryCache())
        assert isinstance(provider, CachingLLMProvider)
        return provider.cache_key(ChatRequest(messages=(Message(role=Role.USER, content="x"),)))

    # Trocar o modelo/effort padrão não pode servir respostas geradas com a configuração antiga.
    assert key_for() == key_for()
    assert key_for() != key_for(anthropic_effort="high")
