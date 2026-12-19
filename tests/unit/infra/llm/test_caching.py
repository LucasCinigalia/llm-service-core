import pytest

from app.core.errors import CacheUnavailableError
from app.domain.llm import (
    ChatRequest,
    ChatResponse,
    Message,
    PromptRef,
    Role,
    StopReason,
    StreamCompleted,
    ToolSpec,
    Usage,
)
from app.domain.ports import LLMProvider
from app.infra.cache.memory import InMemoryCache
from app.infra.llm.caching import CachingLLMProvider
from app.infra.llm.fake import FakeLLMProvider


def request(text: str = "Classifique: cobrança duplicada", **kwargs: object) -> ChatRequest:
    return ChatRequest(messages=(Message(role=Role.USER, content=text),), **kwargs)


def wrap(
    fake: FakeLLMProvider, cache: InMemoryCache | None = None, **kwargs: str
) -> CachingLLMProvider:
    return CachingLLMProvider(fake, cache or InMemoryCache(), ttl_seconds=60, **kwargs)


def test_is_a_transparent_llm_provider() -> None:
    provider: LLMProvider = wrap(FakeLLMProvider(name="anthropic"))  # checado pelo mypy

    assert provider.name == "anthropic"


async def test_second_identical_request_is_served_from_cache() -> None:
    fake = FakeLLMProvider(["billing", "nunca usado"])
    provider = wrap(fake)

    first = await provider.chat(request())
    second = await provider.chat(request())

    assert len(fake.requests) == 1  # o provider só foi chamado uma vez
    assert (first.cache_hit, second.cache_hit) == (False, True)
    assert second.content == first.content == "billing"


async def test_different_requests_do_not_share_entries() -> None:
    fake = FakeLLMProvider(["a", "b"])
    provider = wrap(fake)

    await provider.chat(request("pergunta 1"))
    response = await provider.chat(request("pergunta 2"))

    assert response.content == "b"
    assert len(fake.requests) == 2


async def test_prompt_ref_does_not_change_the_key() -> None:
    # Metadado: não muda o que vai para o modelo, logo não deve impedir o acerto.
    provider = wrap(FakeLLMProvider())

    assert provider.cache_key(request(prompt_ref=PromptRef(name="p", version=1))) == (
        provider.cache_key(request())
    )


async def test_namespace_and_prefix_isolate_configurations() -> None:
    base = wrap(FakeLLMProvider(), namespace="anthropic:claude-haiku-5-5")
    other_model = wrap(FakeLLMProvider(), namespace="anthropic:claude-opus-5-5")
    v2 = wrap(FakeLLMProvider(), namespace="anthropic:claude-haiku-5-5", key_prefix="llm:v2:")

    key = base.cache_key(request())
    assert key.startswith("llm-cache:v1:")
    assert len(key.removeprefix("llm-cache:v1:")) == 64  # sha256 em hexadecimal
    assert other_model.cache_key(request()) != key
    assert v2.cache_key(request()) != key


async def test_requests_with_tools_are_never_cached() -> None:
    fake = FakeLLMProvider(["a", "b"])
    provider = wrap(fake)
    tool = ToolSpec(name="get_order", description="Status do pedido.", input_schema="{}")

    await provider.chat(request(tools=(tool,)))
    await provider.chat(request(tools=(tool,)))

    assert len(fake.requests) == 2  # o status de um pedido muda; a ferramenta pode ter efeitos


@pytest.mark.parametrize(
    "stop_reason", [StopReason.MAX_TOKENS, StopReason.CONTENT_FILTER, StopReason.TOOL_USE]
)
async def test_incomplete_responses_are_not_stored(stop_reason: StopReason) -> None:
    incomplete = ChatResponse(
        content="cortad",
        model="fake-model",
        provider="fake",
        stop_reason=stop_reason,
        usage=Usage(input_tokens=1, output_tokens=1),
    )
    fake = FakeLLMProvider([incomplete, "completa"])
    provider = wrap(fake)

    await provider.chat(request())
    second = await provider.chat(request())

    assert second.content == "completa"  # a resposta cortada não ficou no cache
    assert len(fake.requests) == 2


async def test_entries_expire_with_the_ttl() -> None:
    now = [0.0]
    cache = InMemoryCache(clock=lambda: now[0])
    fake = FakeLLMProvider(["antiga", "nova"])
    provider = wrap(fake, cache)

    await provider.chat(request())
    now[0] += 61  # TTL de 60 s
    response = await provider.chat(request())

    assert response.content == "nova"


class BrokenCache(InMemoryCache):
    async def get(self, key: str) -> str | None:
        raise CacheUnavailableError("redis down")

    async def set(self, key: str, value: str, *, ttl_seconds: int) -> None:
        raise CacheUnavailableError("redis down")


async def test_cache_failures_fall_back_to_the_provider() -> None:
    fake = FakeLLMProvider(["resposta"])
    provider = wrap(fake, BrokenCache())

    response = await provider.chat(request())

    assert response.content == "resposta"  # fail open: o usuário nem percebe o Redis fora
    assert response.cache_hit is False


async def test_streaming_bypasses_the_cache() -> None:
    fake = FakeLLMProvider(["um dois", "três quatro"])
    provider = wrap(fake)

    first = [e async for e in provider.stream(request())]
    second = [e async for e in provider.stream(request())]

    assert isinstance(first[-1], StreamCompleted)
    assert isinstance(second[-1], StreamCompleted)
    assert second[-1].response.content == "três quatro"


async def test_cached_entries_round_trip_through_json() -> None:
    # Regressão: total_tokens (campo calculado) gravado no JSON impedia a leitura (extra=forbid).
    cache = InMemoryCache()
    provider = wrap(FakeLLMProvider(["billing"]), cache)

    await provider.chat(request())
    stored = await cache.get(provider.cache_key(request()))

    assert stored is not None
    assert "total_tokens" not in stored
    assert ChatResponse.model_validate_json(stored).content == "billing"
