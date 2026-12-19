import pytest

from app.core.config import LLMSettings
from app.core.errors import ExternalServiceError
from app.domain.llm import (
    ChatRequest,
    ChatResponse,
    Message,
    Role,
    StopReason,
    StreamCompleted,
    Usage,
)
from app.infra.llm.fake import FakeLLMProvider
from app.services.chat import ChatService


def make_request(**kwargs: object) -> ChatRequest:
    return ChatRequest(messages=(Message(role=Role.USER, content="oi"),), **kwargs)


@pytest.fixture
def fake() -> FakeLLMProvider:
    return FakeLLMProvider()


@pytest.fixture
def service(fake: FakeLLMProvider) -> ChatService:
    return ChatService(fake, LLMSettings(max_output_tokens=256))


async def test_returns_the_provider_response(service: ChatService) -> None:
    response = await service.chat(make_request())

    assert response.content == "[fake] oi"


async def test_applies_default_max_output_tokens_from_settings(
    service: ChatService, fake: FakeLLMProvider
) -> None:
    await service.chat(make_request())

    [sent] = fake.requests
    assert sent.max_output_tokens == 256


async def test_keeps_max_output_tokens_chosen_by_the_caller(
    service: ChatService, fake: FakeLLMProvider
) -> None:
    await service.chat(make_request(max_output_tokens=50))

    [sent] = fake.requests
    assert sent.max_output_tokens == 50


async def test_does_not_mutate_the_callers_request(
    service: ChatService, fake: FakeLLMProvider
) -> None:
    original = make_request()

    await service.chat(original)

    assert original.max_output_tokens is None
    assert fake.requests[0] is not original


async def test_propagates_provider_errors(service: ChatService, fake: FakeLLMProvider) -> None:
    fake.enqueue(ExternalServiceError("provider down"))

    with pytest.raises(ExternalServiceError, match="provider down"):
        await service.chat(make_request())


# --- Streaming --------------------------------------------------------------------------------


async def test_stream_applies_defaults_and_forwards_events(
    service: ChatService, fake: FakeLLMProvider
) -> None:
    fake.enqueue("um dois")

    events = [event async for event in service.stream(make_request())]

    assert [type(e).__name__ for e in events] == ["TextDelta", "TextDelta", "StreamCompleted"]
    assert fake.requests[0].max_output_tokens == 256


async def test_abandoning_the_stream_closes_the_provider_stream(
    service: ChatService, fake: FakeLLMProvider
) -> None:
    fake.enqueue("uma resposta longa que ninguém vai ler até o fim")

    stream = service.stream(make_request())
    await anext(stream)
    await stream.aclose()  # ex.: o cliente HTTP desconectou

    assert fake.aborted_streams == 1  # o provider foi avisado — e pararia de gerar tokens


async def test_stream_propagates_provider_errors(
    service: ChatService, fake: FakeLLMProvider
) -> None:
    fake.enqueue(ExternalServiceError("down"))

    with pytest.raises(ExternalServiceError):
        _ = [event async for event in service.stream(make_request())]


# --- Custo ------------------------------------------------------------------------------------


async def test_attaches_cost_for_models_with_a_price() -> None:
    service = ChatService(FakeLLMProvider(model="claude-haiku-5-5"), LLMSettings())

    response = await service.chat(make_request())

    assert response.cost is not None
    assert response.cost.total_usd > 0


async def test_cost_is_none_for_models_without_a_price() -> None:
    service = ChatService(FakeLLMProvider(model="modelo-sem-preco"), LLMSettings())

    response = await service.chat(make_request())

    assert response.cost is None


async def test_stream_completed_event_carries_the_cost() -> None:
    service = ChatService(FakeLLMProvider(model="claude-haiku-5-5"), LLMSettings())

    *_, completed = [event async for event in service.stream(make_request())]

    assert isinstance(completed, StreamCompleted)
    assert completed.response.cost is not None


async def test_cache_hits_cost_nothing() -> None:
    cached = ChatResponse(
        content="billing",
        model="claude-haiku-5-5",
        provider="anthropic",
        stop_reason=StopReason.END_TURN,
        usage=Usage(input_tokens=5000, output_tokens=500),
        cache_hit=True,
    )
    service = ChatService(FakeLLMProvider([cached]), LLMSettings())

    response = await service.chat(make_request())

    assert response.cost is not None
    assert response.cost.total_usd == 0  # os tokens são da chamada original; agora, nada pago
    assert response.usage.input_tokens == 5000
