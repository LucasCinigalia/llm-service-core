import pytest

from app.core.errors import (
    LLMConfigurationError,
    LLMRateLimitError,
    LLMRequestRejectedError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from app.domain.llm import ChatRequest, Message, Role, StreamCompleted
from app.domain.ports import LLMProvider
from app.infra.llm.fake import FailMidStream, FakeLLMProvider
from app.infra.llm.fallback import FallbackLLMProvider
from stream_helpers import drain_texts

REQUEST = ChatRequest(messages=(Message(role=Role.USER, content="oi"),))


@pytest.fixture
def primary() -> FakeLLMProvider:
    return FakeLLMProvider(name="anthropic", model="claude-haiku-5-5")


@pytest.fixture
def backup() -> FakeLLMProvider:
    return FakeLLMProvider(name="openai", model="gpt-6-luna")


@pytest.fixture
def provider(primary: FakeLLMProvider, backup: FakeLLMProvider) -> FallbackLLMProvider:
    return FallbackLLMProvider([primary, backup])


def test_is_an_llm_provider_named_after_its_chain(provider: FallbackLLMProvider) -> None:
    as_port: LLMProvider = provider  # checado pelo mypy

    assert as_port.name == "fallback(anthropic,openai)"


def test_needs_at_least_two_providers(primary: FakeLLMProvider) -> None:
    with pytest.raises(ValueError, match="two providers"):
        FallbackLLMProvider([primary])


async def test_uses_only_the_primary_when_it_works(
    provider: FallbackLLMProvider, backup: FakeLLMProvider
) -> None:
    response = await provider.chat(REQUEST)

    assert response.provider == "anthropic"
    assert backup.requests == []


@pytest.mark.parametrize(
    "error",
    [LLMUnavailableError("529"), LLMRateLimitError("429"), LLMTimeoutError("slow")],
)
async def test_falls_back_on_transient_errors(
    provider: FallbackLLMProvider,
    primary: FakeLLMProvider,
    backup: FakeLLMProvider,
    error: Exception,
) -> None:
    primary.enqueue(error)

    response = await provider.chat(REQUEST)

    assert response.provider == "openai"  # quem de fato respondeu
    assert len(primary.requests) == len(backup.requests) == 1


@pytest.mark.parametrize(
    "error", [LLMConfigurationError("bad key"), LLMRequestRejectedError("too long")]
)
async def test_does_not_fall_back_on_permanent_errors(
    provider: FallbackLLMProvider,
    primary: FakeLLMProvider,
    backup: FakeLLMProvider,
    error: Exception,
) -> None:
    primary.enqueue(error)

    with pytest.raises(type(error)):
        await provider.chat(REQUEST)

    # Request inválido falharia igual no reserva; chave errada precisa aparecer, não ser mascarada.
    assert backup.requests == []


async def test_backup_does_not_receive_the_primary_model_name(
    provider: FallbackLLMProvider, primary: FakeLLMProvider, backup: FakeLLMProvider
) -> None:
    primary.enqueue(LLMUnavailableError("529"))

    response = await provider.chat(REQUEST.model_copy(update={"model": "claude-sonnet-5-5"}))

    assert primary.requests[0].model == "claude-sonnet-5-5"
    assert backup.requests[0].model is None  # "claude-sonnet-5-5" não existe na OpenAI
    assert response.model == "gpt-6-luna"  # o reserva usou o modelo configurado dele


async def test_raises_the_last_error_when_every_provider_fails(
    provider: FallbackLLMProvider, primary: FakeLLMProvider, backup: FakeLLMProvider
) -> None:
    primary.enqueue(LLMUnavailableError("anthropic fora"))
    backup.enqueue(LLMRateLimitError("openai limitando"))

    with pytest.raises(LLMRateLimitError, match="openai limitando"):
        await provider.chat(REQUEST)


async def test_tries_providers_in_order(primary: FakeLLMProvider) -> None:
    second = FakeLLMProvider([LLMUnavailableError("down")], name="second")
    third = FakeLLMProvider(name="third")
    primary.enqueue(LLMUnavailableError("down"))

    response = await FallbackLLMProvider([primary, second, third]).chat(REQUEST)

    assert response.provider == "third"


# --- Streaming --------------------------------------------------------------------------------


async def test_stream_falls_back_before_the_first_event(
    provider: FallbackLLMProvider, primary: FakeLLMProvider
) -> None:
    primary.enqueue(LLMUnavailableError("529"))

    events = [event async for event in provider.stream(REQUEST)]

    assert isinstance(events[-1], StreamCompleted)
    assert events[-1].response.provider == "openai"


async def test_stream_does_not_fall_back_after_text_was_delivered(
    provider: FallbackLLMProvider, primary: FakeLLMProvider, backup: FakeLLMProvider
) -> None:
    primary.enqueue(FailMidStream(LLMUnavailableError("caiu no meio"), after_chunks=1))
    received: list[str] = []

    with pytest.raises(LLMUnavailableError, match="caiu no meio"):
        await drain_texts(provider.stream(REQUEST), into=received)

    assert len(received) == 1
    assert backup.requests == []  # trocar agora misturaria duas respostas diferentes


async def test_abandoning_the_stream_closes_the_backup_stream(
    provider: FallbackLLMProvider, primary: FakeLLMProvider, backup: FakeLLMProvider
) -> None:
    primary.enqueue(LLMUnavailableError("529"))
    backup.enqueue("uma resposta longa do reserva")

    stream = provider.stream(REQUEST)
    await anext(stream)
    await stream.aclose()  # o cliente desconectou depois do fallback

    assert backup.aborted_streams == 1  # o stream ativo (do reserva) foi fechado


async def test_aclose_closes_every_provider() -> None:
    closed: list[str] = []

    class ClosingSpy(FakeLLMProvider):
        async def aclose(self) -> None:
            closed.append(self.name)
            if self.name == "a":
                raise RuntimeError("falhou ao fechar")  # não impede os outros

    await FallbackLLMProvider(
        [ClosingSpy(name="a"), ClosingSpy(name="b"), ClosingSpy(name="c")]
    ).aclose()

    assert closed == ["a", "b", "c"]
