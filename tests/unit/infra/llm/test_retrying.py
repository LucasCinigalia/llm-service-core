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
from app.infra.llm.retrying import Jitter, RetryingLLMProvider, full_jitter
from stream_helpers import drain_texts

REQUEST = ChatRequest(messages=(Message(role=Role.USER, content="oi"),))


class SleepRecorder:
    """Substitui o asyncio.sleep: registra quanto o retry esperaria, sem esperar."""

    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)


@pytest.fixture
def sleeps() -> SleepRecorder:
    return SleepRecorder()


def no_jitter(backoff: float) -> float:
    """Jitter determinístico: sempre o backoff "cheio"."""
    return backoff


def wrap(
    fake: FakeLLMProvider, sleeps: SleepRecorder, jitter: Jitter = full_jitter, **kwargs: float
) -> RetryingLLMProvider:
    return RetryingLLMProvider(
        fake,
        max_attempts=int(kwargs.pop("max_attempts", 3)),
        initial_delay_seconds=kwargs.pop("initial", 1.0),
        max_delay_seconds=kwargs.pop("max_delay", 20.0),
        sleep=sleeps,
        jitter=jitter,
    )


def test_is_a_transparent_llm_provider(sleeps: SleepRecorder) -> None:
    fake = FakeLLMProvider(name="anthropic")
    provider: LLMProvider = wrap(fake, sleeps)  # checado pelo mypy

    assert provider.name == "anthropic"


async def test_retries_transient_errors_until_success(sleeps: SleepRecorder) -> None:
    fake = FakeLLMProvider([LLMUnavailableError("529"), LLMTimeoutError("slow"), "ok"])

    response = await wrap(fake, sleeps).chat(REQUEST)

    assert response.content == "ok"
    assert len(fake.requests) == 3
    assert len(sleeps.delays) == 2


@pytest.mark.parametrize(
    "error", [LLMConfigurationError("bad key"), LLMRequestRejectedError("too long")]
)
async def test_does_not_retry_permanent_errors(sleeps: SleepRecorder, error: Exception) -> None:
    fake = FakeLLMProvider([error, "never reached"])

    with pytest.raises(type(error)):
        await wrap(fake, sleeps).chat(REQUEST)

    assert len(fake.requests) == 1  # tentar de novo só gastaria tempo e dinheiro
    assert sleeps.delays == []


async def test_gives_up_after_max_attempts_raising_the_original_error(
    sleeps: SleepRecorder,
) -> None:
    fake = FakeLLMProvider([LLMUnavailableError(f"falha {i}") for i in range(5)])

    with pytest.raises(LLMUnavailableError, match="falha 2"):  # o último erro, não um RetryError
        await wrap(fake, sleeps, max_attempts=3).chat(REQUEST)

    assert len(fake.requests) == 3


async def test_backoff_grows_exponentially_up_to_the_cap(sleeps: SleepRecorder) -> None:
    fake = FakeLLMProvider([LLMUnavailableError("x") for _ in range(6)])
    provider = wrap(fake, sleeps, no_jitter, max_attempts=6, initial=1.0, max_delay=5.0)

    with pytest.raises(LLMUnavailableError):
        await provider.chat(REQUEST)

    assert sleeps.delays == [1.0, 2.0, 4.0, 5.0, 5.0]


async def test_jitter_keeps_delays_within_the_backoff(sleeps: SleepRecorder) -> None:
    fake = FakeLLMProvider([LLMUnavailableError("x") for _ in range(4)])

    with pytest.raises(LLMUnavailableError):
        await wrap(fake, sleeps, max_attempts=4, initial=1.0).chat(REQUEST)

    for attempt, delay in enumerate(sleeps.delays, start=1):
        assert 0 <= delay <= 2 ** (attempt - 1)


async def test_respects_retry_after_from_the_provider(sleeps: SleepRecorder) -> None:
    fake = FakeLLMProvider([LLMRateLimitError("429", retry_after_seconds=7.0), "ok"])

    await wrap(fake, sleeps, lambda _backoff: 0.0).chat(REQUEST)

    assert sleeps.delays == [7.0]  # esperou o que o provedor pediu, não o backoff (0 s)


async def test_retry_after_is_capped_by_max_delay(sleeps: SleepRecorder) -> None:
    fake = FakeLLMProvider([LLMRateLimitError("429", retry_after_seconds=600.0), "ok"])

    await wrap(fake, sleeps, max_delay=20.0).chat(REQUEST)

    assert sleeps.delays == [20.0]


# --- Streaming --------------------------------------------------------------------------------


async def test_stream_retries_failures_before_the_first_event(sleeps: SleepRecorder) -> None:
    fake = FakeLLMProvider([LLMUnavailableError("529"), "um dois"])

    events = [event async for event in wrap(fake, sleeps).stream(REQUEST)]

    assert isinstance(events[-1], StreamCompleted)
    assert events[-1].response.content == "um dois"
    assert len(fake.requests) == 2


async def test_stream_does_not_retry_after_text_was_delivered(sleeps: SleepRecorder) -> None:
    fake = FakeLLMProvider(
        [FailMidStream(LLMUnavailableError("caiu no meio"), after_chunks=1), "nunca"]
    )
    received: list[str] = []

    with pytest.raises(LLMUnavailableError, match="caiu no meio"):
        await drain_texts(wrap(fake, sleeps).stream(REQUEST), into=received)

    assert len(received) == 1  # o texto parcial já tinha sido entregue
    assert len(fake.requests) == 1  # repetir duplicaria a resposta para quem está lendo
    assert sleeps.delays == []


async def test_abandoning_the_stream_closes_the_inner_stream(sleeps: SleepRecorder) -> None:
    fake = FakeLLMProvider(["uma resposta longa"])

    stream = wrap(fake, sleeps).stream(REQUEST)
    await anext(stream)
    await stream.aclose()

    assert fake.aborted_streams == 1


async def test_aclose_is_delegated(sleeps: SleepRecorder) -> None:
    class ClosingSpy(FakeLLMProvider):
        closed = False

        async def aclose(self) -> None:
            self.closed = True

    fake = ClosingSpy()

    await wrap(fake, sleeps).aclose()

    assert fake.closed


def test_full_jitter_stays_within_bounds() -> None:
    assert all(0 <= full_jitter(4.0) <= 4.0 for _ in range(200))
