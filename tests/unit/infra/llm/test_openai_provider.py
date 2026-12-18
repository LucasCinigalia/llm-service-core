"""Testes do adapter da OpenAI, sem rede e sem chave de API (ver ``tests/http_mock.py``)."""

import json
from collections.abc import AsyncIterator, Callable
from typing import Any

import pytest
from pydantic import BaseModel

from app.core.errors import (
    AppError,
    LLMConfigurationError,
    LLMProviderError,
    LLMRateLimitError,
    LLMRequestRejectedError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from app.domain.llm import (
    ChatRequest,
    Message,
    OutputSchema,
    ProviderState,
    Role,
    StopReason,
    StreamCompleted,
    TextDelta,
    ToolCall,
    ToolResult,
    ToolSpec,
)
from app.domain.ports import LLMProvider
from app.infra.llm.openai_provider import OpenAIProvider, _to_strict_schema
from http_mock import (
    Handler,
    Recorder,
    json_response,
    raise_connection_error,
    raise_timeout,
    sse_response,
)

ProviderFactory = Callable[..., tuple[OpenAIProvider, Recorder]]


def completion_json(
    *, content: str | None = "Olá! Como posso ajudar?", **overrides: Any
) -> dict[str, Any]:
    """Uma resposta da API Chat Completions, no formato que a OpenAI devolve."""
    choice: dict[str, Any] = {
        "index": 0,
        "message": {"role": "assistant", "content": content, "refusal": None},
        "finish_reason": overrides.pop("finish_reason", "stop"),
    }
    if "refusal" in overrides:
        choice["message"]["refusal"] = overrides.pop("refusal")
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1_700_000_000,
        "model": "gpt-test-2026-01-01",
        "choices": [choice],
        "usage": {"prompt_tokens": 18, "completion_tokens": 7, "total_tokens": 25},
        **overrides,
    }


def error_json(error_type: str, message: str = "boom") -> dict[str, Any]:
    return {"error": {"message": message, "type": error_type, "param": None, "code": None}}


@pytest.fixture
async def provider_factory() -> AsyncIterator[ProviderFactory]:
    created: list[OpenAIProvider] = []

    def factory(handler: Handler, **kwargs: Any) -> tuple[OpenAIProvider, Recorder]:
        recorder = Recorder(handler)
        provider = OpenAIProvider(
            api_key="sk-openai-test",
            model="gpt-test",
            timeout_seconds=5,
            max_retries=0,
            http_client=recorder.client(),
            **kwargs,
        )
        created.append(provider)
        return provider, recorder

    yield factory
    for provider in created:
        await provider.aclose()


def ok(**overrides: Any) -> Handler:
    return json_response(200, completion_json(**overrides))


def make_request(**kwargs: Any) -> ChatRequest:
    default_messages = (
        Message(role=Role.USER, content="Oi"),
        Message(role=Role.ASSISTANT, content="Olá!"),
        Message(role=Role.USER, content="Explique RAG."),
    )
    return ChatRequest(
        messages=kwargs.pop("messages", default_messages),
        max_output_tokens=kwargs.pop("max_output_tokens", 1000),
        **kwargs,
    )


async def test_satisfies_the_llm_provider_port(provider_factory: ProviderFactory) -> None:
    provider: LLMProvider
    provider, _ = provider_factory(ok())

    assert provider.name == "openai"


# --- Domínio → requisição da API --------------------------------------------------------------


async def test_translates_domain_request_into_chat_completions_call(
    provider_factory: ProviderFactory,
) -> None:
    provider, recorder = provider_factory(ok())

    await provider.chat(make_request(system="Seja conciso.", temperature=0.2))

    [http_request] = recorder.requests
    assert http_request.url.path == "/v1/chat/completions"
    assert http_request.headers["authorization"] == "Bearer sk-openai-test"
    assert recorder.last_body["model"] == "gpt-test"
    assert recorder.last_body["max_completion_tokens"] == 1000
    assert recorder.last_body["temperature"] == 0.2
    # O system prompt vira a PRIMEIRA mensagem — na Anthropic ele é um campo separado.
    assert recorder.last_body["messages"] == [
        {"role": "system", "content": "Seja conciso."},
        {"role": "user", "content": "Oi"},
        {"role": "assistant", "content": "Olá!"},
        {"role": "user", "content": "Explique RAG."},
    ]


async def test_omits_optional_fields_that_were_not_set(provider_factory: ProviderFactory) -> None:
    provider, recorder = provider_factory(ok())

    await provider.chat(make_request())

    body = recorder.last_body
    assert body["messages"][0]["role"] == "user"  # sem system prompt, sem mensagem de system
    assert "temperature" not in body
    assert "reasoning_effort" not in body


async def test_sends_configured_reasoning_effort(provider_factory: ProviderFactory) -> None:
    provider, recorder = provider_factory(ok(), reasoning_effort="low")

    await provider.chat(make_request())

    assert recorder.last_body["reasoning_effort"] == "low"


async def test_custom_base_url_targets_openai_compatible_servers(
    provider_factory: ProviderFactory,
) -> None:
    # Ex.: Ollama, vLLM, Azure OpenAI — mesma API, outro endereço.
    provider, recorder = provider_factory(ok(), base_url="http://localhost:11434/v1")

    await provider.chat(make_request())

    assert str(recorder.requests[-1].url) == "http://localhost:11434/v1/chat/completions"


# --- Resposta da API → domínio --------------------------------------------------------------


async def test_translates_response_into_domain(provider_factory: ProviderFactory) -> None:
    provider, _ = provider_factory(ok())

    response = await provider.chat(make_request())

    assert response.content == "Olá! Como posso ajudar?"
    assert response.provider == "openai"
    assert response.model == "gpt-test-2026-01-01"  # o modelo exato que respondeu
    assert response.stop_reason is StopReason.END_TURN
    assert response.usage.input_tokens == 18
    assert response.usage.output_tokens == 7


@pytest.mark.parametrize(
    ("finish_reason", "expected"),
    [
        ("stop", StopReason.END_TURN),
        ("length", StopReason.MAX_TOKENS),
        ("content_filter", StopReason.CONTENT_FILTER),
    ],
)
async def test_maps_finish_reasons(
    provider_factory: ProviderFactory, finish_reason: str, expected: StopReason
) -> None:
    provider, _ = provider_factory(ok(finish_reason=finish_reason))

    response = await provider.chat(make_request())

    assert response.stop_reason is expected


async def test_explicit_refusal_maps_to_content_filter(provider_factory: ProviderFactory) -> None:
    provider, _ = provider_factory(ok(content=None, refusal="I can't help with that."))

    response = await provider.chat(make_request())

    assert response.stop_reason is StopReason.CONTENT_FILTER
    assert response.content == ""


async def test_unexpected_finish_reason_is_a_provider_error(
    provider_factory: ProviderFactory,
) -> None:
    provider, _ = provider_factory(ok(finish_reason="function_call"))

    with pytest.raises(LLMProviderError, match="function_call"):
        await provider.chat(make_request())


async def test_empty_choices_is_a_provider_error(provider_factory: ProviderFactory) -> None:
    provider, _ = provider_factory(ok(choices=[]))

    with pytest.raises(LLMProviderError, match="no choices"):
        await provider.chat(make_request())


async def test_missing_usage_is_tolerated(provider_factory: ProviderFactory) -> None:
    # Algumas APIs compatíveis com OpenAI não devolvem `usage`.
    provider, _ = provider_factory(ok(usage=None))

    response = await provider.chat(make_request())

    assert response.usage.total_tokens == 0


# --- Exceções do SDK → erros de domínio ---------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "error_type", "expected"),
    [
        (429, "rate_limit_exceeded", LLMRateLimitError),
        (500, "server_error", LLMUnavailableError),
        (503, "server_error", LLMUnavailableError),
        (401, "invalid_api_key", LLMConfigurationError),
        (403, "permission_denied", LLMConfigurationError),
        (404, "model_not_found", LLMConfigurationError),
        (400, "invalid_request_error", LLMRequestRejectedError),
        (422, "invalid_request_error", LLMRequestRejectedError),
    ],
)
async def test_translates_http_errors(
    provider_factory: ProviderFactory,
    status: int,
    error_type: str,
    expected: type[AppError],
) -> None:
    provider, _ = provider_factory(
        json_response(status, error_json(error_type), **{"x-request-id": "req_openai_1"})
    )

    with pytest.raises(expected) as exc_info:
        await provider.chat(make_request())

    assert exc_info.value.details["provider_request_id"] == "req_openai_1"
    assert isinstance(exc_info.value.__cause__, Exception)


async def test_translates_timeouts(provider_factory: ProviderFactory) -> None:
    provider, _ = provider_factory(raise_timeout)

    with pytest.raises(LLMTimeoutError):
        await provider.chat(make_request())


async def test_translates_connection_errors(provider_factory: ProviderFactory) -> None:
    provider, _ = provider_factory(raise_connection_error)

    with pytest.raises(LLMUnavailableError):
        await provider.chat(make_request())


# --- Streaming --------------------------------------------------------------------------------


def chunk(content: str | None = None, finish_reason: str | None = None) -> dict[str, Any]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "created": 1_700_000_000,
        "model": "gpt-test-2026-01-01",
        "choices": [
            {
                "index": 0,
                "delta": {"content": content} if content is not None else {},
                "finish_reason": finish_reason,
            }
        ],
    }


def usage_chunk() -> dict[str, Any]:
    # Com stream_options.include_usage, o último chunk traz os tokens e nenhuma choice.
    return {
        **chunk(),
        "choices": [],
        "usage": {"prompt_tokens": 18, "completion_tokens": 4, "total_tokens": 22},
    }


def stream_of(*texts: str, finish_reason: str = "stop") -> Handler:
    events: list[tuple[str | None, Any]] = [(None, chunk(t)) for t in texts]
    events += [(None, chunk(finish_reason=finish_reason)), (None, usage_chunk()), (None, "[DONE]")]
    return sse_response(events)


async def test_stream_yields_text_deltas_then_completed_response(
    provider_factory: ProviderFactory,
) -> None:
    provider, recorder = provider_factory(stream_of("Olá", "! Tudo", " bem?"))

    events = [event async for event in provider.stream(make_request())]

    *deltas, completed = events
    assert [d.text for d in deltas if isinstance(d, TextDelta)] == ["Olá", "! Tudo", " bem?"]
    assert isinstance(completed, StreamCompleted)
    assert completed.response.content == "Olá! Tudo bem?"
    assert completed.response.model == "gpt-test-2026-01-01"
    assert completed.response.usage.input_tokens == 18
    assert completed.response.usage.output_tokens == 4
    assert recorder.last_body["stream"] is True
    assert recorder.last_body["stream_options"] == {"include_usage": True}


async def test_stream_maps_final_finish_reason(provider_factory: ProviderFactory) -> None:
    provider, _ = provider_factory(stream_of("corta", finish_reason="length"))

    events = [event async for event in provider.stream(make_request())]

    assert isinstance(events[-1], StreamCompleted)
    assert events[-1].response.stop_reason is StopReason.MAX_TOKENS


async def test_stream_errors_before_first_event_are_translated(
    provider_factory: ProviderFactory,
) -> None:
    provider, _ = provider_factory(json_response(429, error_json("rate_limit_exceeded")))

    with pytest.raises(LLMRateLimitError):
        _ = [event async for event in provider.stream(make_request())]


# --- Saída estruturada -----------------------------------------------------------------------


class Line(BaseModel):
    description: str
    amount: float


class Invoice(BaseModel):
    number: str
    lines: list[Line]
    notes: str | None = None


async def test_sends_output_schema_as_strict_response_format(
    provider_factory: ProviderFactory,
) -> None:
    provider, recorder = provider_factory(ok())

    await provider.chat(make_request(output_schema=OutputSchema.from_model(Invoice)))

    response_format = recorder.last_body["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["name"] == "Invoice"
    assert response_format["json_schema"]["strict"] is True


def test_strict_schema_requires_every_field_and_forbids_extras() -> None:
    schema = _to_strict_schema(Invoice.model_json_schema())

    # Campo opcional continua opcional pelo TIPO (aceita null), mas passa a ser "required".
    assert schema["required"] == ["number", "lines", "notes"]
    assert schema["additionalProperties"] is False
    assert "default" not in schema["properties"]["notes"]
    nested = schema["$defs"]["Line"]
    assert nested["required"] == ["description", "amount"]
    assert nested["additionalProperties"] is False


async def test_stream_also_sends_response_format(provider_factory: ProviderFactory) -> None:
    provider, recorder = provider_factory(stream_of('{"x": 1}'))

    _ = [
        e async for e in provider.stream(make_request(output_schema=OutputSchema.from_model(Line)))
    ]

    assert recorder.last_body["response_format"]["json_schema"]["name"] == "Line"


# --- Ferramentas -----------------------------------------------------------------------------

WEATHER_TOOL = ToolSpec(
    name="get_weather",
    description="Temperatura atual de uma cidade.",
    input_schema=json.dumps(
        {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    ),
)


def tool_call_message() -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": None,
        "refusal": None,
        "tool_calls": [
            {
                "id": "call_abc",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
            }
        ],
    }


async def test_sends_tools_as_strict_functions(provider_factory: ProviderFactory) -> None:
    provider, recorder = provider_factory(ok())

    await provider.chat(make_request(tools=(WEATHER_TOOL,)))

    [tool] = recorder.last_body["tools"]
    assert tool["type"] == "function"
    assert tool["function"]["name"] == "get_weather"
    assert tool["function"]["strict"] is True
    assert tool["function"]["parameters"]["additionalProperties"] is False


async def test_translates_tool_calls(provider_factory: ProviderFactory) -> None:
    completion = completion_json(finish_reason="tool_calls")
    completion["choices"][0]["message"] = tool_call_message()
    provider, _ = provider_factory(json_response(200, completion))

    response = await provider.chat(make_request(tools=(WEATHER_TOOL,)))

    assert response.stop_reason is StopReason.TOOL_USE
    assert response.content == ""
    [tool_call] = response.tool_calls
    assert tool_call.id == "call_abc"
    assert tool_call.arguments_dict() == {"city": "Paris"}


async def test_sends_tool_turns_in_openai_format(provider_factory: ProviderFactory) -> None:
    provider, recorder = provider_factory(ok())
    assistant_turn = Message(
        role=Role.ASSISTANT,
        tool_calls=(
            ToolCall(id="call_1", name="get_weather", arguments='{"city": "Paris"}'),
            ToolCall(id="call_2", name="get_weather", arguments='{"city": "Rio"}'),
        ),
        # Estado de outro provider: a OpenAI reconstrói o turno a partir do domínio.
        provider_state=ProviderState(provider="anthropic", payload="[]"),
    )
    results = Message(
        role=Role.TOOL,
        tool_results=(
            ToolResult(call_id="call_1", content="20 °C"),
            ToolResult(call_id="call_2", content="cidade não encontrada", is_error=True),
        ),
    )

    await provider.chat(
        make_request(messages=(Message(role=Role.USER, content="Tempo?"), assistant_turn, results))
    )

    _, assistant, first_result, second_result = recorder.last_body["messages"]
    assert assistant["content"] is None
    assert [c["id"] for c in assistant["tool_calls"]] == ["call_1", "call_2"]
    # Na OpenAI, cada resultado é uma mensagem `tool` separada.
    assert first_result == {"role": "tool", "tool_call_id": "call_1", "content": "20 °C"}
    assert second_result["content"] == "Error: cidade não encontrada"


async def test_streaming_with_tools_is_rejected_before_any_request(
    provider_factory: ProviderFactory,
) -> None:
    provider, recorder = provider_factory(ok())

    with pytest.raises(LLMConfigurationError, match="Streaming with tools"):
        _ = [event async for event in provider.stream(make_request(tools=(WEATHER_TOOL,)))]

    assert recorder.requests == []


async def test_rate_limit_errors_carry_retry_after(provider_factory: ProviderFactory) -> None:
    provider, _ = provider_factory(
        json_response(429, error_json("rate_limit_exceeded"), **{"retry-after-ms": "1500"})
    )

    with pytest.raises(LLMRateLimitError) as exc_info:
        await provider.chat(make_request())

    assert exc_info.value.retry_after_seconds == 1.5


async def test_separates_cached_prompt_tokens(provider_factory: ProviderFactory) -> None:
    provider, _ = provider_factory(
        ok(
            usage={
                "prompt_tokens": 1000,
                "completion_tokens": 50,
                "total_tokens": 1050,
                "prompt_tokens_details": {"cached_tokens": 800},
            }
        )
    )

    response = await provider.chat(make_request())

    assert response.usage.input_tokens == 1000  # na OpenAI já inclui os 800 do cache
    assert response.usage.cache_read_tokens == 800
