from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from app.domain.llm import (
    ChatRequest,
    ChatResponse,
    Message,
    OutputSchema,
    ProviderState,
    Role,
    StopReason,
    ToolCall,
    ToolResult,
    Usage,
)


def user(content: str) -> Message:
    return Message(role=Role.USER, content=content)


def test_message_rejects_empty_content() -> None:
    with pytest.raises(ValidationError, match="content"):
        Message(role=Role.USER, content="")


def test_message_accepts_role_as_string() -> None:
    # Útil ao converter JSON da API: "user" vira Role.USER.
    assert Message(role="assistant", content="hi").role is Role.ASSISTANT


def test_domain_models_are_immutable() -> None:
    message = user("hello")

    with pytest.raises(ValidationError, match="frozen"):
        message.content = "changed"  # type: ignore[misc]


def test_domain_models_reject_unknown_fields() -> None:
    with pytest.raises(ValidationError, match="max_tokem"):
        ChatRequest(messages=(user("hi"),), max_tokem=10)  # type: ignore[call-arg]


def test_chat_request_requires_at_least_one_message() -> None:
    with pytest.raises(ValidationError, match="messages"):
        ChatRequest(messages=())


def test_chat_request_optional_fields_default_to_none() -> None:
    request = ChatRequest(messages=(user("hi"),))

    assert request.system is None
    assert request.model is None
    assert request.max_output_tokens is None
    assert request.temperature is None


@pytest.mark.parametrize("temperature", [-0.1, 2.1])
def test_chat_request_rejects_temperature_out_of_range(temperature: float) -> None:
    with pytest.raises(ValidationError, match="temperature"):
        ChatRequest(messages=(user("hi"),), temperature=temperature)


def test_chat_requests_with_same_content_are_equal_and_hashable() -> None:
    # Igualdade por valor + hash: base para o cache de respostas (commit 18).
    first = ChatRequest(messages=(user("hi"),), temperature=0.0)
    second = ChatRequest(messages=(user("hi"),), temperature=0.0)

    assert first == second
    assert hash(first) == hash(second)


def test_usage_computes_total_tokens_and_serializes_it() -> None:
    usage = Usage(input_tokens=12, output_tokens=30)

    assert usage.total_tokens == 42
    assert usage.model_dump() == {
        "input_tokens": 12,
        "output_tokens": 30,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "total_tokens": 42,
    }


def test_usage_rejects_negative_tokens() -> None:
    with pytest.raises(ValidationError):
        Usage(input_tokens=-1, output_tokens=0)


def test_chat_response_round_trips_through_json() -> None:
    response = ChatResponse(
        content="Olá!",
        model="model-x",
        provider="fake",
        stop_reason=StopReason.END_TURN,
        usage=Usage(input_tokens=5, output_tokens=2),
    )

    restored = ChatResponse.model_validate_json(
        response.model_dump_json(exclude={"usage": {"total_tokens"}})
    )

    assert restored == response


# --- Saída estruturada -----------------------------------------------------------------------


class Ticket(BaseModel):
    category: str
    priority: int


def test_output_schema_is_built_from_a_pydantic_model() -> None:
    schema = OutputSchema.from_model(Ticket)

    assert schema.name == "Ticket"
    assert schema.as_dict()["properties"].keys() == {"category", "priority"}


def test_output_schema_is_deterministic_so_requests_stay_hashable() -> None:
    first = ChatRequest(messages=(user("x"),), output_schema=OutputSchema.from_model(Ticket))
    second = ChatRequest(messages=(user("x"),), output_schema=OutputSchema.from_model(Ticket))

    assert first == second
    assert hash(first) == hash(second)


@pytest.mark.parametrize("name", ["", "has space", "x" * 65, "acentuação"])
def test_output_schema_rejects_invalid_names(name: str) -> None:
    with pytest.raises(ValidationError, match="name"):
        OutputSchema(name=name, json_schema="{}")


@pytest.mark.parametrize("json_schema", ["not json", "[1, 2]", '"text"'])
def test_output_schema_requires_a_json_object(json_schema: str) -> None:
    with pytest.raises(ValidationError):
        OutputSchema(name="X", json_schema=json_schema)


# --- Ferramentas -----------------------------------------------------------------------------


def call(**overrides: str) -> ToolCall:
    return ToolCall(
        **{"id": "call_1", "name": "get_weather", "arguments": '{"city": "Paris"}', **overrides}
    )


def test_tool_call_arguments_must_be_a_json_object() -> None:
    assert call().arguments_dict() == {"city": "Paris"}
    with pytest.raises(ValidationError):
        call(arguments="[1, 2]")


@pytest.mark.parametrize(
    ("kwargs", "problem"),
    [
        ({"role": Role.USER, "content": ""}, "content"),
        ({"role": Role.USER, "content": "oi", "tool_calls": (call(),)}, "user messages cannot"),
        ({"role": Role.ASSISTANT}, "content or tool_calls"),
        ({"role": Role.TOOL}, "tool_results"),
        (
            {
                "role": Role.TOOL,
                "content": "x",
                "tool_results": (ToolResult(call_id="c", content="r"),),
            },
            "only tool_results",
        ),
    ],
)
def test_message_shape_depends_on_role(kwargs: dict[str, Any], problem: str) -> None:
    with pytest.raises(ValidationError, match=problem):
        Message(**kwargs)


def test_assistant_message_may_have_only_tool_calls() -> None:
    message = Message(role=Role.ASSISTANT, tool_calls=(call(),))

    assert message.content == ""


def test_response_becomes_the_assistant_turn_of_the_conversation() -> None:
    state = ProviderState(provider="anthropic", payload="[]")
    response = ChatResponse(
        content="Vou consultar.",
        model="m",
        provider="anthropic",
        stop_reason=StopReason.TOOL_USE,
        usage=Usage(input_tokens=1, output_tokens=1),
        tool_calls=(call(),),
        provider_state=state,
    )

    message = response.to_message()

    assert message.role is Role.ASSISTANT
    assert message.content == "Vou consultar."
    assert message.tool_calls == (call(),)
    assert message.provider_state == state  # o turno bruto viaja junto para ser reenviado
