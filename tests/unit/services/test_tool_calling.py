import json

import pytest

from app.core.config import LLMSettings
from app.core.errors import ToolLoopLimitError
from app.domain.llm import ChatRequest, ChatResponse, Message, Role, StopReason, ToolCall, Usage
from app.infra.llm.fake import FakeLLMProvider
from app.services.chat import ChatService
from app.services.tool_calling import ToolCallingService
from app.services.tools import Tool, ToolError, ToolRegistry

EXECUTED: list[str] = []


async def get_weather(city: str) -> str:
    """Temperatura atual de uma cidade."""
    EXECUTED.append(city)
    if city == "Atlântida":
        raise ToolError("Cidade não encontrada.")
    return f"20 °C em {city}"


@pytest.fixture(autouse=True)
def _clear_executed() -> None:
    EXECUTED.clear()


@pytest.fixture
def fake() -> FakeLLMProvider:
    return FakeLLMProvider()


@pytest.fixture
def registry() -> ToolRegistry:
    return ToolRegistry([Tool.from_function(get_weather)])


def make_service(fake: FakeLLMProvider, max_iterations: int = 8) -> ToolCallingService:
    settings = LLMSettings(tool_max_iterations=max_iterations)
    return ToolCallingService(ChatService(fake, settings), settings)


REQUEST = ChatRequest(messages=(Message(role=Role.USER, content="Como está o tempo em Paris?"),))


async def test_without_tool_calls_answers_in_one_iteration(
    fake: FakeLLMProvider, registry: ToolRegistry
) -> None:
    fake.enqueue("Não preciso de ferramentas para isso.")

    result = await make_service(fake).run(REQUEST, registry)

    assert result.iterations == 1
    assert result.tool_calls == ()
    assert result.response.content == "Não preciso de ferramentas para isso."
    assert EXECUTED == []


async def test_sends_the_registry_specs_to_the_model(
    fake: FakeLLMProvider, registry: ToolRegistry
) -> None:
    fake.enqueue("ok")

    await make_service(fake).run(REQUEST, registry)

    [sent] = fake.requests
    assert [tool.name for tool in sent.tools] == ["get_weather"]


async def test_executes_requested_tools_and_feeds_results_back(
    fake: FakeLLMProvider, registry: ToolRegistry
) -> None:
    fake.enqueue(fake.tool_call_response("get_weather", city="Paris"), "Em Paris faz 20 °C.")

    result = await make_service(fake).run(REQUEST, registry)

    assert EXECUTED == ["Paris"]  # a ferramenta rodou no NOSSO código
    assert result.iterations == 2
    assert result.response.content == "Em Paris faz 20 °C."
    # 2ª chamada ao modelo: pergunta + turno com o pedido + resultados da ferramenta.
    _, second = fake.requests
    _, assistant, tool_turn = second.messages
    assert assistant.tool_calls[0].name == "get_weather"
    assert tool_turn.role is Role.TOOL
    assert tool_turn.tool_results[0].content == "20 °C em Paris"
    assert tool_turn.tool_results[0].call_id == assistant.tool_calls[0].id


async def test_result_contains_the_whole_conversation(
    fake: FakeLLMProvider, registry: ToolRegistry
) -> None:
    fake.enqueue(fake.tool_call_response("get_weather", city="Paris"), "Faz 20 °C.")

    result = await make_service(fake).run(REQUEST, registry)

    assert [m.role for m in result.messages] == [
        Role.USER,
        Role.ASSISTANT,
        Role.TOOL,
        Role.ASSISTANT,
    ]
    assert [c.name for c in result.tool_calls] == ["get_weather"]


async def test_parallel_tool_calls_are_all_executed(
    fake: FakeLLMProvider, registry: ToolRegistry
) -> None:
    fake.enqueue(
        ChatResponse(
            content="",
            model="fake-model",
            provider="fake",
            stop_reason=StopReason.TOOL_USE,
            usage=Usage(input_tokens=1, output_tokens=1),
            tool_calls=tuple(
                ToolCall(
                    id=f"call_{city}", name="get_weather", arguments=json.dumps({"city": city})
                )
                for city in ("Paris", "Rio", "Tóquio")
            ),
        ),
        "Resumo do tempo nas três cidades.",
    )

    result = await make_service(fake).run(REQUEST, registry)

    assert sorted(EXECUTED) == ["Paris", "Rio", "Tóquio"]
    tool_turn = fake.requests[1].messages[-1]
    # Todos os resultados voltam juntos, numa única mensagem TOOL.
    assert [r.call_id for r in tool_turn.tool_results] == ["call_Paris", "call_Rio", "call_Tóquio"]
    assert result.iterations == 2


async def test_tool_errors_are_returned_to_the_model(
    fake: FakeLLMProvider, registry: ToolRegistry
) -> None:
    fake.enqueue(
        fake.tool_call_response("get_weather", city="Atlântida"),
        "Não encontrei essa cidade. Pode confirmar o nome?",
    )

    result = await make_service(fake).run(REQUEST, registry)

    [error_result] = fake.requests[1].messages[-1].tool_results
    assert error_result.is_error
    assert error_result.content == "Cidade não encontrada."
    assert "confirmar" in result.response.content  # o modelo reagiu ao erro


async def test_stops_after_max_iterations(fake: FakeLLMProvider, registry: ToolRegistry) -> None:
    # Um modelo "confuso" que pede a ferramenta para sempre.
    fake.enqueue(*(fake.tool_call_response("get_weather", city="Paris") for _ in range(10)))

    with pytest.raises(ToolLoopLimitError) as exc_info:
        await make_service(fake, max_iterations=3).run(REQUEST, registry)

    assert len(fake.requests) == 3
    assert exc_info.value.details == {
        "iterations": 3,
        "tools_called": ["get_weather", "get_weather", "get_weather"],
        "total_cost_usd": "0",  # o fake tem preço zero; com um modelo real, seria o gasto
    }


# --- Custo total ------------------------------------------------------------------------------


async def test_spend_adds_every_iteration(registry: ToolRegistry) -> None:
    fake = FakeLLMProvider(model="claude-haiku-5-5")
    fake.enqueue(
        fake.tool_call_response("get_weather", city="Paris"),
        fake.tool_call_response("get_weather", city="Rio", call_id="call_2"),
        "Paris 20 °C, Rio 30 °C.",
    )

    result = await make_service(fake).run(REQUEST, registry)

    assert result.spend.calls == result.iterations == 3
    assert result.spend.cost is not None
    assert result.response.cost is not None
    assert result.spend.cost.total_usd > result.response.cost.total_usd
