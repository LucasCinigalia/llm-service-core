import asyncio
import json
import time
from typing import Annotated, Any, Literal

import pytest
from pydantic import BaseModel, Field

from app.domain.llm import ToolCall
from app.services.tools import Tool, ToolError, ToolRegistry


async def get_weather(
    city: Annotated[str, Field(description="Nome da cidade")],
    unit: Literal["c", "f"] = "c",
) -> str:
    """Temperatura atual de uma cidade."""
    return f"20 °{unit.upper()} em {city}"


class Order(BaseModel):
    id: str
    status: str


async def get_order(order_id: str) -> Order:
    """Status de um pedido."""
    if order_id == "missing":
        raise ToolError(f"Pedido {order_id} não encontrado.")
    if order_id == "boom":
        raise RuntimeError("connection string postgres://admin:hunter2@db")
    return Order(id=order_id, status="enviado")


async def slow(seconds: float) -> str:
    """Demora."""
    await asyncio.sleep(seconds)
    return "pronto"


def call(name: str, call_id: str = "call_1", **arguments: Any) -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=json.dumps(arguments))


@pytest.fixture
def registry() -> ToolRegistry:
    return ToolRegistry(
        [Tool.from_function(get_weather), Tool.from_function(get_order), Tool.from_function(slow)],
        timeout_seconds=0.2,
    )


# --- Função → ferramenta ---------------------------------------------------------------------


def test_builds_spec_from_name_docstring_and_types() -> None:
    spec = Tool.from_function(get_weather).spec()

    assert spec.name == "get_weather"
    assert spec.description == "Temperatura atual de uma cidade."
    schema = spec.input_schema_dict()
    assert schema["required"] == ["city"]  # `unit` tem default: opcional
    assert schema["properties"]["city"]["description"] == "Nome da cidade"
    assert schema["properties"]["unit"]["enum"] == ["c", "f"]


def test_name_and_description_can_be_overridden() -> None:
    spec = Tool.from_function(get_weather, name="weather", description="Clima.").spec()

    assert (spec.name, spec.description) == ("weather", "Clima.")


def test_rejects_sync_functions() -> None:
    def sync_tool(x: int) -> int:
        """Doc."""
        return x

    with pytest.raises(TypeError, match="async"):
        Tool.from_function(sync_tool)  # type: ignore[arg-type]


def test_requires_a_docstring() -> None:
    async def undocumented(x: int) -> int:
        return x

    with pytest.raises(TypeError, match="docstring"):
        Tool.from_function(undocumented)


def test_requires_type_annotations() -> None:
    async def untyped(x) -> int:  # type: ignore[no-untyped-def]
        """Doc."""
        return 1

    with pytest.raises(TypeError, match="annotation"):
        Tool.from_function(untyped)


def test_rejects_variadic_parameters() -> None:
    async def variadic(*values: int) -> int:
        """Doc."""
        return sum(values)

    with pytest.raises(TypeError, match=r"\*args"):
        Tool.from_function(variadic)


def test_rejects_duplicate_names() -> None:
    registry = ToolRegistry([Tool.from_function(get_weather)])

    with pytest.raises(ValueError, match="duplicate"):
        registry.add(Tool.from_function(get_weather))


# --- Execução --------------------------------------------------------------------------------


async def test_executes_with_validated_arguments(registry: ToolRegistry) -> None:
    result = await registry.execute(call("get_weather", city="Paris", unit="f"))

    assert result.call_id == "call_1"
    assert result.content == "20 °F em Paris"
    assert result.is_error is False


async def test_pydantic_results_become_json(registry: ToolRegistry) -> None:
    result = await registry.execute(call("get_order", order_id="A-1"))

    assert json.loads(result.content) == {"id": "A-1", "status": "enviado"}


async def test_unknown_tool_lists_the_available_ones(registry: ToolRegistry) -> None:
    result = await registry.execute(call("delete_everything"))

    assert result.is_error
    assert "get_weather" in result.content


@pytest.mark.parametrize(
    "arguments",
    [
        {"unit": "c"},  # falta `city`
        {"city": "Paris", "unit": "kelvin"},  # fora do enum
        {"city": "Paris", "country": "FR"},  # argumento inventado
    ],
)
async def test_invalid_arguments_return_an_error_the_model_can_fix(
    registry: ToolRegistry, arguments: dict[str, Any]
) -> None:
    result = await registry.execute(call("get_weather", **arguments))

    assert result.is_error
    assert result.content.startswith("Invalid arguments:")


async def test_tool_error_message_is_shown_to_the_model(registry: ToolRegistry) -> None:
    result = await registry.execute(call("get_order", order_id="missing"))

    assert result.is_error
    assert result.content == "Pedido missing não encontrado."


async def test_unexpected_exceptions_do_not_leak_details(registry: ToolRegistry) -> None:
    result = await registry.execute(call("get_order", order_id="boom"))

    assert result.is_error
    assert "hunter2" not in result.content
    assert result.content == "The tool failed unexpectedly."


async def test_slow_tools_time_out(registry: ToolRegistry) -> None:
    result = await registry.execute(call("slow", seconds=5))

    assert result.is_error
    assert "timed out" in result.content


async def test_executes_calls_in_parallel_preserving_order(registry: ToolRegistry) -> None:
    calls = [call("slow", call_id=f"call_{i}", seconds=0.1) for i in range(5)]

    start = time.perf_counter()
    results = await registry.execute_all(calls)
    elapsed = time.perf_counter() - start

    assert [r.call_id for r in results] == [f"call_{i}" for i in range(5)]
    assert elapsed < 0.3  # 5 chamadas de 0,1 s em paralelo: ~0,1 s (em série seriam 0,5 s)


async def test_one_failing_tool_does_not_break_the_others(registry: ToolRegistry) -> None:
    results = await registry.execute_all(
        [
            call("get_order", call_id="a", order_id="boom"),
            call("get_weather", call_id="b", city="Rio"),
        ]
    )

    assert [r.is_error for r in results] == [True, False]
