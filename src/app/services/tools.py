"""Ferramentas (tools) a partir de funções Python comuns.

Uma função ``async`` com tipos e docstring vira uma ferramenta que o LLM pode pedir para chamar::

    async def get_weather(
        city: Annotated[str, Field(description="Nome da cidade")],
        unit: Literal["c", "f"] = "c",
    ) -> str:
        \"\"\"Temperatura atual de uma cidade.\"\"\"
        ...

    registry = ToolRegistry([Tool.from_function(get_weather)], timeout_seconds=30)

- **nome** = nome da função; **descrição** = docstring (é o que o modelo lê para decidir usar);
- **schema dos argumentos** = gerado pelos tipos (com Pydantic): obrigatório quando não há
  default, ``Literal`` vira ``enum``, ``Annotated[..., Field(description=...)]`` documenta o campo;
- antes de executar, os argumentos gerados pelo modelo são **validados** com esse mesmo modelo.
"""

import asyncio
import inspect
import json
import time
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from typing import Any, get_type_hints

from pydantic import BaseModel, ConfigDict, ValidationError, create_model
from structlog.stdlib import BoundLogger

from app.core.logging import get_logger
from app.domain.llm import ToolCall, ToolResult, ToolSpec
from app.services.validation import summarize_validation_error

logger = get_logger(__name__)

ToolHandler = Callable[..., Awaitable[Any]]


class ToolError(Exception):
    """Falha *esperada* de uma ferramenta, com mensagem feita para o modelo ler.

    Ex.: ``raise ToolError("Pedido A-9 não encontrado. Confira o número com o cliente.")``.
    Qualquer outra exceção vira uma mensagem genérica (os detalhes ficam só no log).
    """


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    arguments_model: type[BaseModel]
    handler: ToolHandler

    @classmethod
    def from_function(
        cls, function: ToolHandler, *, name: str | None = None, description: str | None = None
    ) -> "Tool":
        tool_name = name or function.__name__
        if not inspect.iscoroutinefunction(function):
            # Uma ferramenta síncrona (ex.: requests, acesso a disco) travaria o event loop.
            msg = f"tool {tool_name!r} must be an async function"
            raise TypeError(msg)
        tool_description = description or inspect.getdoc(function)
        if not tool_description:
            msg = (
                f"tool {tool_name!r} needs a docstring (the model reads it to decide when to call)"
            )
            raise TypeError(msg)
        return cls(
            name=tool_name,
            description=tool_description,
            arguments_model=_arguments_model(tool_name, function),
            handler=function,
        )

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.name,
            description=self.description,
            input_schema=json.dumps(self.arguments_model.model_json_schema(), sort_keys=True),
        )


def _arguments_model(tool_name: str, function: ToolHandler) -> type[BaseModel]:
    """Cria, em tempo de execução, um modelo Pydantic com um campo por parâmetro da função."""
    hints = get_type_hints(function, include_extras=True)  # include_extras: mantém Annotated
    fields: dict[str, Any] = {}
    for parameter in inspect.signature(function).parameters.values():
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            msg = f"tool {tool_name!r} cannot use *args or **kwargs"
            raise TypeError(msg)
        if parameter.name not in hints:
            msg = f"tool {tool_name!r}: parameter {parameter.name!r} needs a type annotation"
            raise TypeError(msg)
        default = ... if parameter.default is parameter.empty else parameter.default
        fields[parameter.name] = (hints[parameter.name], default)
    model: type[BaseModel] = create_model(
        f"{tool_name}_arguments",
        __config__=ConfigDict(extra="forbid"),  # argumento inventado pelo modelo = erro
        **fields,
    )
    return model


class ToolRegistry:
    def __init__(self, tools: Iterable[Tool] = (), *, timeout_seconds: float = 30.0) -> None:
        self._tools: dict[str, Tool] = {}
        self._timeout_seconds = timeout_seconds
        for tool in tools:
            self.add(tool)

    def add(self, tool: Tool) -> None:
        if tool.name in self._tools:
            msg = f"duplicate tool name: {tool.name!r}"
            raise ValueError(msg)
        self._tools[tool.name] = tool

    def specs(self) -> tuple[ToolSpec, ...]:
        return tuple(tool.spec() for tool in self._tools.values())

    async def execute_all(self, calls: Iterable[ToolCall]) -> tuple[ToolResult, ...]:
        """Executa as chamadas **em paralelo**, devolvendo os resultados na mesma ordem.

        ``execute`` nunca levanta (toda falha vira um ``ToolResult`` de erro), então uma
        ferramenta quebrada não derruba as outras.
        """
        return tuple(await asyncio.gather(*(self.execute(call) for call in calls)))

    async def execute(self, call: ToolCall) -> ToolResult:
        log = logger.bind(tool=call.name, tool_call_id=call.id)
        start = time.perf_counter()
        result = await self._run(call, log)
        log.info(
            "tool_executed",
            is_error=result.is_error,
            duration_ms=round((time.perf_counter() - start) * 1000, 2),
        )
        return result

    async def _run(self, call: ToolCall, log: BoundLogger) -> ToolResult:
        tool = self._tools.get(call.name)
        if tool is None:
            known = ", ".join(sorted(self._tools)) or "none"
            return _error(call, f"Unknown tool {call.name!r}. Available tools: {known}.")

        try:
            arguments = tool.arguments_model.model_validate_json(call.arguments)
        except ValidationError as exc:
            # O modelo vê onde errou e pode chamar de novo com argumentos corretos.
            problems = "; ".join(f"{e['loc']}: {e['msg']}" for e in summarize_validation_error(exc))
            return _error(call, f"Invalid arguments: {problems}")

        try:
            async with asyncio.timeout(self._timeout_seconds):
                output = await tool.handler(**dict(arguments))
        except ToolError as exc:
            return _error(call, str(exc))
        except TimeoutError:
            return _error(call, f"The tool timed out after {self._timeout_seconds:g}s.")
        except Exception:
            # Bug ou falha inesperada: traceback no log, mensagem genérica para o modelo
            # (detalhes internos — SQL, caminhos, segredos — não vão para o contexto do LLM).
            log.exception("tool_failed")
            return _error(call, "The tool failed unexpectedly.")

        return ToolResult(call_id=call.id, content=_to_text(output))


def _error(call: ToolCall, message: str) -> ToolResult:
    return ToolResult(call_id=call.id, content=message, is_error=True)


def _to_text(output: Any) -> str:
    """O resultado volta ao modelo como texto: string direto, o resto vira JSON."""
    if isinstance(output, str):
        return output
    if isinstance(output, BaseModel):
        return output.model_dump_json()
    return json.dumps(output, ensure_ascii=False, default=str)
