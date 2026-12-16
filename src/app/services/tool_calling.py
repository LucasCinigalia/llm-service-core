"""Caso de uso: conversar com o LLM deixando-o usar ferramentas, até a resposta final.

O loop (a base de todo "agente")::

    ┌─► modelo responde ──► pediu ferramentas? ──não──► fim (resposta final)
    │                              │ sim
    │                    executa (em paralelo)
    └──── devolve os resultados ◄──┘

O limite de iterações protege contra loops infinitos (e contas infinitas): um modelo confuso pode
pedir a mesma ferramenta repetidamente.
"""

from dataclasses import dataclass

from app.core.config import LLMSettings
from app.core.errors import ToolLoopLimitError
from app.core.logging import get_logger
from app.domain.llm import ChatRequest, ChatResponse, Message, Role, StopReason, ToolCall
from app.services.chat import ChatService
from app.services.tools import ToolRegistry

logger = get_logger(__name__)


@dataclass(frozen=True)
class ToolRunResult:
    response: ChatResponse  # a resposta final do modelo
    # A conversa completa, com os turnos de ferramenta — para continuar depois ou auditar.
    messages: tuple[Message, ...]
    iterations: int
    tool_calls: tuple[ToolCall, ...]  # todas as chamadas feitas, na ordem


class ToolCallingService:
    def __init__(self, chat: ChatService, settings: LLMSettings) -> None:
        self._chat = chat
        self._max_iterations = settings.tool_max_iterations

    async def run(self, request: ChatRequest, registry: ToolRegistry) -> ToolRunResult:
        messages = request.messages
        calls_made: list[ToolCall] = []
        tools = registry.specs()

        for iteration in range(1, self._max_iterations + 1):
            response = await self._chat.chat(
                request.model_copy(update={"messages": messages, "tools": tools})
            )
            if response.stop_reason is not StopReason.TOOL_USE or not response.tool_calls:
                logger.info("tool_run_completed", iterations=iteration, tool_calls=len(calls_made))
                final_turn = (response.to_message(),) if response.content else ()
                return ToolRunResult(
                    response=response,
                    messages=(*messages, *final_turn),
                    iterations=iteration,
                    tool_calls=tuple(calls_made),
                )

            results = await registry.execute_all(response.tool_calls)
            calls_made.extend(response.tool_calls)
            messages = (
                *messages,
                response.to_message(),  # inclui o ProviderState: o turno volta intacto
                Message(role=Role.TOOL, tool_results=results),
            )

        logger.warning("tool_loop_limit_exceeded", iterations=self._max_iterations)
        msg = f"The model kept calling tools after {self._max_iterations} iterations."
        raise ToolLoopLimitError(
            msg,
            details={
                "iterations": self._max_iterations,
                "tools_called": [call.name for call in calls_made],
            },
        )
