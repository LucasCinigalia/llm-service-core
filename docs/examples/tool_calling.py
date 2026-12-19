"""Exemplo: um assistente de suporte que consulta pedidos e converte moedas.

Rodar (provider do .env — `fake` por padrão, sem custo; o fake "pede" as ferramentas):

    uv run python docs/examples/tool_calling.py

Com o Claude (cobra frações de centavo com o Haiku):

    LLM__DEFAULT_PROVIDER=anthropic uv run python docs/examples/tool_calling.py
"""

import asyncio
import json
from typing import Annotated, Literal

from pydantic import Field

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.domain.llm import ChatRequest, ChatResponse, Message, Role, StopReason, ToolCall, Usage
from app.domain.ports import LLMProvider
from app.infra.llm.factory import build_llm_provider
from app.infra.llm.fake import FakeLLMProvider
from app.services.chat import ChatService
from app.services.prompts import PromptRegistry
from app.services.tool_calling import ToolCallingService
from app.services.tools import Tool, ToolError, ToolRegistry

# Num projeto real: um repositório/cliente HTTP em `infra/`, injetado na ferramenta.
ORDERS = {"A-1042": "enviado em 12/12, previsão de entrega 18/12", "A-2001": "aguardando pagamento"}
RATES = {"BRL": 1.0, "USD": 5.40, "EUR": 5.85}  # valor de 1 unidade em reais (fictício)

Currency = Literal["BRL", "USD", "EUR"]


async def get_order_status(
    order_id: Annotated[str, Field(description="Código do pedido, ex.: A-1042")],
) -> str:
    """Consulta o status de entrega de um pedido pelo código."""
    if order_id not in ORDERS:
        raise ToolError(f"Pedido {order_id} não encontrado. Peça ao cliente para conferir.")
    return f"Pedido {order_id}: {ORDERS[order_id]}"


async def convert_currency(amount: float, from_currency: Currency, to_currency: Currency) -> str:
    """Converte um valor entre BRL, USD e EUR usando a cotação do dia."""
    converted = amount * RATES[from_currency] / RATES[to_currency]
    return f"{amount:.2f} {from_currency} = {converted:.2f} {to_currency}"


QUESTION = "Meu pedido A-1042 já saiu? E quanto dão 250 dólares em reais?"


def script_fake(fake: FakeLLMProvider) -> None:
    """Sem chave de API: programa o fake para se comportar como um modelo que usa as tools."""
    calls = (
        ToolCall(id="call_1", name="get_order_status", arguments='{"order_id": "A-1042"}'),
        ToolCall(
            id="call_2",
            name="convert_currency",
            arguments=json.dumps({"amount": 250, "from_currency": "USD", "to_currency": "BRL"}),
        ),
    )
    fake.enqueue(
        ChatResponse(
            content="Vou consultar o pedido e a cotação.",
            model="fake-model",
            provider="fake",
            stop_reason=StopReason.TOOL_USE,
            usage=Usage(input_tokens=60, output_tokens=40),
            tool_calls=calls,
        )
    )  # a resposta final vem do eco do fake, usando os resultados das ferramentas


async def main() -> None:
    settings = get_settings()
    configure_logging("WARNING")
    if settings.llm.default_provider == "fake":
        # Montamos o fake direto (sem os decorators do factory) para poder programá-lo.
        fake = FakeLLMProvider()
        script_fake(fake)
        provider: LLMProvider = fake
    else:
        provider = build_llm_provider(settings.llm)

    registry = ToolRegistry(
        [Tool.from_function(get_order_status), Tool.from_function(convert_currency)],
        timeout_seconds=settings.llm.tool_timeout_seconds,
    )
    service = ToolCallingService(ChatService(provider, settings.llm), settings.llm)
    system = PromptRegistry().get("support_assistant", version=1).render(store="Loja Exemplo")
    try:
        result = await service.run(
            ChatRequest(
                system=system.text,
                prompt_ref=system.ref,
                messages=(Message(role=Role.USER, content=QUESTION),),
            ),
            registry,
        )
    finally:
        await provider.aclose()

    print(f"pergunta:    {QUESTION}\n")
    for message in result.messages[1:]:
        for call in message.tool_calls:
            print(f"→ modelo pediu: {call.name}({call.arguments})")
        for tool_result in message.tool_results:
            marker = "✗" if tool_result.is_error else "←"
            print(f"{marker} ferramenta:   {tool_result.content}")
    print(f"\nresposta:    {result.response.content}")
    print(f"iterações:   {result.iterations} | provider: {result.response.provider}")
    cost = f"US$ {result.spend.cost.total_usd}" if result.spend.cost else "sem preço configurado"
    tokens = result.spend.usage.total_tokens
    print(f"gasto total: {tokens} tokens em {result.spend.calls} chamadas, {cost}")


if __name__ == "__main__":
    asyncio.run(main())
