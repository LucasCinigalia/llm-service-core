"""Exemplo: classificar um ticket de suporte com saída estruturada.

Rodar (usa o provider configurado no .env — `fake` por padrão, sem custo):

    uv run python docs/examples/structured_output.py

Com o Claude (cobra uma fração de centavo com o Haiku):

    LLM__DEFAULT_PROVIDER=anthropic uv run python docs/examples/structured_output.py
"""

import asyncio
from typing import Literal

from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.domain.llm import ChatRequest, Message, Role
from app.infra.llm.factory import build_llm_provider
from app.services.chat import ChatService
from app.services.prompts import PromptRegistry
from app.services.structured import StructuredOutputService


# Num projeto real, modelos como este vivem em `domain/` e o caso de uso em `services/`.
class SupportTicket(BaseModel):
    category: Literal["billing", "bug", "feature_request", "question"]
    priority: int = Field(ge=1, le=5, description="1 = baixa, 5 = urgente")
    summary: str = Field(max_length=120, description="Resumo em uma frase, em português")
    needs_human: bool = Field(description="True se o cliente pediu para falar com uma pessoa")


TICKET = (
    "Fui cobrado duas vezes este mês no cartão e ninguém responde o chat. "
    "Quero falar com um atendente HOJE, senão vou cancelar."
)


async def main() -> None:
    settings = get_settings()
    configure_logging("WARNING")  # só avisos: deixa a saída do exemplo limpa
    provider = build_llm_provider(settings.llm)
    service = StructuredOutputService(ChatService(provider, settings.llm), settings.llm)
    try:
        # O system prompt vem de um arquivo versionado (src/app/prompts/...), fixado na v2.
        prompt = PromptRegistry().get("support_ticket_classifier", version=2)
        system = prompt.render(company="Acme")
        result = await service.generate(
            ChatRequest(
                system=system.text,
                prompt_ref=system.ref,
                messages=(Message(role=Role.USER, content=TICKET),),
            ),
            SupportTicket,
        )
    finally:
        await provider.aclose()

    ticket = result.output  # tipo SupportTicket, já validado
    print(f"prompt:      {system.ref}")
    print(f"provider:    {result.response.provider} ({result.response.model})")
    print(f"tentativas:  {result.attempts}")
    print(f"categoria:   {ticket.category}")
    print(f"prioridade:  {ticket.priority}")
    print(f"resumo:      {ticket.summary}")
    print(f"humano?      {ticket.needs_human}")
    cost = f"US$ {result.spend.cost.total_usd}" if result.spend.cost else "sem preço configurado"
    print(f"gasto total: {result.spend.usage.total_tokens} tokens, {cost}")


if __name__ == "__main__":
    asyncio.run(main())
