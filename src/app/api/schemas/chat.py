"""Schemas HTTP (DTOs) do chat: o contrato público da API.

São separados dos modelos de domínio de propósito:
- a API pode evoluir (``/v2``) sem mudar o domínio, e vice-versa;
- aqui ficam limites de *borda* (tamanho máximo, contra abuso) e exemplos para o ``/docs``;
- o domínio usa ``tuple`` e objetos imutáveis; a API recebe JSON comum.
"""

from decimal import Decimal
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, PlainSerializer

from app.domain.llm import (
    ChatRequest,
    ChatResponse,
    Cost,
    Message,
    Role,
    StopReason,
    format_usd,
)

# Decimal no Python, texto decimal fixo no JSON (nunca "6E-7"): exato e legível.
UsdAmount = Annotated[Decimal, PlainSerializer(format_usd, return_type=str, when_used="json")]


class MessageIn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=100_000)


class ChatRequestBody(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "messages": [{"role": "user", "content": "Explique RAG em uma frase."}],
                    "system": "Você é um assistente técnico e conciso.",
                    "temperature": 0.2,
                }
            ]
        },
    )

    messages: list[MessageIn] = Field(min_length=1, max_length=200)
    system: str | None = Field(default=None, max_length=50_000)
    model: str | None = Field(default=None, max_length=200)
    max_output_tokens: int | None = Field(default=None, ge=1, le=32_000)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)

    def to_domain(self) -> ChatRequest:
        return ChatRequest(
            messages=tuple(Message(role=Role(m.role), content=m.content) for m in self.messages),
            system=self.system,
            model=self.model,
            max_output_tokens=self.max_output_tokens,
            temperature=self.temperature,
        )


class UsageOut(BaseModel):
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int


class CostOut(BaseModel):
    """Custo estimado em USD. Valores como texto decimal exato (ex.: "0.000125")."""

    input_usd: UsdAmount
    cache_write_usd: UsdAmount
    cache_read_usd: UsdAmount
    output_usd: UsdAmount
    total_usd: UsdAmount


class ChatResponseBody(BaseModel):
    content: str
    model: str
    provider: str
    stop_reason: StopReason
    usage: UsageOut
    cost: CostOut | None  # None quando o modelo não está na tabela de preços

    @classmethod
    def from_domain(cls, response: ChatResponse) -> "ChatResponseBody":
        return cls(
            content=response.content,
            model=response.model,
            provider=response.provider,
            stop_reason=response.stop_reason,
            usage=UsageOut(
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                total_tokens=response.usage.total_tokens,
                cache_read_tokens=response.usage.cache_read_tokens,
                cache_write_tokens=response.usage.cache_write_tokens,
            ),
            cost=_cost_out(response.cost),
        )


def _cost_out(cost: Cost | None) -> CostOut | None:
    if cost is None:
        return None
    return CostOut(
        input_usd=cost.input_usd,
        cache_write_usd=cost.cache_write_usd,
        cache_read_usd=cost.cache_read_usd,
        output_usd=cost.output_usd,
        total_usd=cost.total_usd,
    )


class StreamDeltaOut(BaseModel):
    """Dados do evento SSE ``delta``: um pedaço do texto, na ordem."""

    text: str
