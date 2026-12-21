"""Modelos de domínio para conversar com LLMs, independentes de provedor.

São a "língua comum" da aplicação: cada adapter (Anthropic, OpenAI, fake) traduz estes modelos
para o formato do seu SDK e traduz a resposta de volta. O resto do código nunca vê tipos de SDK.
"""

import json
from decimal import Decimal
from enum import StrEnum
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator, model_validator

# Nomes aceitos pelos provedores para schemas e ferramentas.
NAME_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"


def _require_json_object(value: str) -> str:
    if not isinstance(json.loads(value), dict):
        msg = "must be a JSON object"
        raise ValueError(msg)
    return value


class DomainModel(BaseModel):
    """Base dos modelos de domínio: imutáveis e estritos."""

    # frozen: objetos de valor não mudam depois de criados (seguro para compartilhar e cachear).
    # extra="forbid": campo desconhecido é erro — pega typos como `max_tokem=10`.
    model_config = ConfigDict(frozen=True, extra="forbid")


class Role(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"  # resultados de ferramentas, devolvidos ao modelo


# --- Ferramentas (tool calling) -----------------------------------------------------------------
# Fluxo: o request declara ToolSpecs → o modelo responde com ToolCalls (stop_reason TOOL_USE) →
# a aplicação executa e devolve ToolResults numa mensagem TOOL → o modelo continua.


class ToolSpec(DomainModel):
    """Uma ferramenta que o modelo PODE pedir para chamar (ele não executa nada sozinho)."""

    name: str = Field(pattern=NAME_PATTERN)
    # A descrição é o que o modelo lê para decidir QUANDO usar a ferramenta: escreva com cuidado.
    description: str = Field(min_length=1)
    input_schema: str  # JSON Schema dos argumentos, como texto (mantém o request hashable)

    _validate_schema = field_validator("input_schema")(_require_json_object)

    def input_schema_dict(self) -> dict[str, Any]:
        schema: dict[str, Any] = json.loads(self.input_schema)
        return schema


class ToolCall(DomainModel):
    """O modelo pedindo para executar uma ferramenta."""

    id: str = Field(min_length=1)  # liga a chamada ao seu resultado
    name: str
    arguments: str  # JSON gerado pelo modelo — validar antes de usar!

    _validate_arguments = field_validator("arguments")(_require_json_object)

    def arguments_dict(self) -> dict[str, Any]:
        arguments: dict[str, Any] = json.loads(self.arguments)
        return arguments


class ToolResult(DomainModel):
    call_id: str = Field(min_length=1)
    content: str
    # Erros também voltam ao modelo (ele pode tentar outra abordagem), marcados como erro.
    is_error: bool = False


class ProviderState(DomainModel):
    """Conteúdo bruto de um turno do assistente, no formato do provedor que o gerou.

    Modelos com raciocínio (thinking) exigem que o turno volte **inalterado** no request seguinte
    (blocos de thinking assinados). O domínio não interpreta isto: só guarda e devolve. O adapter
    do mesmo provedor reenvia o conteúdo exatamente como recebeu.
    """

    provider: str
    payload: str  # JSON opaco


class Message(DomainModel):
    role: Role
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()  # só no papel ASSISTANT
    tool_results: tuple[ToolResult, ...] = ()  # só no papel TOOL
    provider_state: ProviderState | None = None  # só no papel ASSISTANT

    @model_validator(mode="after")
    def _check_shape_for_role(self) -> Self:
        problem = None
        match self.role:
            case Role.USER:
                if not self.content:
                    problem = "user messages need non-empty content"
                elif self.tool_calls or self.tool_results or self.provider_state:
                    problem = "user messages cannot carry tool calls, tool results or state"
            case Role.ASSISTANT:
                if not self.content and not self.tool_calls:
                    problem = "assistant messages need content or tool_calls"
                elif self.tool_results:
                    problem = "assistant messages cannot carry tool results"
            case Role.TOOL:
                if not self.tool_results:
                    problem = "tool messages need tool_results"
                elif self.content or self.tool_calls or self.provider_state:
                    problem = "tool messages carry only tool_results"
        if problem:
            raise ValueError(problem)
        return self


class OutputSchema(DomainModel):
    """O formato que a resposta deve seguir (saída estruturada), como JSON Schema neutro.

    Cada adapter converte este schema para o "dialeto" do seu provedor. O schema é guardado como
    texto JSON (e não como ``dict``) para o ``ChatRequest`` continuar imutável e *hashable*.
    """

    name: str = Field(pattern=NAME_PATTERN)
    json_schema: str

    _validate_schema = field_validator("json_schema")(_require_json_object)

    @classmethod
    def from_model(cls, model: type[BaseModel]) -> Self:
        # sort_keys: o mesmo modelo gera sempre o mesmo texto (igualdade, hash e cache estáveis).
        return cls(
            name=model.__name__, json_schema=json.dumps(model.model_json_schema(), sort_keys=True)
        )

    def as_dict(self) -> dict[str, Any]:
        schema: dict[str, Any] = json.loads(self.json_schema)
        return schema


class PromptRef(DomainModel):
    """Qual prompt versionado gerou o system prompt de um request (rastreabilidade)."""

    name: str
    version: int = Field(ge=1)

    def __str__(self) -> str:
        return f"{self.name}@v{self.version}"


class ChatRequest(DomainModel):
    """O que a aplicação quer do LLM. Campos ``None`` usam o padrão do provider/configuração."""

    messages: tuple[Message, ...] = Field(min_length=1)
    # O system prompt é separado das mensagens: a Anthropic o recebe num campo próprio e a OpenAI
    # como primeira mensagem — essa diferença é problema do adapter, não do domínio.
    system: str | None = None
    model: str | None = None
    max_output_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    # Quando definido, a resposta deve ser um JSON válido segundo este schema.
    output_schema: OutputSchema | None = None
    # Ferramentas que o modelo pode pedir para chamar nesta rodada.
    tools: tuple[ToolSpec, ...] = ()
    # Metadado: de qual prompt versionado veio o `system` (os providers não recebem isto).
    prompt_ref: PromptRef | None = None


class StopReason(StrEnum):
    """Por que o modelo parou de gerar, normalizado entre provedores."""

    END_TURN = "end_turn"  # terminou naturalmente
    MAX_TOKENS = "max_tokens"  # cortado pelo limite: a resposta pode estar incompleta
    STOP_SEQUENCE = "stop_sequence"  # encontrou uma sequência de parada
    CONTENT_FILTER = "content_filter"  # bloqueado por política de segurança do provedor
    TOOL_USE = "tool_use"  # o modelo quer chamar ferramentas: veja ChatResponse.tool_calls


class Usage(DomainModel):
    # Total de tokens de entrada PROCESSADOS — inclui os que vieram do cache (D-014).
    input_tokens: int = Field(ge=0)
    # Saída: inclui os tokens de raciocínio (thinking), que também são cobrados como saída.
    output_tokens: int = Field(ge=0)
    # Partes de `input_tokens` que passaram pelo cache de prompt (preços diferentes).
    cache_read_tokens: int = Field(default=0, ge=0)
    cache_write_tokens: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _cache_is_part_of_input(self) -> Self:
        if self.cache_read_tokens + self.cache_write_tokens > self.input_tokens:
            msg = "cache tokens are part of input_tokens and cannot exceed it"
            raise ValueError(msg)
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
        )


# --- Custo ------------------------------------------------------------------------------------
# Dinheiro em Decimal, nunca em float: 0.1 + 0.2 == 0.30000000000000004 em float. Somando
# milhões de requests, o erro de arredondamento vira diferença visível na fatura.

TOKENS_PER_PRICE_UNIT = Decimal(1_000_000)  # preços são publicados por milhão de tokens


def format_usd(amount: Decimal) -> str:
    """Valor em texto decimal fixo e canônico, para JSON e logs: ``"0.0000006"``, ``"0"``.

    ``str(Decimal)`` usa notação científica em valores pequenos (``"6E-7"``) e mantém zeros do
    expoente da conta (``"0.000"``) — correto, mas ruim para leitura, dashboards e comparação.
    """
    text = format(amount, "f")  # "f": nunca notação científica
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


class TokenPrices(DomainModel):
    """Preços em USD por milhão de tokens."""

    input: Decimal = Field(ge=0)
    output: Decimal = Field(ge=0)
    cache_write: Decimal = Field(ge=0)  # escrita no cache (TTL de 5 minutos)
    cache_read: Decimal = Field(ge=0)  # leitura do cache: uma fração do preço de entrada


class ModelPricing(DomainModel):
    standard: TokenPrices
    # Alguns modelos cobram mais quando o prompt passa de um limite (ex.: Haiku 5.5 > 100K).
    long_context: TokenPrices | None = None
    long_context_threshold_tokens: int | None = Field(default=None, ge=1)

    def cost_of(self, usage: Usage) -> "Cost":
        prices = self.standard
        if (
            self.long_context is not None
            and self.long_context_threshold_tokens is not None
            and usage.input_tokens > self.long_context_threshold_tokens
        ):
            # A decisão é por request e vale para TODOS os tokens dele (inclusive cache).
            prices = self.long_context
        regular_input = usage.input_tokens - usage.cache_read_tokens - usage.cache_write_tokens
        return Cost(
            input_usd=regular_input * prices.input / TOKENS_PER_PRICE_UNIT,
            cache_write_usd=usage.cache_write_tokens * prices.cache_write / TOKENS_PER_PRICE_UNIT,
            cache_read_usd=usage.cache_read_tokens * prices.cache_read / TOKENS_PER_PRICE_UNIT,
            output_usd=usage.output_tokens * prices.output / TOKENS_PER_PRICE_UNIT,
        )


class Cost(DomainModel):
    """Custo estimado de uma chamada, em USD, a partir dos tokens e da tabela de preços."""

    input_usd: Decimal = Field(ge=0)
    cache_write_usd: Decimal = Field(ge=0)
    cache_read_usd: Decimal = Field(ge=0)
    output_usd: Decimal = Field(ge=0)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_usd(self) -> Decimal:
        return self.input_usd + self.cache_write_usd + self.cache_read_usd + self.output_usd

    @classmethod
    def zero(cls) -> "Cost":
        return cls(
            input_usd=Decimal(0),
            cache_write_usd=Decimal(0),
            cache_read_usd=Decimal(0),
            output_usd=Decimal(0),
        )

    def __add__(self, other: "Cost") -> "Cost":
        return Cost(
            input_usd=self.input_usd + other.input_usd,
            cache_write_usd=self.cache_write_usd + other.cache_write_usd,
            cache_read_usd=self.cache_read_usd + other.cache_read_usd,
            output_usd=self.output_usd + other.output_usd,
        )


class ChatResponse(DomainModel):
    content: str
    # O modelo que *de fato* respondeu (pode diferir do pedido: alias, fallback).
    model: str
    provider: str
    stop_reason: StopReason
    usage: Usage
    tool_calls: tuple[ToolCall, ...] = ()
    # Preenchido pelo ChatService a partir da tabela de preços; None se o modelo não tem preço.
    cost: Cost | None = None
    # Veio do cache de respostas (nenhuma chamada ao provider foi feita, nada foi cobrado).
    cache_hit: bool = False
    # Turno bruto do provedor, para reenvio inalterado (ver ProviderState). Nunca exposto na API.
    provider_state: ProviderState | None = None

    def to_message(self) -> Message:
        """Esta resposta como turno do assistente, para continuar a conversa."""
        return Message(
            role=Role.ASSISTANT,
            content=self.content,
            tool_calls=self.tool_calls,
            provider_state=self.provider_state,
        )


# --- Streaming ----------------------------------------------------------------------------------
# Um stream é uma sequência de eventos: vários TextDelta (pedaços do texto, na ordem) e, por
# último, exatamente um StreamCompleted com a resposta consolidada (texto completo, tokens, etc.).


class TextDelta(DomainModel):
    type: Literal["text_delta"] = "text_delta"
    text: str = Field(min_length=1)


class StreamCompleted(DomainModel):
    type: Literal["completed"] = "completed"
    response: ChatResponse


StreamEvent = TextDelta | StreamCompleted
