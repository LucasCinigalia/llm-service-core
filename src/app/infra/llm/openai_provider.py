"""Adapter da OpenAI (Chat Completions) para o port ``LLMProvider``.

Usamos a API **Chat Completions** (e não a Responses API, mais nova) por um motivo prático: ela é
o padrão "OpenAI-compatible" que quase todo servidor de LLM implementa — Azure OpenAI, vLLM,
Ollama, LM Studio, Groq. Com ``base_url`` configurável, este único adapter atende todos eles.

Diferenças em relação à Anthropic que ficam contidas aqui:
- o system prompt é uma *mensagem* (``role: "system"``), não um campo separado;
- o limite de saída se chama ``max_completion_tokens``;
- o motivo de parada é ``finish_reason`` e tem outros valores;
- a resposta vem em ``choices[0].message`` e os tokens em ``prompt_tokens``/``completion_tokens``.
"""

from collections.abc import AsyncGenerator
from typing import Any

import httpx2
import openai
from openai import Omit
from openai.types import CompletionUsage
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionAssistantMessageParam,
    ChatCompletionFunctionToolParam,
    ChatCompletionMessageFunctionToolCallParam,
    ChatCompletionMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionToolMessageParam,
    ChatCompletionUserMessageParam,
)
from openai.types.shared_params import ResponseFormatJSONSchema

from app.core.config import OpenAIReasoningEffort
from app.core.errors import (
    AppError,
    LLMConfigurationError,
    LLMProviderError,
    LLMRateLimitError,
    LLMRequestRejectedError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from app.core.logging import get_logger
from app.domain.llm import (
    ChatRequest,
    ChatResponse,
    Message,
    Role,
    StopReason,
    StreamCompleted,
    StreamEvent,
    TextDelta,
    ToolCall,
    ToolSpec,
    Usage,
)
from app.infra.llm.http_headers import parse_retry_after

logger = get_logger(__name__)

_FINISH_REASONS: dict[str, StopReason] = {
    # A OpenAI usa "stop" tanto para fim natural quanto para stop sequence: a distinção se perde.
    "stop": StopReason.END_TURN,
    "length": StopReason.MAX_TOKENS,
    "content_filter": StopReason.CONTENT_FILTER,
    "tool_calls": StopReason.TOOL_USE,
}


class OpenAIProvider:
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        timeout_seconds: float,
        max_retries: int,
        base_url: str | None = None,
        reasoning_effort: OpenAIReasoningEffort | None = None,
        http_client: httpx2.AsyncClient | None = None,
    ) -> None:
        self._model = model
        self._reasoning_effort = reasoning_effort
        self._client = openai.AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_seconds,
            max_retries=max_retries,
            http_client=http_client,
        )

    @property
    def name(self) -> str:
        return "openai"

    async def chat(self, request: ChatRequest) -> ChatResponse:
        try:
            completion = await self._client.chat.completions.create(
                model=request.model or self._model,
                messages=_to_messages(request),
                max_completion_tokens=(
                    request.max_output_tokens
                    if request.max_output_tokens is not None
                    else openai.omit
                ),
                temperature=(
                    request.temperature if request.temperature is not None else openai.omit
                ),
                reasoning_effort=self._reasoning_effort or openai.omit,
                response_format=_response_format(request),
                tools=[_to_tool_param(tool) for tool in request.tools] or openai.omit,
            )
        except openai.APIError as exc:
            raise _translate_error(exc) from exc

        return self._to_domain(completion)

    async def stream(self, request: ChatRequest) -> AsyncGenerator[StreamEvent, None]:
        if request.tools:
            # No streaming da OpenAI os argumentos das tools chegam fragmentados em vários chunks;
            # montar isso fica fora do escopo deste boilerplate. Use chat() com tools.
            msg = "Streaming with tools is not supported by the OpenAI adapter; use chat()"
            raise LLMConfigurationError(msg)
        parts: list[str] = []
        model = request.model or self._model
        finish_reason: str | None = None
        refused = False
        usage: CompletionUsage | None = None
        try:
            chunks = await self._client.chat.completions.create(
                model=request.model or self._model,
                messages=_to_messages(request),
                max_completion_tokens=(
                    request.max_output_tokens
                    if request.max_output_tokens is not None
                    else openai.omit
                ),
                temperature=(
                    request.temperature if request.temperature is not None else openai.omit
                ),
                reasoning_effort=self._reasoning_effort or openai.omit,
                response_format=_response_format(request),
                stream=True,
                # Sem isto a OpenAI não informa os tokens no streaming. Eles chegam num último
                # chunk, sem `choices`.
                stream_options={"include_usage": True},
            )
            # `async with` fecha a conexão se o consumidor parar no meio (cliente desconectou).
            async with chunks:
                async for chunk in chunks:
                    model = chunk.model or model
                    usage = chunk.usage or usage
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    finish_reason = choice.finish_reason or finish_reason
                    refused = refused or bool(choice.delta.refusal)
                    if choice.delta.content:
                        parts.append(choice.delta.content)
                        yield TextDelta(text=choice.delta.content)
        except openai.APIError as exc:
            raise _translate_error(exc) from exc

        yield StreamCompleted(
            response=self._build_response(
                content="".join(parts),
                model=model,
                finish_reason=finish_reason,
                refused=refused,
                usage=usage,
            )
        )

    async def aclose(self) -> None:
        await self._client.close()

    def _to_domain(self, completion: ChatCompletion) -> ChatResponse:
        if not completion.choices:
            msg = "OpenAI returned no choices"
            raise LLMProviderError(msg)
        choice = completion.choices[0]
        return self._build_response(
            content=choice.message.content or "",
            model=completion.model,
            finish_reason=choice.finish_reason,
            refused=bool(choice.message.refusal),
            usage=completion.usage,
            tool_calls=tuple(
                ToolCall(id=call.id, name=call.function.name, arguments=call.function.arguments)
                for call in choice.message.tool_calls or ()
                if call.type == "function"
            ),
        )

    def _build_response(
        self,
        *,
        content: str,
        model: str,
        finish_reason: str | None,
        refused: bool,
        usage: CompletionUsage | None,
        tool_calls: tuple[ToolCall, ...] = (),
    ) -> ChatResponse:
        """Monta a resposta de domínio — compartilhado por ``chat`` e ``stream``."""
        if refused:
            # Recusa explícita do modelo (campo próprio, separado do conteúdo).
            stop_reason = StopReason.CONTENT_FILTER
        else:
            mapped = _FINISH_REASONS.get(finish_reason or "")
            if mapped is None:
                # function_call é o formato antigo (pré-tools), que não usamos.
                msg = f"Unexpected finish_reason from OpenAI: {finish_reason!r}"
                raise LLMProviderError(msg)
            stop_reason = mapped

        if usage is None:
            # Algumas APIs compatíveis omitem `usage`. Não falhamos, mas registramos.
            logger.warning("llm_usage_missing", provider=self.name, model=model)

        return ChatResponse(
            content=content,
            model=model,
            provider=self.name,
            stop_reason=stop_reason,
            usage=_to_usage(usage),
            tool_calls=tool_calls,
        )


def _to_usage(usage: CompletionUsage | None) -> Usage:
    if usage is None:
        return Usage(input_tokens=0, output_tokens=0)
    details = usage.prompt_tokens_details
    # Na OpenAI, `prompt_tokens` já INCLUI os tokens em cache e `completion_tokens` já inclui os
    # de raciocínio — o oposto da convenção da Anthropic. Só separamos as partes de cache.
    return Usage(
        input_tokens=usage.prompt_tokens,
        output_tokens=usage.completion_tokens,
        cache_read_tokens=(details.cached_tokens or 0) if details else 0,
        cache_write_tokens=(details.cache_write_tokens or 0) if details else 0,
    )


def _response_format(request: ChatRequest) -> ResponseFormatJSONSchema | Omit:
    if request.output_schema is None:
        return openai.omit
    return ResponseFormatJSONSchema(
        type="json_schema",
        json_schema={
            "name": request.output_schema.name,
            "schema": _to_strict_schema(request.output_schema.as_dict()),
            # strict: a OpenAI restringe a geração para seguir o schema exatamente.
            "strict": True,
        },
    )


def _to_strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Adapta um JSON Schema às regras do modo strict da OpenAI.

    - todo objeto tem ``additionalProperties: false``;
    - **todos** os campos ficam em ``required`` — um campo opcional é expresso por aceitar
      ``null`` (o Pydantic já gera ``anyOf: [{...}, {"type": "null"}]`` para ``X | None``);
    - ``default`` é removido (não é aceito no modo strict).
    """
    node = {key: value for key, value in schema.items() if key != "default"}
    if isinstance(node.get("properties"), dict):
        node["properties"] = {k: _to_strict_schema(v) for k, v in node["properties"].items()}
        node["required"] = list(node["properties"])
        node["additionalProperties"] = False
    if isinstance(node.get("items"), dict):
        node["items"] = _to_strict_schema(node["items"])
    for key in ("anyOf", "allOf", "oneOf"):
        if isinstance(node.get(key), list):
            node[key] = [_to_strict_schema(option) for option in node[key]]
    if isinstance(node.get("$defs"), dict):
        node["$defs"] = {k: _to_strict_schema(v) for k, v in node["$defs"].items()}
    return node


def _to_tool_param(tool: ToolSpec) -> ChatCompletionFunctionToolParam:
    return ChatCompletionFunctionToolParam(
        type="function",
        function={
            "name": tool.name,
            "description": tool.description,
            "parameters": _to_strict_schema(tool.input_schema_dict()),
            "strict": True,  # mesmas regras de schema da saída estruturada
        },
    )


def _to_messages(request: ChatRequest) -> list[ChatCompletionMessageParam]:
    messages: list[ChatCompletionMessageParam] = []
    if request.system is not None:
        messages.append(ChatCompletionSystemMessageParam(role="system", content=request.system))
    for message in request.messages:
        messages.extend(_to_message_params(message))
    return messages


def _to_message_params(message: Message) -> list[ChatCompletionMessageParam]:
    """Uma mensagem de domínio pode virar várias na OpenAI (um resultado de tool por mensagem)."""
    match message.role:
        case Role.USER:
            return [ChatCompletionUserMessageParam(role="user", content=message.content)]
        case Role.ASSISTANT:
            # A OpenAI não exige reenviar raciocínio: o turno é reconstruído a partir do domínio.
            assistant = ChatCompletionAssistantMessageParam(
                role="assistant", content=message.content or None
            )
            if message.tool_calls:
                assistant["tool_calls"] = [
                    ChatCompletionMessageFunctionToolCallParam(
                        id=call.id,
                        type="function",
                        function={"name": call.name, "arguments": call.arguments},
                    )
                    for call in message.tool_calls
                ]
            return [assistant]
        case Role.TOOL:
            # A OpenAI não tem campo de erro no resultado: sinalizamos no próprio texto.
            return [
                ChatCompletionToolMessageParam(
                    role="tool",
                    tool_call_id=result.call_id,
                    content=f"Error: {result.content}" if result.is_error else result.content,
                )
                for result in message.tool_results
            ]


def _translate_error(exc: openai.APIError) -> AppError:
    """Mapeia exceções do SDK para erros de domínio.

    A ordem dos ``case`` importa: do mais específico para o mais geral.
    """
    status_code = exc.status_code if isinstance(exc, openai.APIStatusError) else None
    provider_request_id = exc.request_id if isinstance(exc, openai.APIStatusError) else None
    logger.warning(
        "llm_provider_error",
        provider="openai",
        error_type=type(exc).__name__,
        status_code=status_code,
        provider_request_id=provider_request_id,
        provider_message=exc.message,
    )
    details = {"provider": "openai", "provider_request_id": provider_request_id}
    retry_after = (
        parse_retry_after(exc.response.headers) if isinstance(exc, openai.APIStatusError) else None
    )

    error: AppError
    match exc:
        case openai.APITimeoutError():  # subclasse de APIConnectionError: vem antes
            error = LLMTimeoutError("The LLM provider timed out.", details=details)
        case openai.APIConnectionError():
            error = LLMUnavailableError("Could not reach the LLM provider.", details=details)
        case openai.RateLimitError():
            error = LLMRateLimitError(
                "The LLM provider is rate limiting us.",
                details=details,
                retry_after_seconds=retry_after,
            )
        case openai.InternalServerError():
            error = LLMUnavailableError(
                "The LLM provider is unavailable.",
                details=details,
                retry_after_seconds=retry_after,
            )
        case openai.AuthenticationError() | openai.PermissionDeniedError() | openai.NotFoundError():
            error = LLMConfigurationError("The LLM provider is misconfigured.", details=details)
        case openai.BadRequestError() | openai.UnprocessableEntityError():
            error = LLMRequestRejectedError(
                "The LLM provider rejected the request.", details=details
            )
        case _:
            error = LLMProviderError("Unexpected LLM provider error.", details=details)
    return error
