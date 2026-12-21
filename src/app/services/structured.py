"""Caso de uso: obter do LLM um objeto Pydantic validado, em vez de texto livre.

Uso::

    class Ticket(BaseModel):
        category: Literal["billing", "bug", "question"]
        summary: str = Field(max_length=200)

    result = await structured.generate(request, Ticket)
    result.output.category   # já validado — tipo `Ticket`, não `str`

Como funciona:
1. O schema do modelo Pydantic vai junto do request (``output_schema``); cada provider usa o seu
   recurso nativo de saída estruturada (a geração é *restrita* ao schema).
2. A resposta é validada **do nosso lado** com o Pydantic — os providers não garantem tudo (ex.:
   ``max_length`` e ``minimum`` não são aplicados pela Anthropic, só sugeridos ao modelo).
3. Se a validação falhar, pedimos ao modelo que corrija, mostrando os erros (*repair loop*).
"""

from dataclasses import dataclass

from pydantic import BaseModel, ValidationError

from app.core.config import LLMSettings
from app.core.errors import StructuredOutputError
from app.core.logging import get_logger
from app.domain.llm import (
    ChatRequest,
    ChatResponse,
    Message,
    OutputSchema,
    Role,
    StopReason,
    format_usd,
)
from app.services.chat import ChatService
from app.services.costs import SpendSummary
from app.services.validation import summarize_validation_error

logger = get_logger(__name__)

REPAIR_PROMPT = (
    "Your previous response did not match the required JSON schema.\n"
    "Validation errors:\n{errors}\n"
    "Respond again with only a JSON value that matches the schema."
)


@dataclass(frozen=True)
class StructuredResult[T: BaseModel]:
    output: T
    response: ChatResponse  # da tentativa que deu certo (tokens, modelo, stop_reason)
    attempts: int
    spend: SpendSummary  # uso e custo de TODAS as tentativas, inclusive as que falharam


class StructuredOutputService:
    def __init__(self, chat: ChatService, settings: LLMSettings) -> None:
        # Composição: reaproveita o ChatService (padrões, logs, métricas) em vez de duplicá-lo.
        self._chat = chat
        self._max_attempts = settings.structured_output_max_attempts

    async def generate[T: BaseModel](
        self, request: ChatRequest, output_type: type[T]
    ) -> StructuredResult[T]:
        schema = OutputSchema.from_model(output_type)
        current = request.model_copy(update={"output_schema": schema})
        log = logger.bind(schema=schema.name)
        responses: list[ChatResponse] = []

        for attempt in range(1, self._max_attempts + 1):
            response = await self._chat.chat(current)
            responses.append(response)
            _ensure_complete(response, schema, attempt, SpendSummary.of(responses))

            try:
                output = output_type.model_validate_json(response.content)
            except ValidationError as exc:
                errors = summarize_validation_error(exc)
                log.warning("structured_output_invalid", attempt=attempt, error_count=len(errors))
                if attempt == self._max_attempts:
                    msg = "The LLM did not produce output matching the schema."
                    raise StructuredOutputError(
                        msg,
                        details={
                            "schema": schema.name,
                            "attempts": attempt,
                            "errors": errors,
                            **_spend_details(SpendSummary.of(responses)),
                        },
                    ) from exc
                current = _with_repair_turn(current, response, errors)
                continue

            spend = SpendSummary.of(responses)
            log.info("structured_output_generated", attempts=attempt, **spend.log_fields())
            return StructuredResult(output=output, response=response, attempts=attempt, spend=spend)

        # Inalcançável (o laço sempre retorna ou levanta), mas deixa o mypy e o leitor tranquilos.
        msg = "structured_output_max_attempts must be >= 1"
        raise AssertionError(msg)


def _spend_details(spend: SpendSummary) -> dict[str, object]:
    """O que já foi gasto, para constar no erro: falhas também custam."""
    return {"total_cost_usd": format_usd(spend.cost.total_usd) if spend.cost else None}


def _ensure_complete(
    response: ChatResponse, schema: OutputSchema, attempt: int, spend: SpendSummary
) -> None:
    """Respostas cortadas ou recusadas não são JSON confiável — e tentar corrigir não ajuda."""
    reasons = {
        StopReason.MAX_TOKENS: "The structured output was truncated (max_output_tokens reached).",
        StopReason.CONTENT_FILTER: "The LLM declined to produce the structured output.",
    }
    if response.stop_reason in reasons:
        raise StructuredOutputError(
            reasons[response.stop_reason],
            details={
                "schema": schema.name,
                "attempts": attempt,
                "stop_reason": response.stop_reason.value,
                **_spend_details(spend),
            },
        )


def _with_repair_turn(
    request: ChatRequest, response: ChatResponse, errors: list[dict[str, str]]
) -> ChatRequest:
    """Acrescenta a resposta inválida e um pedido de correção ao fim da conversa."""
    listed = "\n".join(f"- {error['loc']}: {error['msg']}" for error in errors)
    return request.model_copy(
        update={
            "messages": (
                *request.messages,
                Message(role=Role.ASSISTANT, content=response.content or "(empty response)"),
                Message(role=Role.USER, content=REPAIR_PROMPT.format(errors=listed)),
            )
        }
    )
