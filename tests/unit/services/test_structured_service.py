import json
from typing import Literal

import pytest
from pydantic import BaseModel, Field

from app.core.config import LLMSettings
from app.core.errors import StructuredOutputError
from app.domain.llm import ChatRequest, ChatResponse, Message, Role, StopReason, Usage
from app.infra.llm.fake import FakeLLMProvider
from app.services.chat import ChatService
from app.services.structured import StructuredOutputService


class Ticket(BaseModel):
    category: Literal["billing", "bug", "question"]
    priority: int = Field(ge=1, le=5)
    summary: str = Field(max_length=40)


VALID = json.dumps({"category": "bug", "priority": 2, "summary": "App fecha ao abrir"})


@pytest.fixture
def fake() -> FakeLLMProvider:
    return FakeLLMProvider()


def make_service(fake: FakeLLMProvider, max_attempts: int = 2) -> StructuredOutputService:
    settings = LLMSettings(structured_output_max_attempts=max_attempts)
    return StructuredOutputService(ChatService(fake, settings), settings)


def make_request() -> ChatRequest:
    return ChatRequest(
        messages=(Message(role=Role.USER, content="O app fecha sozinho quando abro."),),
        system="Classifique o ticket de suporte.",
    )


async def test_returns_a_validated_pydantic_object(fake: FakeLLMProvider) -> None:
    fake.enqueue(VALID)

    result = await make_service(fake).generate(make_request(), Ticket)

    assert isinstance(result.output, Ticket)
    assert result.output.category == "bug"
    assert result.attempts == 1
    assert result.response.provider == "fake"


async def test_sends_the_schema_of_the_requested_model(fake: FakeLLMProvider) -> None:
    fake.enqueue(VALID)

    await make_service(fake).generate(make_request(), Ticket)

    [sent] = fake.requests
    assert sent.output_schema is not None
    assert sent.output_schema.name == "Ticket"
    assert sent.output_schema.as_dict() == Ticket.model_json_schema()
    assert sent.system == "Classifique o ticket de suporte."  # o resto do request é preservado


async def test_repairs_invalid_output_by_showing_the_errors(fake: FakeLLMProvider) -> None:
    # priority fora do intervalo: o schema da Anthropic nem recebe essa regra — só o Pydantic pega.
    invalid = json.dumps({"category": "bug", "priority": 9, "summary": "x"})
    fake.enqueue(invalid, VALID)

    result = await make_service(fake).generate(make_request(), Ticket)

    assert result.attempts == 2
    assert result.output.priority == 2
    first, second = fake.requests
    assert len(second.messages) == len(first.messages) + 2
    assistant_turn, repair_turn = second.messages[-2:]
    assert assistant_turn.role is Role.ASSISTANT
    assert assistant_turn.content == invalid
    assert repair_turn.role is Role.USER
    assert "priority" in repair_turn.content  # o modelo vê ONDE errou


async def test_repairs_malformed_json(fake: FakeLLMProvider) -> None:
    fake.enqueue('{"category": "bug", "priority": 2', VALID)

    result = await make_service(fake).generate(make_request(), Ticket)

    assert result.attempts == 2


async def test_gives_up_after_max_attempts(fake: FakeLLMProvider) -> None:
    fake.enqueue("nada de JSON", "ainda nada", "nunca")

    with pytest.raises(StructuredOutputError) as exc_info:
        await make_service(fake, max_attempts=2).generate(make_request(), Ticket)

    assert len(fake.requests) == 2
    details = exc_info.value.details
    assert details["attempts"] == 2
    assert details["schema"] == "Ticket"
    assert details["errors"]
    assert "nada de JSON" not in json.dumps(details)  # o conteúdo gerado não vaza nos detalhes


async def test_without_repair_a_single_failure_is_final(fake: FakeLLMProvider) -> None:
    fake.enqueue("inválido", VALID)

    with pytest.raises(StructuredOutputError):
        await make_service(fake, max_attempts=1).generate(make_request(), Ticket)

    assert len(fake.requests) == 1


@pytest.mark.parametrize("stop_reason", [StopReason.MAX_TOKENS, StopReason.CONTENT_FILTER])
async def test_truncated_or_refused_output_is_not_repaired(
    fake: FakeLLMProvider, stop_reason: StopReason
) -> None:
    fake.enqueue(
        ChatResponse(
            content='{"category": "bu',
            model="fake-model",
            provider="fake",
            stop_reason=stop_reason,
            usage=Usage(input_tokens=1, output_tokens=1),
        )
    )

    with pytest.raises(StructuredOutputError) as exc_info:
        await make_service(fake).generate(make_request(), Ticket)

    assert exc_info.value.details["stop_reason"] == stop_reason.value
    assert len(fake.requests) == 1  # pedir para "corrigir" não resolveria: não tentamos de novo


async def test_works_with_the_fake_default_response(fake: FakeLLMProvider) -> None:
    # Sem resposta programada, o fake gera um exemplo válido a partir do schema.
    result = await make_service(fake).generate(make_request(), Ticket)

    assert result.output.category == "billing"
    assert result.output.priority == 1


# --- Custo total ------------------------------------------------------------------------------


async def test_spend_includes_the_failed_attempts() -> None:
    fake = FakeLLMProvider(
        ['{"category": "bug", "priority": 9, "summary": "x"}', VALID], model="claude-haiku-5-5"
    )

    result = await make_service(fake).generate(make_request(), Ticket)

    assert result.spend.calls == 2
    assert result.response.cost is not None
    assert result.spend.cost is not None
    # A resposta final custou menos que o total: a tentativa inválida também foi paga.
    assert result.spend.cost.total_usd > result.response.cost.total_usd
    assert result.spend.usage.output_tokens > result.response.usage.output_tokens


async def test_failure_reports_what_was_already_spent() -> None:
    fake = FakeLLMProvider(["inválido", "inválido"], model="claude-haiku-5-5")

    with pytest.raises(StructuredOutputError) as exc_info:
        await make_service(fake).generate(make_request(), Ticket)

    assert exc_info.value.details["total_cost_usd"] not in (None, "0")
