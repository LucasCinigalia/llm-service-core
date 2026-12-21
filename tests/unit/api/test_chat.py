from collections.abc import Callable
from decimal import Decimal
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.api.middleware import REQUEST_ID_HEADER
from app.core.config import LLMSettings, Settings
from app.core.errors import ExternalServiceError
from app.domain.llm import ChatRequest, Message, ModelPricing, PromptRef, Role, TokenPrices
from app.infra.llm.fake import FakeLLMProvider
from app.main import create_app
from app.services.chat import ChatService

LogReader = Callable[[], list[dict[str, Any]]]  # tipo da fixture `logs` (conftest.py)


def body(**overrides: Any) -> dict[str, Any]:
    return {"messages": [{"role": "user", "content": "Olá!"}], **overrides}


def test_returns_completion_from_the_configured_provider(client: TestClient) -> None:
    response = client.post("/v1/chat", json=body())

    assert response.status_code == 200
    assert response.json() == {
        "content": "[fake] Olá!",
        "model": "fake-model",
        "provider": "fake",
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 1,
            "output_tokens": 2,
            "total_tokens": 3,
            "cache_read_tokens": 0,
            "cache_write_tokens": 0,
        },
        # O fake tem preço zero na tabela. Decimal vira texto no JSON (exato, sem float).
        "cost": {
            "input_usd": "0",
            "cache_write_usd": "0",
            "cache_read_usd": "0",
            "output_usd": "0",
            "total_usd": "0",
        },
    }


def test_translates_http_body_into_domain_request(
    client: TestClient, fake_llm: FakeLLMProvider
) -> None:
    client.post(
        "/v1/chat",
        json={
            "messages": [
                {"role": "user", "content": "Oi"},
                {"role": "assistant", "content": "Olá! Como posso ajudar?"},
                {"role": "user", "content": "Resuma isto."},
            ],
            "system": "Seja conciso.",
            "model": "fake-large",
            "temperature": 0.3,
        },
    )

    [sent] = fake_llm.requests
    assert [m.role for m in sent.messages] == [Role.USER, Role.ASSISTANT, Role.USER]
    assert sent.system == "Seja conciso."
    assert sent.model == "fake-large"
    assert sent.temperature == 0.3
    assert sent.max_output_tokens == 16000  # padrão da configuração aplicado pelo service


@pytest.mark.parametrize(
    ("invalid_body", "field"),
    [
        ({"messages": []}, "messages"),
        ({"messages": [{"role": "system", "content": "x"}]}, "role"),
        ({"messages": [{"role": "user", "content": ""}]}, "content"),
        (body(temperature=5), "temperature"),
        (body(max_output_tokens=0), "max_output_tokens"),
        (body(unknown_field=True), "unknown_field"),
    ],
)
def test_rejects_invalid_bodies_with_standard_envelope(
    client: TestClient, fake_llm: FakeLLMProvider, invalid_body: dict[str, Any], field: str
) -> None:
    response = client.post("/v1/chat", json=invalid_body)

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "validation_error"
    assert field in str(error["details"])
    assert fake_llm.requests == []  # nada chegou ao provider


def test_provider_failure_returns_502(client: TestClient, fake_llm: FakeLLMProvider) -> None:
    fake_llm.enqueue(ExternalServiceError("Anthropic is overloaded"))

    response = client.post("/v1/chat", json=body())

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "external_service_error"


def test_logs_llm_metrics_with_request_id(client: TestClient, logs: LogReader) -> None:
    logs()

    response = client.post("/v1/chat", json=body())

    [completed] = [r for r in logs() if r["event"] == "llm_request_completed"]
    assert completed["request_id"] == response.headers[REQUEST_ID_HEADER]
    assert completed["provider"] == "fake"
    assert completed["model"] == "fake-model"
    assert completed["input_tokens"] == 1
    assert completed["output_tokens"] == 2
    assert completed["latency_ms"] >= 0
    assert "Olá" not in str(completed)  # conteúdo da conversa não vai para os logs


def test_warns_when_response_is_truncated(
    client: TestClient, fake_llm: FakeLLMProvider, logs: LogReader
) -> None:
    fake_llm.enqueue("x" * 400)
    logs()

    response = client.post("/v1/chat", json=body(max_output_tokens=10))

    assert response.json()["stop_reason"] == "max_tokens"
    [warning] = [r for r in logs() if r["event"] == "llm_response_truncated"]
    assert warning["level"] == "warning"
    assert warning["max_output_tokens"] == 10


def test_logs_provider_failures(
    client: TestClient, fake_llm: FakeLLMProvider, logs: LogReader
) -> None:
    fake_llm.enqueue(ExternalServiceError("down"))
    logs()

    client.post("/v1/chat", json=body())

    [failed] = [r for r in logs() if r["event"] == "llm_request_failed"]
    assert failed["error_code"] == "external_service_error"
    assert failed["provider"] == "fake"


async def test_logs_the_prompt_version_of_each_call(
    fake_llm: FakeLLMProvider, logs: LogReader
) -> None:
    logs()
    request = ChatRequest(
        messages=(Message(role=Role.USER, content="oi"),),
        system="Você atende a Acme.",
        prompt_ref=PromptRef(name="greeting", version=2),
    )

    await ChatService(fake_llm, LLMSettings()).chat(request)

    [completed] = [r for r in logs() if r["event"] == "llm_request_completed"]
    assert completed["prompt"] == "greeting@v2"
    assert fake_llm.requests[0].system == "Você atende a Acme."


def test_cost_is_serialized_as_fixed_point_decimal_text() -> None:
    # Preços do Haiku para o modelo do fake: 1 token de entrada custa 1E-7 USD.
    haiku = ModelPricing(
        standard=TokenPrices(
            input=Decimal("0.10"),
            output=Decimal("0.50"),
            cache_write=Decimal("0.125"),
            cache_read=Decimal("0.01"),
        )
    )
    settings = Settings(
        _env_file=None, environment="test", llm=LLMSettings(model_prices={"fake-model": haiku})
    )

    with TestClient(create_app(settings)) as client:
        cost = client.post("/v1/chat", json=body()).json()["cost"]

    assert cost == {
        "input_usd": "0.0000001",  # str(Decimal) daria "1E-7"
        "cache_write_usd": "0",  # str(Decimal) daria "0.000"
        "cache_read_usd": "0",
        "output_usd": "0.000001",
        "total_usd": "0.0000011",
    }


def test_openapi_documents_costs_as_strings(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()["components"]["schemas"]["CostOut"]

    assert schema["properties"]["total_usd"]["type"] == "string"
