import io
import logging
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from starlette.types import Receive, Scope, Send

from app.api.middleware import REQUEST_ID_HEADER
from app.api.rate_limit import RateLimitMiddleware
from app.core.config import RateLimitSettings, Settings
from app.core.errors import CacheUnavailableError, LLMRateLimitError
from app.domain.rate_limit import RateLimitDecision
from app.infra.llm.fake import FakeLLMProvider
from app.infra.ratelimit.memory import InMemoryRateLimiter
from app.main import create_app

BODY = {"messages": [{"role": "user", "content": "oi"}]}


def make_client(limiter: Any = None, **rate_limit: Any) -> TestClient:
    settings = Settings(
        _env_file=None,
        environment="test",
        rate_limit=RateLimitSettings(enabled=True, requests=2, window_seconds=60, **rate_limit),
    )
    app = create_app(
        settings,
        llm_provider=FakeLLMProvider(),
        rate_limiter=limiter or InMemoryRateLimiter(),
    )
    return TestClient(app)


@pytest.fixture
def client() -> Iterator[TestClient]:
    with make_client() as test_client:
        yield test_client


def test_allows_requests_within_the_limit_with_rate_limit_headers(client: TestClient) -> None:
    first = client.post("/v1/chat", json=BODY)
    second = client.post("/v1/chat", json=BODY)

    assert first.status_code == second.status_code == 200
    assert first.headers["RateLimit-Limit"] == "2"
    assert (first.headers["RateLimit-Remaining"], second.headers["RateLimit-Remaining"]) == (
        "1",
        "0",
    )
    assert int(first.headers["RateLimit-Reset"]) >= 1


def test_rejects_with_429_and_retry_after_over_the_limit(client: TestClient) -> None:
    client.post("/v1/chat", json=BODY)
    client.post("/v1/chat", json=BODY)

    response = client.post("/v1/chat", json=BODY)

    assert response.status_code == 429
    assert int(response.headers["Retry-After"]) >= 1
    error = response.json()["error"]
    assert error["code"] == "rate_limited"
    assert error["request_id"] == response.headers[REQUEST_ID_HEADER]  # dentro do middleware
    assert error["details"] == {"limit": 2, "window_seconds": 60}


def test_streaming_routes_are_limited_too(client: TestClient) -> None:
    client.post("/v1/chat", json=BODY)
    client.post("/v1/chat", json=BODY)

    assert client.post("/v1/chat/stream", json=BODY).status_code == 429


def test_health_checks_are_never_limited(client: TestClient) -> None:
    statuses = {client.get("/health").status_code for _ in range(5)}

    assert statuses == {200}  # o orquestrador nunca pode levar 429 no health check


def test_clients_are_identified_by_the_configured_header() -> None:
    with make_client(client_id_header="X-API-Key") as client:
        alice = [client.post("/v1/chat", json=BODY, headers={"X-API-Key": "a"}) for _ in range(3)]
        bob = client.post("/v1/chat", json=BODY, headers={"X-API-Key": "b"})

    assert [r.status_code for r in alice] == [200, 200, 429]
    assert bob.status_code == 200  # cada chave tem o seu limite


async def _noop_app(scope: Scope, receive: Receive, send: Send) -> None:
    return None


def test_api_keys_are_hashed_before_use() -> None:
    middleware = RateLimitMiddleware(
        _noop_app,
        limiter=InMemoryRateLimiter(),
        settings=RateLimitSettings(client_id_header="X-API-Key"),
    )
    scope: Scope = {
        "type": "http",
        "headers": [(b"x-api-key", b"sk-secret-123")],
        "client": ("1.2.3.4", 1),
    }

    client_id = middleware.client_id(scope)

    assert client_id.startswith("key:")
    assert "sk-secret-123" not in client_id  # a chave nunca vai para o Redis nem para os logs


def test_forwarded_for_is_ignored_unless_trusted() -> None:
    # Sem confiança: o cliente "inventa" outro IP a cada requisição — e não adianta.
    with make_client() as client:
        statuses = [
            client.post("/v1/chat", json=BODY, headers={"X-Forwarded-For": f"10.0.0.{i}"})
            for i in range(3)
        ]
    assert [r.status_code for r in statuses] == [200, 200, 429]

    # Atrás de um proxy confiável: o primeiro IP do header é o cliente real.
    with make_client(trust_forwarded_for=True) as client:
        statuses = [
            client.post("/v1/chat", json=BODY, headers={"X-Forwarded-For": f"10.0.0.{i}, 1.1.1.1"})
            for i in range(3)
        ]
    assert [r.status_code for r in statuses] == [200, 200, 200]


class DownLimiter(InMemoryRateLimiter):
    async def hit(self, key: str, *, limit: int, window_seconds: int) -> RateLimitDecision:
        raise CacheUnavailableError("redis down")


def test_requests_pass_when_the_limiter_store_is_down() -> None:
    with make_client(DownLimiter()) as client:
        # Captura os logs DESTE app (make_client reconfigura o logging).
        buffer = io.StringIO()
        for handler in logging.getLogger().handlers:
            if isinstance(handler, logging.StreamHandler):
                handler.setStream(buffer)
        statuses = [client.post("/v1/chat", json=BODY).status_code for _ in range(5)]

    assert statuses == [200] * 5  # fail open
    assert '"rate_limit_unavailable"' in buffer.getvalue()


def test_disabled_by_default(settings: Settings) -> None:
    with TestClient(create_app(settings, llm_provider=FakeLLMProvider())) as client:
        response = client.post("/v1/chat", json=BODY)

    assert "RateLimit-Limit" not in response.headers


def test_provider_rate_limits_also_send_retry_after(settings: Settings) -> None:
    # 503 (o PROVIDER nos limitou) também informa quanto esperar, quando o provider informa.
    fake = FakeLLMProvider([LLMRateLimitError("429 upstream", retry_after_seconds=7.2)])
    with TestClient(create_app(settings, llm_provider=fake)) as client:
        response = client.post("/v1/chat", json=BODY)

    assert response.status_code == 503
    assert response.headers["Retry-After"] == "8"  # arredondado para CIMA
