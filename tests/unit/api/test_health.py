from fastapi.testclient import TestClient

from app import __version__
from app.core.config import Settings
from app.infra.cache.memory import InMemoryCache
from app.main import create_app


def test_health_reports_status_version_and_environment(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": __version__, "environment": "test"}


def test_docs_are_available_outside_production(client: TestClient) -> None:
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200


def test_docs_are_disabled_in_production() -> None:
    settings = Settings(_env_file=None, environment="production")

    with TestClient(create_app(settings)) as client:
        assert client.get("/docs").status_code == 404
        assert client.get("/openapi.json").status_code == 404


# --- Readiness --------------------------------------------------------------------------------


class DownCache(InMemoryCache):
    async def ping(self) -> bool:
        return False


def test_readiness_without_cache(client: TestClient) -> None:
    response = client.get("/health/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "checks": {"cache": "disabled"}}


def test_readiness_with_healthy_cache(settings: Settings) -> None:
    with TestClient(create_app(settings, cache=InMemoryCache())) as client:
        response = client.get("/health/ready")

    assert response.json() == {"status": "ok", "checks": {"cache": "ok"}}


def test_cache_down_is_degraded_not_unavailable(settings: Settings) -> None:
    # Cache é opcional: tirar TODAS as réplicas do load balancer por causa dele seria um apagão.
    with TestClient(create_app(settings, cache=DownCache())) as client:
        response = client.get("/health/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "degraded", "checks": {"cache": "unavailable"}}
