"""Middleware de rate limiting (ASGI puro, como o de request ID — ver commit 6).

Para cada requisição em ``path_prefix`` (``/v1/``):
1. identifica o cliente (header configurado, ou IP);
2. registra a requisição no ``RateLimiter`` (janela deslizante, commit 19a);
3. passou do limite → **429** com o envelope de erro e ``Retry-After``;
   dentro do limite → segue, e a resposta ganha os headers ``RateLimit-*``.

Se o armazenamento do limiter (Redis) cair, a requisição PASSA (fail open) — ver D-028.
"""

import hashlib
import math

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.api.errors import error_response, retry_after_header
from app.core.config import RateLimitSettings
from app.core.errors import CacheUnavailableError
from app.core.logging import get_logger
from app.domain.ports import RateLimiter
from app.domain.rate_limit import RateLimitDecision

logger = get_logger(__name__)


class RateLimitMiddleware:
    def __init__(self, app: ASGIApp, *, limiter: RateLimiter, settings: RateLimitSettings) -> None:
        self.app = app
        self._limiter = limiter
        self._settings = settings

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not scope["path"].startswith(self._settings.path_prefix):
            await self.app(scope, receive, send)
            return

        client = self.client_id(scope)
        try:
            decision = await self._limiter.hit(
                client,
                limit=self._settings.requests,
                window_seconds=self._settings.window_seconds,
            )
        except CacheUnavailableError:
            logger.warning("rate_limit_unavailable")
            await self.app(scope, receive, send)
            return

        headers = rate_limit_headers(decision)
        if not decision.allowed:
            logger.warning("rate_limited", client=client, limit=decision.limit)
            response = error_response(
                429,
                "rate_limited",
                "Too many requests. Retry after the time in the Retry-After header.",
                {"limit": decision.limit, "window_seconds": self._settings.window_seconds},
                headers={**headers, **retry_after_header(decision.retry_after_seconds)},
            )
            await response(scope, receive, send)
            return

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                mutable = MutableHeaders(scope=message)
                for name, value in headers.items():
                    mutable.append(name, value)
            await send(message)

        await self.app(scope, receive, send_with_headers)

    def client_id(self, scope: Scope) -> str:
        """Quem é o cliente — a chave do limite."""
        headers = Headers(scope=scope)
        if self._settings.client_id_header and (
            value := headers.get(self._settings.client_id_header)
        ):
            # Guardamos um hash, nunca a chave de API em si (ela iria parar no Redis e nos logs).
            return "key:" + hashlib.sha256(value.encode()).hexdigest()[:24]
        if self._settings.trust_forwarded_for and (forwarded := headers.get("x-forwarded-for")):
            # "cliente, proxy1, proxy2": o primeiro é o cliente original.
            return "ip:" + forwarded.split(",")[0].strip()
        client = scope.get("client")
        return "ip:" + (client[0] if client else "unknown")


def rate_limit_headers(decision: RateLimitDecision) -> dict[str, str]:
    """Headers ``RateLimit-*`` (rascunho de padrão da IETF; o GitHub usa ``X-RateLimit-*``)."""
    return {
        "RateLimit-Limit": str(decision.limit),
        "RateLimit-Remaining": str(decision.remaining),
        "RateLimit-Reset": str(max(1, math.ceil(decision.reset_after_seconds))),
    }
