"""Configuração da aplicação, lida de variáveis de ambiente (12-Factor App).

Ordem de prioridade (maior vence):
    1. Argumentos passados diretamente para ``Settings(...)`` (útil em testes)
    2. Variáveis de ambiente
    3. Arquivo ``.env``
    4. Valores padrão definidos aqui
"""

from decimal import Decimal
from enum import StrEnum
from functools import lru_cache
from typing import Literal, Self

from pydantic import BaseModel, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.domain.llm import ModelPricing, TokenPrices


class Environment(StrEnum):
    LOCAL = "local"
    TEST = "test"
    STAGING = "staging"
    PRODUCTION = "production"


LLMProviderName = Literal["fake", "anthropic", "openai"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]
# Quanto o modelo raciocina antes de responder: menos effort = mais rápido e mais barato.
AnthropicEffort = Literal["low", "medium", "high", "xhigh", "max"]
OpenAIReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]


def default_model_prices() -> dict[str, ModelPricing]:
    """Preços em USD por milhão de tokens.

    Fonte: https://platform.claude.com/docs/en/about-claude/pricing (consultada em 2026-12).
    Preços mudam: confira a página e sobrescreva com LLM__MODEL_PRICES (JSON) quando preciso.
    A chave é o nome do modelo ou um prefixo dele (``gpt-6-luna`` casa ``gpt-6-luna-2026-...``).
    Modelos sem preço aqui (ex.: os da OpenAI) têm custo ``None`` e geram um aviso no log.
    """

    def prices(input_: str, output: str, cache_write: str, cache_read: str) -> TokenPrices:
        return TokenPrices(
            input=Decimal(input_),
            output=Decimal(output),
            cache_write=Decimal(cache_write),
            cache_read=Decimal(cache_read),
        )

    return {
        "claude-haiku-5-5": ModelPricing(
            standard=prices("0.10", "0.50", "0.125", "0.01"),
            # Prompts acima de 100K tokens: todos os tokens do request pelo preço maior.
            long_context=prices("0.50", "2.50", "0.625", "0.05"),
            long_context_threshold_tokens=100_000,
        ),
        "claude-sonnet-5-5": ModelPricing(standard=prices("2", "10", "2.50", "0.10")),
        "claude-opus-5-5": ModelPricing(standard=prices("4", "20", "5", "0.20")),
        "fake-model": ModelPricing(standard=prices("0", "0", "0", "0")),
    }


class LLMSettings(BaseModel):
    """Configurações dos provedores de LLM (variáveis com prefixo ``LLM__``)."""

    default_provider: LLMProviderName = "fake"
    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    request_timeout_seconds: float = Field(default=60.0, gt=0, le=600)
    # Padrão generoso: em modelos com raciocínio (thinking), os tokens de raciocínio também contam
    # no limite. Um valor baixo corta a resposta antes do texto final.
    max_output_tokens: int = Field(default=16000, ge=1, le=32000)
    # Retry: quem tenta de novo é a NOSSA camada (RetryingLLMProvider), com logs e backoff
    # configurável. O retry interno do SDK fica desligado (0) para não multiplicar tentativas.
    sdk_max_retries: int = Field(default=0, ge=0, le=10)
    retry_max_attempts: int = Field(default=3, ge=1, le=10)  # 1 = sem retry
    retry_initial_delay_seconds: float = Field(default=1.0, gt=0, le=60)
    retry_max_delay_seconds: float = Field(default=20.0, gt=0, le=300)
    # Saída estruturada: tentativas no total (1 = sem correção; 2 = uma tentativa de correção).
    structured_output_max_attempts: int = Field(default=2, ge=1, le=5)
    # Tool calling: rodadas modelo → ferramentas → modelo antes de desistir, e tempo por ferramenta.
    tool_max_iterations: int = Field(default=8, ge=1, le=50)
    tool_timeout_seconds: float = Field(default=30.0, gt=0, le=600)

    # Haiku: o modelo mais rápido e barato da Anthropic, ótimo para estudar e para volume.
    # Troque por "claude-sonnet-5-5" ou "claude-opus-5-5" quando precisar de mais capacidade.
    anthropic_model: str = "claude-haiku-5-5"
    # None = padrão do modelo (no Haiku 5.5 e no Opus 5.5, "medium").
    anthropic_effort: AnthropicEffort | None = None
    # Fallback de recusa no servidor: se o modelo recusar por política de segurança, a API refaz
    # a chamada em outro modelo. Ligue só em modelos que suportam (Opus, Sonnet, Fable) —
    # o Haiku 5.5 não tem fallback e recusa a requisição se receber uma lista de modelos.
    anthropic_refusal_fallback: bool = False

    # Modelos da OpenAI mudam rápido: confira a lista atual em https://platform.openai.com/docs/models
    openai_model: str = "gpt-6-luna"
    # Para APIs compatíveis com OpenAI: Azure OpenAI, vLLM, Ollama, LM Studio, Groq...
    openai_base_url: str | None = None
    # Só para modelos de raciocínio. None = padrão do modelo.
    openai_reasoning_effort: OpenAIReasoningEffort | None = None

    # Providers de reserva, na ordem, usados quando o principal falha com erro transitório
    # (mesmo depois do retry). Ex.: LLM__FALLBACK_PROVIDERS='["openai"]'
    fallback_providers: list[LLMProviderName] = Field(default_factory=list)

    # Tabela de preços por modelo (ver default_model_prices). Substitui a padrão por inteiro.
    model_prices: dict[str, ModelPricing] = Field(default_factory=default_model_prices)

    @model_validator(mode="after")
    def _validate_providers(self) -> Self:
        chain = [self.default_provider, *self.fallback_providers]
        if len(set(chain)) != len(chain):
            msg = "fallback_providers must not repeat providers (nor include default_provider)"
            raise ValueError(msg)
        # Fail fast para TODOS os providers da cadeia: um fallback sem chave só seria
        # descoberto no pior momento — quando o principal já está fora do ar.
        for provider in chain:
            self._require_settings_for(provider)
        return self

    def _require_settings_for(self, provider: LLMProviderName) -> None:
        required_keys: dict[str, SecretStr | None] = {
            "anthropic": self.anthropic_api_key,
            "openai": self.openai_api_key,
        }
        if provider in required_keys and required_keys[provider] is None:
            env_var = f"LLM__{provider.upper()}_API_KEY"
            msg = f"provider {provider!r} requires {env_var} to be set"
            raise ValueError(msg)
        if provider == "openai" and not self.openai_model:
            msg = "provider 'openai' requires a non-empty LLM__OPENAI_MODEL"
            raise ValueError(msg)


CacheBackend = Literal["none", "memory", "redis"]


class CacheSettings(BaseModel):
    """Cache de respostas (variáveis com prefixo ``CACHE__``)."""

    # none: desligado | memory: no processo (dev/testes) | redis: compartilhado (produção)
    backend: CacheBackend = "none"
    redis_url: str = "redis://localhost:6379/0"
    ttl_seconds: int = Field(default=3600, ge=1, le=7 * 24 * 3600)
    # Prefixo das chaves: isola de outros dados no mesmo Redis. O "v1" permite invalidar TODO
    # o cache de uma vez mudando para "v2" (ex.: depois de mudar o formato das entradas).
    key_prefix: str = "llm-cache:v1:"


RateLimitBackend = Literal["memory", "redis"]


class RateLimitSettings(BaseModel):
    """Rate limiting das rotas da API (variáveis com prefixo ``RATE_LIMIT__``)."""

    enabled: bool = False
    backend: RateLimitBackend = "memory"  # memory: só dev/1 réplica; redis: produção
    redis_url: str = "redis://localhost:6379/0"
    requests: int = Field(default=60, ge=1)  # requisições permitidas...
    window_seconds: int = Field(default=60, ge=1, le=86_400)  # ...por janela deslizante
    path_prefix: str = "/v1/"  # só estas rotas são limitadas (health checks ficam de fora)
    # Identificação do cliente: o valor deste header (ex.: "X-API-Key"), se presente; senão o IP.
    client_id_header: str | None = None
    # Só ligue atrás de um proxy/load balancer CONFIÁVEL, que sobrescreve este header.
    # Sem isso, qualquer cliente inventa um X-Forwarded-For e foge do limite.
    trust_forwarded_for: bool = False


class Settings(BaseSettings):
    """Configuração raiz. Cada grupo aninhado vira um prefixo: ``LLM__DEFAULT_PROVIDER``."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )

    app_name: str = "llm-service-core"
    environment: Environment = Environment.LOCAL
    debug: bool = False
    log_level: LogLevel = "INFO"

    llm: LLMSettings = Field(default_factory=LLMSettings)
    cache: CacheSettings = Field(default_factory=CacheSettings)
    rate_limit: RateLimitSettings = Field(default_factory=RateLimitSettings)

    @property
    def json_logs(self) -> bool:
        """Logs legíveis para humanos só no dev local; JSON em qualquer outro ambiente."""
        return self.environment is not Environment.LOCAL

    @model_validator(mode="after")
    def _forbid_debug_in_production(self) -> Self:
        if self.environment is Environment.PRODUCTION and self.debug:
            msg = "debug must be disabled in production"
            raise ValueError(msg)
        return self


@lru_cache
def get_settings() -> Settings:
    """Retorna a instância única de configuração (lida uma vez, reutilizada depois)."""
    return Settings()
