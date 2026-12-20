# llm-service-core

[![CI](https://github.com/LucasCinigalia/llm-service-core/actions/workflows/ci.yml/badge.svg)](https://github.com/LucasCinigalia/llm-service-core/actions/workflows/ci.yml)

Fundação reutilizável para serviços baseados em LLMs — Projeto 0 da série de boilerplates
descrita no repositório central
[`ai-engineering-roadmap`](https://github.com/LucasCinigalia/ai-engineering-roadmap).

> 🚧 Em construção, commit a commit.

## Requisitos

- [uv](https://docs.astral.sh/uv/)

## Começando

```bash
make install   # instala dependências e hooks do pre-commit
make check     # lint + checagem de tipos + testes
make dev       # sobe a API em http://localhost:8000 (docs em /docs)
make help      # lista todos os comandos
```

## Configuração

Toda a configuração vem de variáveis de ambiente (ou de um arquivo `.env`):

```bash
cp .env.example .env
```

Sem nenhuma chave de API o serviço já funciona com o provider `fake`. Para usar o Claude:

```bash
LLM__DEFAULT_PROVIDER=anthropic
LLM__ANTHROPIC_API_KEY=sk-ant-...
LLM__ANTHROPIC_MODEL=claude-haiku-5-5   # padrão; ou claude-sonnet-5-5 / claude-opus-5-5
LLM__ANTHROPIC_EFFORT=low               # opcional: low | medium | high | xhigh | max
```

Para usar a OpenAI (ou qualquer API compatível — Azure OpenAI, vLLM, Ollama):

```bash
LLM__DEFAULT_PROVIDER=openai
LLM__OPENAI_API_KEY=sk-...
LLM__OPENAI_MODEL=gpt-6-luna                     # padrão
LLM__OPENAI_BASE_URL=http://localhost:11434/v1   # opcional, ex.: Ollama
```
 Veja
[`.env.example`](.env.example) para todas as opções e `src/app/core/config.py` para a validação.

## Endpoints

| Método | Rota | Descrição |
|---|---|---|
| `GET` | `/health` | Liveness |
| `GET` | `/health/ready` | Readiness (`ok` / `degraded` quando o cache está fora) |
| `POST` | `/v1/chat` | Resposta completa (JSON) |
| `POST` | `/v1/chat/stream` | Resposta aos poucos via Server-Sent Events (`delta`*, `done` ou `error`) |

```bash
curl -N localhost:8000/v1/chat/stream -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explique streaming."}]}'
```

## Saída estruturada

Em vez de texto livre, peça ao LLM um objeto Pydantic já validado:

```python
result = await StructuredOutputService(chat_service, settings.llm).generate(request, SupportTicket)
result.output.category  # tipo SupportTicket
```

Exemplo completo: [`docs/examples/structured_output.py`](docs/examples/structured_output.py)
(`uv run python docs/examples/structured_output.py`).

## Tool calling

Funções `async` com tipos e docstring viram ferramentas; o serviço executa o loop
modelo → ferramentas → modelo até a resposta final:

```python
async def get_order_status(order_id: str) -> str:
    """Consulta o status de entrega de um pedido pelo código."""


registry = ToolRegistry([Tool.from_function(get_order_status)])
result = await ToolCallingService(chat_service, settings.llm).run(request, registry)
```

Exemplo completo: [`docs/examples/tool_calling.py`](docs/examples/tool_calling.py)
(`uv run python docs/examples/tool_calling.py`).

## Resiliência

Falhas transitórias (timeout, 429, 5xx, sobrecarga) são tentadas de novo com backoff exponencial
e jitter, respeitando o `Retry-After`. Com providers de reserva, se o principal continuar falhando,
a chamada passa para o próximo:

```bash
LLM__DEFAULT_PROVIDER=anthropic
LLM__FALLBACK_PROVIDERS=["openai"]   # Fallback(Retrying(anthropic), Retrying(openai))
LLM__RETRY_MAX_ATTEMPTS=3
```

## Prompts versionados

System prompts vivem em arquivos (`src/app/prompts/<nome>/v<N>.md`), com metadados e variáveis
validados quando a aplicação sobe. Cada chamada registra a versão usada (`prompt=nome@vN` nos logs):

```python
system = PromptRegistry().get("support_assistant", version=1).render(store="Loja Exemplo")
ChatRequest(system=system.text, prompt_ref=system.ref, messages=(...))
```

Convenções em [`src/app/prompts/README.md`](src/app/prompts/README.md).

## Cache de respostas

Requests idênticos (sem ferramentas) podem ser respondidos do cache: custo zero e milissegundos
de latência. Se o Redis cair, a aplicação segue sem cache (`/health/ready` mostra `degraded`).

```bash
make up                      # sobe o Redis (docker compose)
CACHE__BACKEND=redis make dev
```

## Rate limiting

Limite de requisições por cliente nas rotas `/v1/` (janela deslizante). Acima do limite: **429**
com `Retry-After`; toda resposta traz `RateLimit-Limit`, `RateLimit-Remaining` e `RateLimit-Reset`.

```bash
RATE_LIMIT__ENABLED=true
RATE_LIMIT__BACKEND=redis            # limite compartilhado entre réplicas
RATE_LIMIT__REQUESTS=60              # por janela de RATE_LIMIT__WINDOW_SECONDS (60)
RATE_LIMIT__CLIENT_ID_HEADER=X-API-Key   # sem isso, limita por IP
```

## Docker

Imagem de produção multi-stage (uv no estágio de build; no runtime só Python + virtualenv, sem
dependências de dev nem código-fonte), rodando como usuário não-root e com `HEALTHCHECK` no `/health`.

```bash
make stack                   # build + API (http://localhost:8000) + Redis
make down                    # derruba tudo
make image                   # só o build: llm-service-core:local
```

Na stack, a API lê o `.env` (se existir) e usa o Redis do compose para cache e rate limiting.
Variáveis exportadas no shell **não** chegam ao container: configure pelo `.env`.

## CI

O workflow [`ci.yml`](.github/workflows/ci.yml) roda a cada push na `main` e em todo pull request:

| Job | O que verifica |
|---|---|
| Lint & types | `make lint` (ruff) e `make typecheck` (mypy strict) |
| Tests | `make cov` em Python 3.12 e 3.13, com Redis real e cobertura mínima de 95% |
| Docker image | build da imagem (cache de camadas) + smoke test do `/health` |

No CI, `REQUIRE_INTEGRATION=1` faz um teste `integration` sem o serviço **falhar** em vez de ser
pulado. O Dependabot abre PRs semanais para actions, dependências Python e imagens base.
