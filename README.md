# llm-service-core

[![CI](https://github.com/LucasCinigalia/llm-service-core/actions/workflows/ci.yml/badge.svg)](https://github.com/LucasCinigalia/llm-service-core/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Fundação reutilizável e pronta para produção para serviços baseados em LLMs: uma API FastAPI
com provedores plugáveis (Anthropic, OpenAI e compatíveis), streaming, saída estruturada, tool
calling, resiliência, custo por request, cache e rate limiting — **sem regra de negócio**, para
servir de ponto de partida.

É o **Projeto 0** da série de boilerplates descrita no repositório central
[`ai-engineering-roadmap`](https://github.com/LucasCinigalia/ai-engineering-roadmap).

## Usar como template

Gere um serviço novo (nome, descrição, provedor padrão, cache e rate limit são perguntados):

```bash
uvx copier copy gh:LucasCinigalia/llm-service-core meu-servico
```

O projeto gerado guarda as respostas em `.copier-answers.yml`; quando este template evoluir,
`uvx copier update` dentro dele traz as mudanças com merge de três vias (as suas alterações são
preservadas, conflitos aparecem como no git). Como funciona por dentro: [`copier.yml`](copier.yml)
e [ADR 0015](docs/adr/0015-copier-template.md); `./scripts/check-template.sh` verifica o template (roda no CI).

## Recursos

| | |
|---|---|
| **Provedores plugáveis** | Anthropic (Claude), OpenAI e APIs compatíveis (Azure OpenAI, vLLM, Ollama) atrás de um port próprio; provider `fake` para dev e testes, sem chave |
| **Streaming** | `POST /v1/chat/stream` via Server-Sent Events; a desconexão do cliente fecha a conexão com o provedor |
| **Saída estruturada** | Objetos Pydantic validados, com *repair loop* quando o modelo erra o schema |
| **Tool calling** | Funções `async` tipadas viram ferramentas; loop com execução paralela, timeout e limite de iterações |
| **Resiliência** | Retry com backoff exponencial + jitter (respeita `Retry-After`) e fallback entre provedores |
| **Custo** | Tokens (inclusive de cache) e custo em `Decimal` por request, com tabela de preços configurável |
| **Prompts versionados** | Arquivos `<nome>/v<N>.md` validados no startup; versão usada em todos os logs |
| **Cache de respostas** | Memória ou Redis, *fail open*; acerto com custo zero |
| **Rate limiting** | Janela deslizante por cliente (memória ou Redis), 429 com `Retry-After` e headers `RateLimit-*` |
| **Operação** | Logs estruturados com `request_id`, health checks de liveness/readiness, envelope de erro único |
| **Entrega** | Imagem Docker multi-stage não-root, docker-compose, CI com lint, mypy strict, testes e cobertura ≥ 95% |

## Arquitetura

Hexagonal (*ports & adapters*): o núcleo define interfaces e a infraestrutura as implementa.

```mermaid
flowchart LR
    http["api/<br/>HTTP, DTOs, middlewares"] --> svc["services/<br/>casos de uso"]
    svc --> dom[["domain/<br/>modelos + ports"]]
    infra["infra/<br/>Anthropic · OpenAI · fake<br/>retry · fallback · cache · Redis"] -. implementa .-> dom
```

O provider usado pelos services é uma pilha de decorators montada pela configuração:
`Caching( Fallback( Retrying(principal), Retrying(reserva) ) )`.

Detalhes, diagramas de sequência e o mapa de pastas: [`docs/architecture.md`](docs/architecture.md).
Por que cada decisão foi tomada: [ADRs em `docs/adr/`](docs/adr/README.md).

## Começando

Requisitos: [uv](https://docs.astral.sh/uv/) (instala o Python certo sozinho) e, opcionalmente,
Docker.

```bash
make install   # dependências + hooks do pre-commit
make dev       # API com auto-reload em http://localhost:8000 (docs interativas em /docs)
```

Sem nenhuma chave, o serviço já responde com o provider `fake`:

```bash
curl -s localhost:8000/v1/chat -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explique RAG em uma frase."}]}'
```

Ou a stack completa em containers (API + Redis):

```bash
make stack     # http://localhost:8000
make down
```

## Configuração

Tudo vem de variáveis de ambiente ou de um `.env` (`cp .env.example .env`). Grupos usam `__`
(`LLM__ANTHROPIC_MODEL`). Configuração inválida impede o serviço de subir.

| Grupo | Principais variáveis | Padrão |
|---|---|---|
| Aplicação | `ENVIRONMENT` (`local`/`test`/`staging`/`production`), `LOG_LEVEL`, `DEBUG` | `local` |
| LLM | `LLM__DEFAULT_PROVIDER` (`fake`/`anthropic`/`openai`), `LLM__FALLBACK_PROVIDERS` | `fake` |
| Anthropic | `LLM__ANTHROPIC_API_KEY`, `LLM__ANTHROPIC_MODEL`, `LLM__ANTHROPIC_EFFORT` | `claude-haiku-5-5` |
| OpenAI | `LLM__OPENAI_API_KEY`, `LLM__OPENAI_MODEL`, `LLM__OPENAI_BASE_URL`, `LLM__OPENAI_REASONING_EFFORT` | `gpt-6-luna` |
| Resiliência | `LLM__RETRY_MAX_ATTEMPTS`, `LLM__RETRY_INITIAL_DELAY_SECONDS`, `LLM__RETRY_MAX_DELAY_SECONDS`, `LLM__REQUEST_TIMEOUT_SECONDS` | 3 tentativas, 60 s |
| Limites | `LLM__MAX_OUTPUT_TOKENS`, `LLM__TOOL_MAX_ITERATIONS`, `LLM__STRUCTURED_OUTPUT_MAX_ATTEMPTS` | 16000, 8, 2 |
| Custo | `LLM__MODEL_PRICES` (JSON, USD por milhão de tokens) | preços oficiais Claude 5.5 |
| Cache | `CACHE__BACKEND` (`none`/`memory`/`redis`), `CACHE__REDIS_URL`, `CACHE__TTL_SECONDS` | `none` |
| Rate limit | `RATE_LIMIT__ENABLED`, `RATE_LIMIT__BACKEND`, `RATE_LIMIT__REQUESTS`, `RATE_LIMIT__WINDOW_SECONDS`, `RATE_LIMIT__CLIENT_ID_HEADER` | desligado |

Exemplo com o Claude e a OpenAI como reserva:

```bash
LLM__DEFAULT_PROVIDER=anthropic
LLM__ANTHROPIC_API_KEY=sk-ant-...
LLM__ANTHROPIC_MODEL=claude-haiku-5-5   # ou claude-sonnet-5-5 / claude-opus-5-5
LLM__FALLBACK_PROVIDERS=["openai"]
LLM__OPENAI_API_KEY=sk-...
```

Todas as opções, comentadas: [`.env.example`](.env.example).

## API

| Método | Rota | Descrição |
|---|---|---|
| `GET` | `/health` | Liveness: o processo responde |
| `GET` | `/health/ready` | Readiness: `ok`, ou `degraded` (200) com o cache fora |
| `POST` | `/v1/chat` | Resposta completa (JSON) |
| `POST` | `/v1/chat/stream` | Resposta aos poucos via SSE: eventos `delta`*, depois `done` ou `error` |

Corpo das rotas de chat: `messages` (obrigatório; `role` `user`/`assistant`), e opcionalmente
`system`, `model`, `max_output_tokens` e `temperature`. Resposta do `/v1/chat`:

```json
{
  "content": "...",
  "model": "claude-haiku-5-5",
  "provider": "anthropic",
  "stop_reason": "end_turn",
  "usage": { "input_tokens": 6, "output_tokens": 8, "total_tokens": 14,
             "cache_read_tokens": 0, "cache_write_tokens": 0 },
  "cost": { "input_usd": "0.0000006", "cache_write_usd": "0", "cache_read_usd": "0",
            "output_usd": "0.000004", "total_usd": "0.0000046" }
}
```

Valores de custo são texto decimal exato (nunca `float` nem notação científica). Toda resposta
traz `X-Request-ID` (o mesmo dos logs). Erros usam sempre o mesmo envelope:

```json
{ "error": { "code": "validation_error", "message": "Request validation failed.",
             "request_id": "652d6ee4...", "details": { "errors": [ ... ] } } }
```

| Status | Quando | `code` |
|---|---|---|
| 422 | Corpo inválido ou request recusado pelo provedor | `validation_error`, `llm_request_rejected` |
| 429 | O cliente passou do **nosso** rate limit (com `Retry-After`) | `rate_limited` |
| 502 | Erro inesperado do provedor | `llm_provider_error` |
| 503 | Provedor fora ou limite da **nossa conta** no provedor (com `Retry-After` se informado) | `llm_unavailable`, `llm_rate_limited` |
| 504 | Timeout do provedor | `llm_timeout` |
| 500 | Configuração inválida (chave, modelo) ou erro interno | `llm_configuration_error`, `internal_error` |

```bash
curl -N localhost:8000/v1/chat/stream -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explique streaming."}]}'
```

## Usando no código

Saída estruturada e tool calling não têm endpoint genérico — o schema e as ferramentas são regra
de negócio de cada projeto. Use os services:

```python
# Saída estruturada: um objeto Pydantic validado
result = await StructuredOutputService(chat_service, settings.llm).generate(request, SupportTicket)
result.output.category

# Tool calling: funções async tipadas viram ferramentas
registry = ToolRegistry([Tool.from_function(get_order_status)])
result = await ToolCallingService(chat_service, settings.llm).run(request, registry)

# Prompts versionados
system = PromptRegistry().get("support_assistant", version=1).render(store="Loja Exemplo")
ChatRequest(system=system.text, prompt_ref=system.ref, messages=(...))
```

Exemplos completos e executáveis (testados no CI): [`docs/examples/`](docs/examples/).
Para adicionar endpoints, provedores, ferramentas e dependências: **[como adaptar](docs/how-to-adapt.md)**.

## Comportamentos importantes

- **Resiliência:** só erros transitórios (timeout, 429/5xx do provedor) são tentados de novo; o
  retry interno dos SDKs fica desligado para não multiplicar tentativas. O fallback troca de
  provedor só nesses erros — uma chave inválida nunca é mascarada.
- **Cache:** só requests sem tools e respostas completas; streaming passa direto. Redis fora não
  quebra nada (*fail open*).
- **Rate limiting:** aplicado em `/v1/`, nunca nos health checks. Identifica o cliente por um
  header (guardado como hash) ou pelo IP; `X-Forwarded-For` só com
  `RATE_LIMIT__TRUST_FORWARDED_FOR=true`. Redis fora → as requisições passam.
- **Logs:** JSON fora do ambiente `local`, com `request_id`, provider, modelo, tokens, latência,
  custo e versão do prompt. O conteúdo das conversas e os segredos nunca são logados.
- **Produção:** `ENVIRONMENT=production` desliga `/docs` e o OpenAPI. Este template **não inclui
  autenticação** — coloque-a no gateway ou num middleware. Checklist em
  [como adaptar](docs/how-to-adapt.md#8-checklist-de-produção).

## Desenvolvimento

```bash
make check     # lint + mypy strict + testes (o mesmo que o CI)
make cov       # testes com cobertura (mínimo 95%)
make up        # Redis local para os testes de integração e para CACHE/RATE_LIMIT com redis
make format    # corrige e formata
make help      # todos os comandos
```

- **Testes** rodam sem rede e sem chave: o provider `fake` e transportes HTTP simulados
  (`httpx2.MockTransport`). Testes de **contrato** garantem que todos os adapters de um port se
  comportam igual. Testes `integration` usam um Redis real e são pulados sem ele
  (`REQUIRE_INTEGRATION=1` transforma o skip em falha, como no CI).
- **CI** ([`ci.yml`](.github/workflows/ci.yml)): lint e tipos; testes em Python 3.12 e 3.13 com Redis;
  build da imagem Docker com smoke test. Dependabot semanal para actions, dependências e imagens.
- **Commits** no padrão [Conventional Commits](https://www.conventionalcommits.org/).

## Documentação

| Documento | Conteúdo |
|---|---|
| [`docs/architecture.md`](docs/architecture.md) | Camadas, composição do provider, fluxo de request e de streaming |
| [`docs/adr/`](docs/adr/README.md) | As decisões de arquitetura e seus porquês |
| [`docs/how-to-adapt.md`](docs/how-to-adapt.md) | Receitas: endpoint novo, prompt, tools, provedor, dependência, produção |
| [`docs/examples/`](docs/examples/) | Saída estruturada e tool calling, executáveis |
| [`src/app/prompts/README.md`](src/app/prompts/README.md) | Convenções dos prompts versionados |

## Licença

[MIT](LICENSE)
