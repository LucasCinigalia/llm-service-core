# Arquitetura

O `llm-service-core` segue a **arquitetura hexagonal** (*ports & adapters*): o núcleo (domínio +
casos de uso) define as interfaces de que precisa (**ports**) e a infraestrutura as implementa
(**adapters**). HTTP, SDKs de LLM e Redis ficam na borda; trocá-los não toca no núcleo.

As decisões por trás de cada parte estão nos [ADRs](adr/README.md).

## Camadas e dependências

```mermaid
flowchart LR
    client([Cliente HTTP])

    subgraph api["api/ — borda HTTP"]
        mw["Middlewares<br/>request ID · rate limit"]
        routes["Rotas + schemas (DTOs)<br/>/v1/chat · /v1/chat/stream · /health"]
    end

    subgraph services["services/ — casos de uso"]
        chat[ChatService]
        structured[StructuredOutputService]
        tools[ToolCallingService<br/>ToolRegistry]
        prompts[PromptRegistry]
    end

    subgraph domain["domain/ — núcleo puro"]
        models["Modelos<br/>ChatRequest · ChatResponse · Usage · Cost"]
        ports{{"Ports<br/>LLMProvider · Cache · RateLimiter"}}
    end

    subgraph infra["infra/ — adapters"]
        llm["llm/<br/>anthropic · openai · fake<br/>retrying · fallback · caching"]
        cache["cache/<br/>memória · Redis"]
        rl["ratelimit/<br/>memória · Redis"]
    end

    core["core/<br/>config · logging · erros"]

    client --> mw --> routes --> chat
    routes -.-> structured & tools
    structured --> chat
    tools --> chat
    chat --> ports
    llm -. implementa .-> ports
    cache -. implementa .-> ports
    rl -. implementa .-> ports
    llm --> sdks[(SDKs Anthropic / OpenAI)]
    cache --> redis[(Redis)]
    rl --> redis
```

**A regra de dependência:** as setas sólidas apontam para dentro. `domain/` não importa nada de
`api/`, `services/` ou `infra/`, nem bibliotecas de terceiros além do Pydantic — e isso é verificado
por um teste (`tests/unit/domain/test_architecture.py`, que lê os imports via AST). Os adapters
dependem do domínio (implementam os ports), nunca o contrário.

| Camada | Responsabilidade | Pode importar |
|---|---|---|
| `domain/` | Modelos imutáveis e ports (`Protocol`) | stdlib, Pydantic |
| `services/` | Casos de uso: aplicar padrões, custo, logs, loops (tools, repair) | `domain`, `core` |
| `infra/` | Adapters dos ports: SDKs, Redis, decorators | `domain`, `core`, bibliotecas |
| `api/` | HTTP: DTOs, rotas finas, middlewares, mapeamento de erros | tudo acima |
| `core/` | Configuração, logging, hierarquia de erros | stdlib, bibliotecas |
| `main.py` | **Composition root**: monta tudo a partir da configuração | tudo |

## Composição do provider de LLM

O serviço nunca fala com um SDK diretamente: fala com um `LLMProvider`. O factory
(`infra/llm/factory.py`) monta uma pilha de **decorators** — cada um também é um `LLMProvider` —
em volta dos adapters:

```mermaid
flowchart TB
    svc[ChatService] --> caching

    subgraph stack["build_llm_provider(settings)"]
        caching["CachingLLMProvider<br/><i>CACHE__BACKEND ≠ none</i>"]
        fallback["FallbackLLMProvider<br/><i>LLM__FALLBACK_PROVIDERS</i>"]
        r1["RetryingLLMProvider"]
        r2["RetryingLLMProvider"]
        a1["AnthropicProvider<br/>(principal)"]
        a2["OpenAIProvider<br/>(reserva)"]
        caching --> fallback
        fallback -->|"1º"| r1 --> a1
        fallback -->|"se o 1º falhar<br/>com erro transitório"| r2 --> a2
    end

    caching <-.-> redis[(Cache)]
```

`Caching( Fallback( Retrying(principal), Retrying(reserva), ... ) )`:

- **Cache por fora:** um acerto não passa por retry nem fallback, e não chama ninguém.
- **Retry por provider:** cada provider esgota as próprias tentativas (backoff exponencial com
  jitter, respeitando `Retry-After`) antes de passar a vez.
- **Fallback só em erros transitórios** (`retryable=True`): uma chave inválida não é mascarada.
- Camadas desligadas na configuração simplesmente não entram na pilha.

## Uma requisição `POST /v1/chat`

```mermaid
sequenceDiagram
    autonumber
    participant C as Cliente
    participant RC as RequestContextMiddleware
    participant RL as RateLimitMiddleware
    participant R as Rota /v1/chat
    participant S as ChatService
    participant P as LLMProvider (pilha)
    participant L as API do LLM

    C->>RC: POST /v1/chat
    RC->>RC: request_id (header X-Request-ID ou novo)
    RC->>RL: repassa
    RL->>RL: hit(cliente) na janela deslizante
    alt acima do limite
        RL-->>C: 429 + Retry-After + RateLimit-*
    end
    RL->>R: repassa
    R->>R: valida o corpo (DTO) → ChatRequest
    R->>S: chat(request)
    S->>S: aplica padrões (modelo, max tokens)
    S->>P: chat(request)
    P->>L: chamada ao SDK (com retry/fallback)
    L-->>P: resposta
    P-->>S: ChatResponse (domínio)
    S->>S: custo (Decimal) + log llm_request_completed
    S-->>R: ChatResponse com cost
    R-->>C: 200 JSON + X-Request-ID + RateLimit-*
```

Erros de qualquer camada são `AppError` (com `code` e `retryable`) e viram o mesmo envelope JSON,
com o status HTTP do mapeamento em `api/errors.py`.

## Streaming (`POST /v1/chat/stream`)

```mermaid
sequenceDiagram
    participant C as Cliente
    participant R as Rota /v1/chat/stream
    participant S as ChatService.stream
    participant P as LLMProvider.stream

    C->>R: POST /v1/chat/stream
    R->>S: abre o stream
    S->>P: abre o stream
    P-->>R: 1º evento
    Note over R: só agora responde 200 —<br/>falhas antes disso viram HTTP normal (4xx/5xx)
    R-->>C: event: delta
    loop até o fim
        P-->>R: TextDelta
        R-->>C: event: delta
    end
    P-->>R: StreamCompleted
    R-->>C: event: done (mesmo JSON do /v1/chat)
    Note over C,P: falha no meio → event: error (envelope)<br/>cliente desconecta → aclose() desce até o SDK e fecha a conexão
```

## Onde cada coisa fica

```
src/app/
├── main.py                   # create_app: composition root + lifespan
├── api/
│   ├── middleware.py         # request ID, contexto de log, log de acesso
│   ├── rate_limit.py         # middleware de rate limiting (429)
│   ├── errors.py             # envelope de erro + AppError → status HTTP
│   ├── dependencies.py       # Depends: settings, provider, ChatService, cache
│   ├── schemas/chat.py       # DTOs (contrato público da API)
│   └── routes/               # health, chat, chat_stream
├── core/
│   ├── config.py             # Settings (pydantic-settings): LLM__, CACHE__, RATE_LIMIT__
│   ├── logging.py            # structlog (console no local, JSON fora dele)
│   └── errors.py             # AppError e subclasses (code, retryable, retry_after)
├── domain/
│   ├── llm.py                # ChatRequest/Response, Message, Usage, Cost, tools, schemas
│   ├── rate_limit.py         # RateLimitDecision
│   └── ports.py              # LLMProvider, Cache, RateLimiter
├── services/
│   ├── chat.py               # ChatService: padrões, custo, logs (chat e stream)
│   ├── structured.py         # saída estruturada + repair loop
│   ├── tools.py              # Tool.from_function, ToolRegistry
│   ├── tool_calling.py       # loop modelo → ferramentas → modelo
│   ├── costs.py              # SpendSummary (gasto de várias chamadas)
│   └── prompts.py            # PromptRegistry (prompts versionados)
├── infra/
│   ├── llm/                  # adapters + decorators + factory
│   ├── cache/                # memória, Redis, factory
│   └── ratelimit/            # janela deslizante (função pura), memória, Redis, factory
└── prompts/                  # <nome>/v<N>.md
```
