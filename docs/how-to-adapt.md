# Como adaptar

Guia para transformar esta fundação num serviço real. Cada seção é uma receita com os arquivos
que mudam. A regra geral (ver [arquitetura](architecture.md)): **regra de negócio entra em
`services/`; o que fala com o mundo externo entra em `infra/`; HTTP fica em `api/`.**

- [1. Adicionar um caso de uso com endpoint](#1-adicionar-um-caso-de-uso-com-endpoint)
- [2. Adicionar ou mudar um prompt](#2-adicionar-ou-mudar-um-prompt)
- [3. Dar ferramentas ao modelo](#3-dar-ferramentas-ao-modelo)
- [4. Trocar de modelo ou de provedor configurado](#4-trocar-de-modelo-ou-de-provedor-configurado)
- [5. Adicionar um provedor de LLM novo](#5-adicionar-um-provedor-de-llm-novo)
- [6. Adicionar uma dependência externa (um port novo)](#6-adicionar-uma-dependência-externa-um-port-novo)
- [7. Adicionar configuração](#7-adicionar-configuração)
- [8. Checklist de produção](#8-checklist-de-produção)

---

## 1. Adicionar um caso de uso com endpoint

Exemplo: `POST /v1/tickets/classify` recebe o texto de um ticket e devolve a classificação já
validada, usando saída estruturada e um prompt versionado.

**`src/app/services/tickets.py`** — o caso de uso (não conhece HTTP):

```python
from typing import Literal

from pydantic import BaseModel, Field

from app.domain.llm import ChatRequest, Message, Role
from app.services.prompts import PromptRegistry
from app.services.structured import StructuredOutputService


class TicketClassification(BaseModel):
    category: Literal["billing", "bug", "question", "feature_request"]
    priority: int = Field(ge=1, le=5)
    needs_human: bool


class TicketClassifier:
    def __init__(self, structured: StructuredOutputService, prompts: PromptRegistry) -> None:
        self._structured = structured
        # Versão fixa em produção: uma v3 nova não muda o comportamento sem um deploy.
        self._prompt = prompts.get("support_ticket_classifier", version=2)

    async def classify(self, text: str, *, company: str) -> TicketClassification:
        system = self._prompt.render(company=company)
        request = ChatRequest(
            system=system.text,
            prompt_ref=system.ref,  # aparece nos logs como prompt=support_ticket_classifier@v2
            messages=(Message(role=Role.USER, content=text),),  # dado do usuário: na mensagem
        )
        result = await self._structured.generate(request, TicketClassification)
        return result.output
```

**`src/app/api/routes/tickets.py`** — a rota fina (traduz HTTP ↔ domínio):

```python
from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from app.api.dependencies import ChatServiceDep, SettingsDep
from app.services.prompts import PromptRegistry
from app.services.structured import StructuredOutputService
from app.services.tickets import TicketClassification, TicketClassifier

router = APIRouter(prefix="/v1/tickets", tags=["tickets"])
_prompts = PromptRegistry()  # carregado uma vez, no import (falha cedo se um prompt estiver errado)


def get_classifier(chat: ChatServiceDep, settings: SettingsDep) -> TicketClassifier:
    return TicketClassifier(StructuredOutputService(chat, settings.llm), _prompts)


class ClassifyBody(BaseModel):
    text: str = Field(min_length=1, max_length=20_000)


@router.post("/classify")
async def classify(
    body: ClassifyBody, classifier: Annotated[TicketClassifier, Depends(get_classifier)]
) -> TicketClassification:
    """Classifica um ticket de suporte."""
    return await classifier.classify(body.text, company="Loja Exemplo")
```

**`src/app/main.py`** — registrar a rota em `create_app`:

```python
from app.api.routes import chat, chat_stream, health, tickets

...
app.include_router(tickets.router)
```

Pronto: o endpoint herda request ID, logs, rate limiting (está sob `/v1/`), retry, fallback,
cache, custo nos logs e o envelope de erro. Num projeto maior, a resposta HTTP teria um DTO
próprio em `api/schemas/` em vez de devolver o modelo do service.

**Testes** — com o provider fake, sem rede:

```python
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.infra.llm.fake import FakeLLMProvider
from app.main import create_app


def test_classify_returns_validated_output() -> None:
    fake = FakeLLMProvider(['{"category": "billing", "priority": 5, "needs_human": false}'])
    client = TestClient(create_app(Settings(), llm_provider=fake))

    response = client.post("/v1/tickets/classify", json={"text": "Fui cobrado duas vezes!"})

    assert response.status_code == 200
    assert response.json() == {"category": "billing", "priority": 5, "needs_human": False}
```

> Use `create_app(settings, llm_provider=...)` para injetar dublês; o `FakeLLMProvider` aceita
> respostas e exceções (ex.: `LLMUnavailableError(...)`) em sequência.

## 2. Adicionar ou mudar um prompt

1. Crie `src/app/prompts/<nome>/v1.md` (ou `v<N+1>.md` para mudar um existente — **nunca edite
   uma versão publicada**):

   ```markdown
   +++
   description = "Resume conversas de suporte"
   variables = ["company"]
   +++
   Você resume conversas de suporte da ${company} em até 3 frases.
   ```

2. Use com `PromptRegistry().get("<nome>", version=1).render(company="...")`.
3. Rode `make test`: o registry valida todos os prompts (frontmatter, variáveis declaradas ×
   usadas) e os testes falham se algo estiver inconsistente.

Convenções completas em [`src/app/prompts/README.md`](../src/app/prompts/README.md). Os prompts de
exemplo (`support_*`) podem ser apagados junto com o código que os usa.

## 3. Dar ferramentas ao modelo

Escreva funções `async` com tipos e docstring — elas viram ferramentas:

```python
from typing import Annotated

from pydantic import Field

from app.services.tool_calling import ToolCallingService
from app.services.tools import Tool, ToolError, ToolRegistry


async def get_order_status(
    order_id: Annotated[str, Field(description="Código do pedido, ex.: A-1042")],
) -> str:
    """Consulta o status de entrega de um pedido pelo código."""
    order = await orders_repository.find(order_id)  # um adapter seu em infra/
    if order is None:
        raise ToolError(f"Pedido {order_id} não encontrado.")  # o modelo vê esta mensagem
    return f"Pedido {order_id}: {order.status}"


registry = ToolRegistry([Tool.from_function(get_order_status)], timeout_seconds=10)
result = await ToolCallingService(chat_service, settings.llm).run(request, registry)
result.response.content  # resposta final; result.spend = gasto de todas as iterações
```

- **A docstring é o que o modelo lê** para decidir quando chamar: seja específico.
- Falhas viram resultado de erro para o modelo (ele pode se corrigir); só `ToolError` mostra a
  mensagem, outras exceções viram texto genérico.
- Ferramentas com efeito (pagar, enviar e-mail) merecem confirmação humana — isso é regra de
  negócio do seu caso de uso.

Exemplo completo e testado: [`docs/examples/tool_calling.py`](examples/tool_calling.py).

## 4. Trocar de modelo ou de provedor configurado

Só configuração (`.env`), nenhum código:

```bash
LLM__DEFAULT_PROVIDER=anthropic
LLM__ANTHROPIC_MODEL=claude-sonnet-5-5
LLM__FALLBACK_PROVIDERS=["openai"]

# OpenAI ou qualquer API compatível (Azure OpenAI, vLLM, Ollama...)
LLM__OPENAI_API_KEY=...
LLM__OPENAI_BASE_URL=http://localhost:11434/v1
LLM__OPENAI_MODEL=llama3.3
LLM__MODEL_PRICES={"llama3.3": {"standard": {"input": "0", "output": "0", "cache_write": "0", "cache_read": "0"}}}
```

Ao trocar o modelo padrão, confira o preço na página oficial (a tabela padrão cobre os modelos
Claude 5.5) e meça a qualidade com evals antes — modelo mais caro nem sempre é melhor para a tarefa.

## 5. Adicionar um provedor de LLM novo

Para um provedor com API própria (não compatível com OpenAI):

1. **Adapter** `src/app/infra/llm/<nome>_provider.py`: uma classe com `name`, `chat`, `stream` e
   `aclose` (não precisa herdar nada — o port é um `Protocol`). Ela deve:
   - converter `ChatRequest` → request do SDK (system, mensagens, tools, `output_schema`);
   - converter a resposta → `ChatResponse` (`Usage` com `input_tokens` = total processado);
   - traduzir **todas** as exceções do SDK para `app.core.errors` com o `retryable` certo;
   - criar o cliente do SDK com o retry dele desligado (`max_retries=0`).
2. **Configuração** em `src/app/core/config.py`: o nome em `LLMProviderName`, os campos
   (`<nome>_api_key: SecretStr | None`, `<nome>_model`) e a validação em `_require_settings_for`.
   Variáveis novas também em `.env.example`.
3. **Factory** `src/app/infra/llm/factory.py`: um `case` em `build_base_provider` e a entrada em
   `_cache_namespace`. Retry, fallback e cache passam a valer automaticamente.
4. **Testes:** um `Harness` em `tests/contract/test_llm_provider_contract.py` (com
   `httpx2.MockTransport` simulando a API) e testes unitários do adapter. Se o contrato passa, o
   provider é intercambiável com os outros.
5. **Preços** em `default_model_prices()` (ou via `LLM__MODEL_PRICES`).

Nenhum service, rota ou teste de API muda.

## 6. Adicionar uma dependência externa (um port novo)

Exemplo: um banco de dados de conversas.

1. **Port** em `src/app/domain/ports.py`: um `Protocol` com só o que o núcleo precisa
   (`save`, `get`, `aclose`), em termos do domínio — nada de SQL ou tipos do driver.
2. **Adapters** em `src/app/infra/<área>/`: um em memória (testes e dev) e o real. Erros do driver
   viram erros de `app.core.errors`.
3. **Factory** `build_<área>(settings)` e um grupo de configuração (seção 7).
4. **Composição** em `create_app`: parâmetro opcional para injetar nos testes, guardar em
   `app.state`, fechar no `lifespan` e expor com uma dependência em `api/dependencies.py`.
5. **Readiness:** se a dependência é **crítica**, `/health/ready` deve responder 503 quando ela
   estiver fora; se é opcional (como o cache), `degraded`.
6. **Contrato:** a mesma suíte contra os adapters (memória e real com o marcador `integration`,
   usando `service_unavailable` de `tests/integration_support.py`). No CI, adicione o serviço em
   `services:` do job de testes.

## 7. Adicionar configuração

1. Um campo (ou um grupo `BaseModel` novo, aninhado em `Settings`) em `src/app/core/config.py`,
   com tipo, padrão seguro e validação (`Field(ge=...)`, `model_validator`). Segredos como
   `SecretStr`.
2. A variável documentada em `.env.example` (`GRUPO__CAMPO=`).
3. Um teste em `tests/unit/core/test_config.py` para a validação.

Configuração inválida impede o serviço de subir — de propósito (*fail fast*).

## 8. Checklist de produção

- [ ] `ENVIRONMENT=production` (desliga `/docs` e o OpenAPI, ativa logs JSON) e `DEBUG=false`.
- [ ] Chaves de API vindas de um gerenciador de segredos, nunca na imagem.
- [ ] `RATE_LIMIT__ENABLED=true`, backend `redis` com várias réplicas, cliente identificado por
      header de API key; `TRUST_FORWARDED_FOR` só atrás de um proxy que sobrescreve o header.
- [ ] Autenticação na frente das rotas `/v1/` (gateway ou middleware) — este template não a inclui.
- [ ] `LLM__FALLBACK_PROVIDERS` configurado se a disponibilidade importar.
- [ ] Preços conferidos para os modelos usados; alertas sobre `cost_usd`, `llm_stream_failed`,
      `llm_fallback` e `rate_limit_unavailable` nos logs.
- [ ] Liveness em `/health`, readiness em `/health/ready`.
- [ ] Versões de prompt fixadas (`version=`) no código de produção.
