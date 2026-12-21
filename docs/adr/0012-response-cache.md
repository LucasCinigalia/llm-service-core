# 0012 — Cache de respostas: sem tools e *fail open*

- **Status:** Aceito
- **Data:** 2026-12-19
- **Decisão global:** D-027

## Contexto

Muitas perguntas se repetem (FAQ, classificações). Responder do cache custa zero e leva
milissegundos. Mas LLMs não são determinísticos (o Claude nem aceita `temperature`), e uma
resposta que dependeu do mundo externo (tools) pode estar desatualizada.

## Decisão

- Port `Cache` (`get`, `set` com TTL, `ping`, `aclose`) com adapters em memória e Redis
  (timeout curto de 0,5 s). `CACHE__BACKEND=none|memory|redis`, desligado por padrão.
- `CachingLLMProvider`, o decorator mais externo da pilha. Só cacheia requests **sem tools** e
  respostas completas; streaming passa direto.
- Chave: `prefixo + sha256(namespace + request)`, em que o namespace inclui provedores, modelos
  padrão e `effort` (o que muda a resposta sem estar no request). O `v1` do prefixo permite
  invalidar tudo de uma vez.
- Um acerto tem **custo zero** e `cache_hit=True`.
- **Fail open:** Redis fora não quebra requests; `/health/ready` responde 200 `degraded`.

## Alternativas consideradas

- **Cachear só com `temperature=0`:** não vale para o Claude e não garante determinismo.
- **Cache semântico (por similaridade de embedding):** maior taxa de acerto, mas pode devolver
  resposta de uma pergunta *parecida* e errada; fica para quando houver evals medindo isso.
- **Prompt caching do provedor:** é complementar (reduz o custo do prefixo repetido), não
  substitui o cache da resposta inteira.
- **Readiness 503 com o cache fora:** tiraria todas as réplicas do ar por uma dependência opcional.

## Consequências

- Usar o cache é uma decisão de produto: respostas idênticas para perguntas idênticas durante o TTL.
- Entradas são gravadas sem campos calculados (com `extra="forbid"`, eles impediriam a leitura).
