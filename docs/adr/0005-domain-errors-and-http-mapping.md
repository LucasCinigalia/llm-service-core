# 0005 — Erros de domínio com `retryable` e mapeamento HTTP

- **Status:** Aceito
- **Data:** 2026-11-20
- **Decisão global:** D-013

## Contexto

Cada SDK tem sua hierarquia de exceções. Se elas vazarem, os services e a API passam a depender
do SDK, e cada camada decide sozinha o que é "tentar de novo". Também é preciso separar o limite
**do nosso cliente** (ele está mandando demais) do limite **da nossa conta** no provedor.

## Decisão

Hierarquia própria em `core/errors.py`: `AppError` com `code` estável, `retryable` e
`retry_after_seconds`. Os adapters traduzem as exceções do SDK; a API converte qualquer `AppError`
num envelope único `{"error": {code, message, request_id, details}}` com o status de
`api/errors.py`:

| Erro | HTTP | retryable |
|---|---|---|
| `LLMTimeoutError` | 504 | sim |
| `LLMRateLimitError` (limite da **nossa conta** no provedor) | 503 | sim |
| `LLMUnavailableError` (5xx, sobrecarga, conexão) | 503 | sim |
| `LLMRequestRejectedError` | 422 | não |
| `LLMConfigurationError` (chave, permissão, modelo) | 500 | não |
| `LLMProviderError` (genérico) | 502 | não |
| `RateLimitExceededError` (limite **do cliente** na nossa API) | 429 | — |

Quando o erro sabe quanto esperar, a resposta leva `Retry-After` (segundos inteiros, arredondados
para cima).

## Alternativas consideradas

- **Repassar o status do provedor:** um 401 da Anthropic (chave nossa inválida) chegaria ao
  cliente como se fosse culpa dele; um 429 do provedor confundiria com o nosso rate limit.
- **Decidir o retry por tipo de exceção em cada lugar:** a regra se espalha e diverge.

## Consequências

- Retry e fallback olham só para `retryable` — funcionam igual para qualquer provider.
- Clientes têm `code` estáveis para tratar programaticamente; o `request_id` liga o erro aos logs.
- Erros de validação (422) não ecoam o input enviado (evita refletir dados sensíveis).
