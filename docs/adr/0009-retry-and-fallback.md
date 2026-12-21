# 0009 — Retry na nossa camada e fallback entre providers

- **Status:** Aceito
- **Data:** 2026-12-16
- **Decisão global:** D-022, D-023

## Contexto

APIs de LLM falham de forma transitória com frequência (sobrecarga, 429 da conta, timeouts). Os
SDKs já fazem retry, mas de forma invisível (sem logs nem métricas), e os retries se multiplicam
quando há mais de uma camada tentando (3 nossas × 3 do SDK = 9 chamadas).

## Decisão

- **`RetryingLLMProvider`** (decorator do port): só erros `retryable=True`; backoff exponencial
  com *full jitter* limitado a um máximo; respeita o `Retry-After` do provedor; no streaming, só
  antes do primeiro evento. O retry dos SDKs fica desligado (`LLM__SDK_MAX_RETRIES=0`).
- **`FallbackLLMProvider`:** percorre `LLM__FALLBACK_PROVIDERS` em ordem, **só** em erros
  transitórios. Ao trocar, remove `request.model` (cada provedor usa o seu modelo configurado).
- **Composição:** `Fallback(Retrying(principal), Retrying(reserva), ...)` — cada provedor esgota
  as próprias tentativas antes de passar a vez.
- Eventos observáveis: `llm_retry_scheduled` e `llm_fallback`; `responded_by` nos logs de conclusão.

## Alternativas consideradas

- **Retry do SDK:** invisível e não coordenado com o fallback.
- **`Retrying(Fallback(...))`:** troca de provedor mais rápido, mas repete a cadeia inteira a cada
  tentativa. Para failover mais rápido, basta reduzir `LLM__RETRY_MAX_ATTEMPTS`.
- **Fallback em qualquer erro:** mascararia uma chave inválida ou um request malformado (o reserva
  falharia igual).
- **Circuit breaker:** útil em volume alto; fica como extensão (o decorator é o lugar natural).

## Consequências

- Uma única camada de retry, configurável e testável (`sleep` e `jitter` injetáveis).
- Todos os provedores da cadeia passam pela validação no startup (chaves e modelos).
- Jitter evita que todas as réplicas tentem de novo no mesmo instante (*thundering herd*).
