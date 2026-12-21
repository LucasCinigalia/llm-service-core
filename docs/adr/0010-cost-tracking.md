# 0010 — Custo por chamada em `Decimal` com tabela de preços

- **Status:** Aceito
- **Data:** 2026-12-18
- **Decisão global:** D-014, D-024

## Contexto

Custo é uma métrica de produto em serviços de LLM: define margem, limites por cliente e a escolha
do modelo. O preço varia por modelo e por categoria de token (entrada, saída, escrita e leitura de
cache), e há faixas por tamanho de prompt.

## Decisão

- `Usage` normaliza os tokens: `input_tokens` é o total processado; `cache_read_tokens` e
  `cache_write_tokens` são partes dele.
- `ModelPricing.cost_of(usage)` calcula o custo por categoria em **`Decimal`**. A tabela padrão
  (`default_model_prices()`) vem da página oficial de preços e pode ser substituída por
  `LLM__MODEL_PRICES` (JSON).
- O `ChatService` anexa `ChatResponse.cost` e loga `cost_usd`; a API expõe `cost` com valores em
  texto decimal exato. `SpendSummary` soma várias chamadas (tentativas de correção, iterações
  do loop de tools).
- Modelo sem preço → `cost=None` e aviso `llm_price_unknown`, nunca US$ 0 silencioso.

## Alternativas consideradas

- **`float`:** acumula erro de arredondamento (`0.1 + 0.2 != 0.3`) — inaceitável para dinheiro.
- **Contar só tokens e calcular custo fora (BI/planilha):** perde o custo por request nos logs e o
  controle em tempo real.
- **Preços fixos no código, sem configuração:** preços mudam; cada mudança exigiria deploy.

## Consequências

- Preços precisam ser conferidos na fonte oficial ao mudar de modelo.
- Modelos da OpenAI não têm preço padrão: configurar via `LLM__MODEL_PRICES`.
- Falhas também custam: `StructuredOutputError` e `ToolLoopLimitError` trazem o gasto total.
