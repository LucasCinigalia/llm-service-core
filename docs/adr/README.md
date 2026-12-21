# Architecture Decision Records (ADRs)

Um ADR registra **uma** decisão de arquitetura: o contexto em que foi tomada, o que foi decidido,
as alternativas descartadas e as consequências. O código mostra *o que* o sistema faz; os ADRs
guardam o **porquê** — o que normalmente se perde quando o autor sai do time.

## Regras

- Um arquivo por decisão: `NNNN-titulo-curto.md`, numeração sequencial que nunca é reaproveitada.
- **ADRs aceitos não são editados** (só correções de texto). Mudou de ideia? Escreva um ADR novo
  que **substitui** o antigo e mude o status do antigo para `Substituído por NNNN`.
- Escreva quando a decisão for difícil de reverter, surpreender quem lê o código, ou tiver
  alternativas razoáveis que foram descartadas.
- Modelo em [`template.md`](template.md).

Decisões que valem para **vários** projetos da série ficam também no `DECISIONS.md` do
[repositório central](https://github.com/LucasCinigalia/ai-engineering-roadmap/blob/main/DECISIONS.md)
(`D-NNN`); cada ADR aponta a decisão global correspondente.

## Índice

| ADR | Decisão | Status |
|---|---|---|
| [0001](0001-record-architecture-decisions.md) | Registrar decisões de arquitetura em ADRs | Aceito |
| [0002](0002-hexagonal-architecture.md) | Arquitetura hexagonal com domínio puro | Aceito |
| [0003](0003-own-llm-provider-port.md) | Port `LLMProvider` próprio, sem framework de LLM no núcleo | Aceito |
| [0004](0004-fake-provider-and-contract-tests.md) | Provider fake e testes de contrato | Aceito |
| [0005](0005-domain-errors-and-http-mapping.md) | Erros de domínio com `retryable` e mapeamento HTTP | Aceito |
| [0006](0006-streaming-with-sse.md) | Streaming via SSE, com o primeiro evento antes da resposta | Aceito |
| [0007](0007-structured-output.md) | Saída estruturada: schema neutro, validação local e repair loop | Aceito |
| [0008](0008-tool-calling-provider-state.md) | Tool calling com o turno do provider reenviado intacto | Aceito |
| [0009](0009-retry-and-fallback.md) | Retry na nossa camada e fallback entre providers | Aceito |
| [0010](0010-cost-tracking.md) | Custo por chamada em `Decimal` com tabela de preços | Aceito |
| [0011](0011-versioned-prompts.md) | Prompts versionados como arquivos | Aceito |
| [0012](0012-response-cache.md) | Cache de respostas: sem tools e *fail open* | Aceito |
| [0013](0013-rate-limiting.md) | Rate limiting por janela deslizante, *fail open* | Aceito |
| [0014](0014-container-and-ci.md) | Imagem Docker multi-stage e CI com os portões do `make check` | Aceito |
| [0015](0015-copier-template.md) | Template Copier sobre o próprio projeto executável | Aceito |
