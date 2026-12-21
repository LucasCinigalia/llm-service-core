# 0004 — Provider fake e testes de contrato

- **Status:** Aceito
- **Data:** 2026-11-20
- **Decisão global:** D-004, D-025

## Contexto

Testar serviços de LLM chamando a API real é lento, caro, não determinístico e exige chaves no
CI. Ao mesmo tempo, o `Protocol` só garante a **forma** dos adapters (o mypy verifica as
assinaturas), não o **comportamento**: que erros do SDK viram erros de domínio, que um stream
termina com exatamente um evento de conclusão, que tools fazem o *round trip*.

## Decisão

- `FakeLLMProvider` vive em `infra/` (não em `tests/`): é um provider de verdade, selecionável por
  configuração (`LLM__DEFAULT_PROVIDER=fake`, o padrão). É programável (respostas, erros,
  falha no meio do stream, latência) e registra as chamadas recebidas (*spy*).
- Uma **suíte de contrato** (`tests/contract/`) roda os mesmos cenários contra todos os adapters.
  Os adapters reais recebem um transporte HTTP simulado (`httpx2.MockTransport`) com respostas
  no formato de cada API.
- O mesmo padrão vale para os outros ports (cache e rate limiter: memória, fakeredis e Redis real).
- Os exemplos em `docs/examples/` rodam na suíte com o fake.

## Alternativas consideradas

- **Mocks por teste (`unittest.mock`):** cada teste reinventa o provider e os mocks aceitam
  qualquer chamada — não pegam divergência entre adapters.
- **Gravar respostas reais (VCR):** realista, mas as gravações envelhecem e podem conter dados
  sensíveis; útil como complemento, não como base.
- **Testes contra a API real no CI:** caros, instáveis e dependentes de segredo.

## Consequências

- A suíte roda em segundos, sem rede e sem chave; o projeto funciona "de fábrica" sem conta em
  nenhum provedor.
- Adicionar um provider = adapter + harness; se a suíte passa, ele é intercambiável.
- O fake precisa evoluir junto com o domínio (ex.: gerar JSON válido para saída estruturada).
