# 0007 — Saída estruturada: schema neutro, validação local e repair loop

- **Status:** Aceito
- **Data:** 2026-11-23
- **Decisão global:** D-020

## Contexto

Boa parte do uso de LLMs em produção é extrair dados (classificar um ticket, ler uma nota
fiscal), e o resto do sistema precisa de um objeto tipado, não de texto. Cada provedor tem seu
dialeto de "JSON Schema restrito", com limitações diferentes — a geração restrita da Anthropic,
por exemplo, não aplica limites numéricos nem de tamanho.

## Decisão

- O domínio carrega um **JSON Schema neutro** gerado do modelo Pydantic
  (`OutputSchema.from_model`), guardado como texto para o request continuar *hashable*.
- Cada adapter converte para o seu dialeto (Anthropic: `output_config.format` com
  `anthropic.transform_schema`; OpenAI: `response_format` com `strict: true` e conversão própria).
- O `StructuredOutputService` **sempre valida** a resposta com o Pydantic. Se falhar, faz um
  *repair loop*: reenvia a resposta inválida com os erros de validação (`loc` e `msg`), até
  `LLM__STRUCTURED_OUTPUT_MAX_ATTEMPTS`. Respostas cortadas (`max_tokens`) ou recusas não são
  "corrigidas": viram `StructuredOutputError`.
- Não há endpoint HTTP genérico: o modelo Pydantic é regra de negócio de cada projeto
  (exemplo em `docs/examples/structured_output.py`).

## Alternativas consideradas

- **Confiar só na geração restrita do provedor:** não cobre todas as restrições do schema.
- **"Responda em JSON" no prompt + `json.loads`:** frágil; sem schema, sem garantia de campos.
- **Tool calling como truque para estruturar:** era o caminho antes dos formatos nativos; hoje
  mistura dois conceitos.
- **Bibliotecas como Instructor:** resolvem o mesmo problema, mas adicionam uma camada sobre os
  SDKs que já abstraímos (ADR 0003).

## Consequências

- O chamador recebe um objeto do tipo pedido (`result.output`), ou um erro claro.
- Tentativas de correção também consomem tokens: o gasto total vem em `StructuredResult.spend`.
