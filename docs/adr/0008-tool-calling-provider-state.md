# 0008 — Tool calling com o turno do provider reenviado intacto

- **Status:** Aceito
- **Data:** 2026-12-16
- **Decisão global:** D-021

## Contexto

Com ferramentas, a conversa vira um loop: o modelo pede chamadas, executamos, devolvemos os
resultados e ele continua. Modelos com raciocínio (*thinking*) exigem que o turno do assistente
volte **inalterado** no request seguinte — os blocos de raciocínio são assinados, e reconstruí-los
a partir de um modelo de domínio neutro os perderia (e geraria erro 400).

## Decisão

- Domínio neutro para ferramentas: `ToolSpec`, `ToolCall`, `ToolResult`, `Role.TOOL` e
  `StopReason.TOOL_USE`.
- Cada `ChatResponse` carrega um `ProviderState` **opaco** com o turno bruto do provedor;
  `ChatResponse.to_message()` devolve o turno pronto para continuar a conversa. O adapter reenvia
  o bruto quando o estado é dele, e reconstrói a partir do domínio quando veio de outro provedor.
- `Tool.from_function` transforma uma função `async` tipada e documentada numa ferramenta (schema
  gerado dos tipos). `ToolRegistry` valida os argumentos, executa em paralelo com timeout e
  **nunca levanta**: toda falha vira `ToolResult(is_error=True)` devolvido ao modelo.
- `ToolCallingService` faz o loop até a resposta final, limitado por `LLM__TOOL_MAX_ITERATIONS`.

## Alternativas consideradas

- **Reconstruir sempre a partir do domínio:** quebra o raciocínio assinado.
- **Expor o formato de um provedor no domínio:** acoplaria o núcleo a ele.
- **Deixar exceções das ferramentas subirem:** uma ferramenta falhando derrubaria a conversa;
  devolvendo o erro, o modelo pode se corrigir (pedir outro parâmetro, explicar ao usuário).

## Consequências

- Conversas com tools sobrevivem ao fallback entre provedores.
- `ToolError` mostra a mensagem ao modelo; outras exceções viram mensagem genérica (detalhes só no
  log, para não vazar internals).
- O `ProviderState` nunca sai pela API HTTP. Base para agentes e MCP nos próximos projetos.
