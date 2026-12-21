# 0011 — Prompts versionados como arquivos

- **Status:** Aceito
- **Data:** 2026-12-19
- **Decisão global:** D-026

## Contexto

Prompts são o "código" que mais muda num serviço de LLM, e uma mudança pequena altera o
comportamento em produção. Strings soltas no código não têm histórico claro, não são comparáveis
entre versões e não aparecem nos logs.

## Decisão

- Cada prompt é um arquivo `src/app/prompts/<nome>/v<N>.md`: frontmatter TOML entre `+++`
  (`description`, `variables`) e corpo em Markdown com variáveis `${nome}` (`string.Template`).
- `PromptRegistry` carrega **todos** os prompts na criação e falha cedo se algo estiver errado
  (nome do arquivo, frontmatter, placeholders, variáveis declaradas × usadas). `render()` exige
  exatamente as variáveis declaradas.
- `ChatRequest.prompt_ref` (não enviado ao provedor) faz todos os logs trazerem `prompt=nome@vN`.
- Uma versão publicada **nunca é editada**: mudança = arquivo novo.

## Alternativas consideradas

- **Jinja2:** poderoso demais — lógica no template dificulta revisar o que o modelo recebe.
- **`str.format`:** quebra com JSON no prompt (chaves `{ }`).
- **Plataforma de prompts (Langfuse, LangSmith):** permite trocar prompts sem deploy, mas tira o
  prompt do review de código; pode ser integrada depois sem mudar a interface do registry.

## Consequências

- Diffs de prompt aparecem no PR; versões podem ser comparadas em evals.
- Os arquivos `.md` são empacotados junto com o código (wheel e imagem Docker).
- Dados do usuário vão nas mensagens, nunca interpolados no system prompt.
