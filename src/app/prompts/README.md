# Prompts versionados

Um diretório por prompt, um arquivo por versão: `<nome>/v<N>.md`.

```
+++
description = "O que este prompt faz"
variables = ["company"]
+++
Texto do prompt em Markdown, com variáveis como ${company}.
```

Regras (validadas quando a aplicação sobe — `PromptRegistry`):

- **Nunca edite uma versão publicada.** Mudou o prompt? Crie `v<N+1>.md`. Assim cada resposta
  registrada continua apontando para o texto exato que a gerou, e dá para comparar versões.
- As variáveis declaradas precisam ser exatamente as usadas no texto.
- Um `$` literal se escreve `$$`.
- Dados do usuário (a pergunta, documentos) vão nas **mensagens**, não no system prompt.

Os prompts deste diretório são exemplos (usados em `docs/examples/`): substitua pelos do seu
projeto.
