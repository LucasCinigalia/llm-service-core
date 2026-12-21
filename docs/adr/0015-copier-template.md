# 0015 — Template Copier sobre o próprio projeto executável

- **Status:** Aceito
- **Data:** 2026-12-21
- **Decisão global:** D-032

## Contexto

Esta fundação existe para gerar serviços novos. Copiar o repositório à mão funciona uma vez, mas
os projetos copiados nunca mais recebem as melhorias da fundação (uma correção de segurança, um
provider novo). Ao mesmo tempo, o repositório precisa continuar sendo um projeto executável,
testado no CI — um template que só existe como texto com `{{ }}` não roda nem é testado.

## Decisão

- [Copier](https://copier.readthedocs.io/) com `copier.yml` na raiz: perguntas (nome, descrição,
  autor, repositório, provedor padrão, cache, rate limit) e exclusões (arquivos do estudo e do
  próprio template).
- **Sobreposição `.jinja`:** o Copier usa `X.jinja` no lugar de `X` quando os dois existem. Cada
  `.jinja` faz `{% include "X" %}` do arquivo real e troca só a identidade (`replace`), então o
  arquivo real continua sendo a fonte da verdade e o repositório continua executável.
- `.copier-answers.yml` no projeto gerado permite `copier update` (merge de três vias entre a
  versão antiga do template, a nova e as mudanças do projeto). Versões do template = tags git.
- `scripts/check-template.sh` no CI: (1) gerado com as respostas deste repositório, cada `.jinja`
  reproduz o original byte a byte; (2) gerado com outras respostas, o projeto passa sozinho em
  `uv sync --locked`, lint, mypy e testes, sem sobras do template.

## Alternativas consideradas

- **Repositório-template do GitHub ("Use this template"):** só copia uma vez; sem perguntas e sem
  atualização.
- **Cookiecutter:** gera, mas não atualiza projetos existentes.
- **Template num subdiretório (`template/`) com Jinja em todos os arquivos:** padrão comum, mas o
  código deixa de rodar na raiz e o desenvolvimento passa a exigir gerar um projeto a cada teste.
- **Tasks pós-geração (scripts que renomeiam):** exigem `--trust` (executam código na máquina de
  quem gera) e se complicam no `copier update`.
- **Remover código de recursos desligados (cache, rate limit):** mais condicionais no template e
  mais combinações para testar; os recursos já são desligáveis por configuração.

## Consequências

- Arquivos incluídos por um `.jinja` não podem conter sintaxe Jinja (`{{`, `{%`, `{#`) — por isso
  o diagrama do README usa `[[ ]]` e não `{{ }}`. A verificação de identidade pega violações.
- `.env.*` está no `.gitignore`: o `.env.example.jinja` precisa de exceção explícita (`!`), senão o
  Copier não o copia.
- O pacote Python continua `app` em todo projeto gerado (renomear o pacote tocaria em todos os
  imports); o nome do projeto muda na distribuição, na imagem, nos logs e na documentação.
