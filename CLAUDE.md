# CLAUDE.md — llm-service-core

Projeto 0 (fundação) de uma série de boilerplates de estudo para vagas de AI Engineer /
AI Software Engineer / Forward Deployed Engineer.

**Contexto central:** o plano completo, o status de todos os projetos, a stack e as decisões
globais estão no repositório
[`LucasCinigalia/ai-engineering-roadmap`](https://github.com/LucasCinigalia/ai-engineering-roadmap)
(`CLAUDE.md`, `ROADMAP.md`, `DECISIONS.md`). Anexe-o à sessão e leia esses arquivos antes de
começar qualquer trabalho. O `docs/ROADMAP.md` deste repositório é só um resumo com o link.

## Modo de trabalho (obrigatório)

- **O objetivo é aprendizado.** O usuário quer entender cada linha, não só receber código pronto.
- Trabalhar em **commits pequenos**, um conceito por commit, seguindo o plano abaixo.
- Depois de **cada** commit: parar e explicar em português, de forma didática e aprofundada —
  o que foi feito, **por que** (alternativas e trade-offs), como cada arquivo/trecho funciona e
  como isso aparece em entrevistas/vagas. Esperar o usuário revisar antes do próximo commit.
- **Branch de trabalho: `develop`** (integrado à `main` por PR). Nenhum nome de branch, mensagem de
  commit, título ou descrição de PR deve citar a ferramenta de IA usada: se a sessão começar em um
  branch gerado automaticamente, trocar para `develop` antes do primeiro push.
- Mensagens de commit em inglês, no padrão Conventional Commits (`feat:`, `chore:`, `docs:`...).
- Commits **somente no perfil do usuário**: autor e committer = usuário (git config local do repo),
  **sem** trailers `Co-Authored-By`, `Claude-Session` ou qualquer outra atribuição, e sem assinatura
  com a chave do ambiente (`commit.gpgsign=false` no repo).
- Sempre atualizar o checklist abaixo ao concluir etapas e, no repositório central, o status em
  `ROADMAP.md` (e `DECISIONS.md` quando surgir uma decisão que afete outros projetos).
- Ao concluir o projeto inteiro: escrever `projects/00-llm-service-core.md` no repositório central
  com o contrato de integração (ports, erros, configuração, pontos de extensão).

## Arquitetura

Hexagonal (ports & adapters), src layout, pacote importável `app`:

```
src/app/
  api/        # rotas, schemas HTTP, dependências
  core/       # config, logging, erros
  domain/     # entidades e interfaces (ports) — sem dependências externas
  services/   # casos de uso (regra de negócio entra aqui)
  infra/      # adapters: llm/ (anthropic, openai, fake), cache/
  prompts/    # prompts versionados como arquivos
```

Regra: `domain/` não importa nada de `infra/`, `api/` nem de bibliotecas de terceiros (exceto Pydantic).

## Plano de commits do Projeto 0

- [x] 1. docs: roadmap e memória do projeto (este arquivo + `docs/ROADMAP.md`)
- [x] 2. chore: inicializar projeto com uv (pyproject, src layout, .gitignore, README)
- [x] 3. chore: ferramentas de qualidade (ruff, mypy, pytest, Makefile, pre-commit)
- [x] 4. feat(core): configuração com pydantic-settings + `.env.example`
- [x] 5. feat(core): logging estruturado com structlog
- [x] 6. feat(api): app factory FastAPI, `/health`, middleware de request ID, tratamento de erros
- [x] 7. feat(domain): modelos de domínio do LLM e port `LLMProvider`
- [x] 8. feat(infra): provider fake + testes
- [x] 9. feat(services/api): serviço de chat + endpoint `/v1/chat`
- [x] 10. feat(infra): adapter Anthropic
  - [x] extra: padrão Claude Haiku 5.5 + `effort` configurável (fallback de recusa desligado)
- [x] 11. feat(infra): adapter OpenAI
- [x] 12. feat: streaming via SSE
  - [x] 12a. feat(infra): `stream()` no port e nos 3 providers + contrato
  - [x] 12b. feat(api): service de streaming + endpoint SSE `/v1/chat/stream`
- [x] 13. feat: saída estruturada (Pydantic)
- [x] 14. feat: tool calling genérico
  - [x] 14a. feat(infra): tools no domínio e nos 3 providers (reenvio intacto do turno) + contrato
  - [x] 14b. feat(services): registro de tools a partir de funções + loop de execução
- [x] 15. feat: resiliência — retry com backoff, timeout e fallback entre providers
  - [x] 15a. feat(infra): `RetryingLLMProvider` (backoff exponencial + jitter, Retry-After; retry do SDK desligado)
  - [x] 15b. feat(infra): `FallbackLLMProvider` entre providers
- [x] 16. feat: uso de tokens e custo por request
  - [x] 16a. feat: tokens de cache separados, tabela de preços oficial e custo por chamada
  - [x] 16b. feat(services): custo total em saída estruturada (tentativas) e tool calling (iterações)
- [x] 17. feat: prompts versionados como arquivos
- [x] 18. feat(infra): cache de respostas com Redis
  - [x] 18a. feat(infra): port `Cache` + adapters memória/Redis + docker-compose (Redis) + contrato
  - [x] 18b. feat(infra): `CachingLLMProvider` + `/health/ready`
- [x] 19. feat: rate limiting
  - [x] 19a. feat(infra): port `RateLimiter` + janela deslizante (função pura) + adapters memória/Redis + contrato
  - [x] 19b. feat(api): middleware de rate limiting (429, `Retry-After`, headers `RateLimit-*`)
- [x] 20. chore: Dockerfile multi-stage + docker-compose
- [x] 21. ci: GitHub Actions (lint, types, testes)
- [x] 22. docs: README completo, diagrama, ADRs, "como adaptar"
- [x] 23. chore: transformar em template Copier
  - [x] extra: job do template em workflow próprio (`template.yml`), fora dos projetos gerados;
    a versão do uv também aparece nele (quarto lugar, só neste repositório)

## Comandos

```bash
make install    # uv sync + instala hooks do pre-commit
make dev        # API com auto-reload em http://localhost:8000 (/docs)
make up         # sobe só o Redis (docker compose)
make stack      # build da imagem + API + Redis (docker compose)
make down       # derruba os containers
make lint       # ruff check + ruff format --check
make format     # corrige e formata
make typecheck  # mypy strict
make test       # pytest
make cov        # pytest com cobertura (mínimo de 95%)
make check      # lint + typecheck + test (o mesmo que o CI)
./scripts/check-template.sh  # gera projetos com o Copier e verifica o template (job do CI)
```

Testes `integration` (Redis real em `REDIS_URL`, padrão `redis://localhost:6379/15`) são
pulados automaticamente quando não há Redis acessível — exceto com `REQUIRE_INTEGRATION=1`
(usado no CI), em que viram falha.

Dependências: `uv add <pkg>` (produção) / `uv add --dev <pkg>` (desenvolvimento).
