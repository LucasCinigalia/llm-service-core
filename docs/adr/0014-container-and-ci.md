# 0014 — Imagem Docker multi-stage e CI com os portões do `make check`

- **Status:** Aceito
- **Data:** 2026-12-20
- **Decisão global:** D-029, D-030

## Contexto

O serviço precisa rodar igual na máquina de qualquer pessoa, no CI e em produção, e nenhuma
mudança deveria chegar à `main` sem passar pelos mesmos portões de qualidade.

## Decisão

- **Dockerfile multi-stage:** um estágio com o uv instala as dependências (camada separada do
  código, cacheada enquanto `pyproject.toml`/`uv.lock` não mudam) e o pacote dentro de um
  virtualenv; o estágio final tem só Python + o virtualenv, sem dependências de dev nem `src/`.
  Usuário não-root com UID fixo, `HEALTHCHECK` no `/health`, `CMD` em forma exec (uvicorn como
  PID 1, shutdown gracioso) e **um processo por container**.
- **Compose:** `make up` sobe só o Redis; `make stack` sobe API + Redis. API com sistema de
  arquivos só-leitura.
- **CI (GitHub Actions):** jobs paralelos de lint/tipos, testes (Python 3.12 e 3.13, Redis real,
  cobertura mínima de 95%) e build da imagem com smoke test. Com `REQUIRE_INTEGRATION=1`, teste de
  integração sem o serviço falha em vez de ser pulado. Dependabot semanal.

## Alternativas consideradas

- **Imagem de estágio único:** maior e com ferramentas de build em produção.
- **Base Alpine:** `musl` quebra muitos *wheels* binários; distroless é menor, mas sem shell
  para depurar. A `slim` é o meio-termo.
- **Vários workers do uvicorn por container:** escalar por réplicas dá isolamento, health check e
  limites de recursos por processo.
- **Actions fixadas por SHA:** o mais seguro contra tags movidas; aqui usamos tags + Dependabot
  pela legibilidade (o template pode trocar).

## Consequências

- A versão do uv aparece em três lugares (Dockerfile, workflow e `pyproject.toml`) e deve ser
  atualizada junto.
- Variáveis do shell não chegam ao container: a configuração da stack vem do `.env`.
