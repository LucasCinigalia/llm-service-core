# 0001 — Registrar decisões de arquitetura em ADRs

- **Status:** Aceito
- **Data:** 2026-12-20
- **Decisão global:** — (o `DECISIONS.md` central segue o mesmo espírito)

## Contexto

Este repositório é uma fundação para ser copiada e adaptada. Quem o usar vai encontrar escolhas
que parecem estranhas sem contexto: retry do SDK desligado, 503 (e não 429) para o rate limit do
provider, health de readiness que responde 200 com o cache fora. Sem o porquê registrado, a
tendência é "consertar" essas escolhas e reintroduzir os problemas que elas evitam.

## Decisão

Registrar cada decisão significativa como um ADR em `docs/adr/`, no formato de Michael Nygard
(Status, Contexto, Decisão, Consequências), acrescido de **Alternativas consideradas**. ADRs
aceitos são imutáveis; mudanças entram como ADRs novos que substituem os antigos.

## Alternativas consideradas

- **Só comentários no código:** explicam o trecho, mas não decisões que atravessam vários
  arquivos (ex.: a ordem dos decorators) nem as alternativas descartadas.
- **Wiki ou documento externo:** sai de sincronia com o código e não aparece no review do PR.
- **Só o `DECISIONS.md` central:** é ótimo para a série de projetos, mas não viaja junto quando
  este repositório é copiado como template.

## Consequências

- Os ADRs vivem no repositório e são revisados no mesmo PR que a mudança.
- Escrever um ADR custa alguns minutos; o critério é "difícil de reverter ou surpreendente".
- Os ADRs 0002–0014 foram escritos retroativamente, a partir das decisões tomadas ao longo da
  construção do projeto (registradas no `DECISIONS.md` central).
