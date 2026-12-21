# 0002 — Arquitetura hexagonal com domínio puro

- **Status:** Aceito
- **Data:** 2026-11-20
- **Decisão global:** D-001, D-003

## Contexto

Serviços de LLM mudam de fornecedor, modelo e infraestrutura com frequência (preço, qualidade,
exigência do cliente, modelo rodando dentro da rede do cliente). A mesma regra de negócio também
precisa ser reaproveitada fora do HTTP: workers, servidores MCP, CLIs e avaliações (evals).

## Decisão

Camadas `api/` · `services/` · `domain/` · `infra/` · `core/`, com dependências apontando para
dentro:

- `domain/` contém modelos e **ports** (`typing.Protocol`) e só importa stdlib, Pydantic e ele
  mesmo. Um teste lê os imports via AST e falha se a regra for quebrada.
- Modelos de domínio são imutáveis e estritos (`frozen=True`, `extra="forbid"`, coleções como
  `tuple`). `None` significa "use o padrão"; quem preenche é o service.
- DTOs da API (`api/schemas/`) são separados dos modelos de domínio.
- `main.py` é o *composition root*: o único lugar que monta adapters a partir da configuração.

## Alternativas consideradas

- **Camadas "por tipo técnico" sem regra de dependência** (models/, utils/, clients/): começa mais
  rápido, mas os SDKs vazam para todo lado e trocar de provider vira refatoração geral.
- **Usar os modelos de domínio direto como schema HTTP:** menos código, mas acopla a API pública
  ao domínio — qualquer mudança interna vira quebra de contrato.
- **Clean Architecture completa** (entities/use cases/interface adapters/frameworks com DTOs entre
  todas as camadas): mais cerimônia do que um serviço deste tamanho precisa.

## Consequências

- Trocar provider, cache ou framework web não toca em `domain/` nem em `services/`.
- Requests imutáveis são *hashable* — base para o cache de respostas.
- Há conversões explícitas DTO ↔ domínio (`to_domain`/`from_domain`): mais código, mas cada borda
  valida o que é dela (ex.: tamanho máximo de mensagem fica no DTO, não no domínio).
- Para "mudar" um modelo usa-se `model_copy(update=...)`.
