# 0013 — Rate limiting por janela deslizante, *fail open*

- **Status:** Aceito
- **Data:** 2026-12-20
- **Decisão global:** D-028

## Contexto

Cada request custa dinheiro (tokens). Sem limite, um cliente com bug num loop — ou mal-intencionado
— gera uma conta enorme e degrada o serviço para os outros. Com várias réplicas, o limite precisa
ser compartilhado.

## Decisão

- **Algoritmo:** janela deslizante aproximada — contadores da janela atual e da anterior,
  `estimativa = anterior × (1 − fração decorrida) + atual`. Implementado como **função pura**
  (`decide`), usada pelos adapters em memória e Redis (`INCR` + `EXPIRE` numa transação).
- **HTTP:** middleware ASGI nas rotas `RATE_LIMIT__PATH_PREFIX` (`/v1/`); health checks nunca são
  limitados. Acima do limite: **429** com o envelope de erro e `Retry-After`; toda resposta leva
  `RateLimit-Limit`, `RateLimit-Remaining` e `RateLimit-Reset`.
- **Cliente:** o header `RATE_LIMIT__CLIENT_ID_HEADER` (ex.: `X-API-Key`), guardado como **hash**;
  senão o IP. `X-Forwarded-For` só com `RATE_LIMIT__TRUST_FORWARDED_FOR=true`.
- **Fail open:** Redis fora → a requisição passa e o evento é logado.

## Alternativas consideradas

- **Janela fixa:** permite o dobro do limite na virada da janela.
- **Log de timestamps (janela deslizante exata):** memória proporcional ao limite por cliente.
- **Token bucket:** ótimo para rajadas controladas; mais estado e mais difícil de explicar nos
  headers. A função pura permite trocar o algoritmo sem mexer nos adapters.
- **Dependência do FastAPI por rota:** não alcança os headers das respostas de streaming.
- **Fail closed:** derrubaria a API inteira por causa de uma dependência de proteção.
- **Só no API gateway:** recomendado também em produção; aqui o limite fica no código para o
  template funcionar sozinho e por cliente da aplicação.

## Consequências

- Durante uma queda do Redis ninguém é limitado: o custo fica protegido por outras barreiras
  (`max_output_tokens`, limite de iterações de tools, alertas de custo).
- Desligado por padrão (`RATE_LIMIT__ENABLED=false`).
