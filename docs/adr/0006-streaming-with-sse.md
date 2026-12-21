# 0006 — Streaming via SSE, com o primeiro evento antes da resposta

- **Status:** Aceito
- **Data:** 2026-11-21
- **Decisão global:** D-015, D-016

## Contexto

Respostas de LLM levam segundos; mostrar o texto conforme é gerado reduz a latência percebida
(TTFT). Uma vez enviado o status 200, não há como "voltar atrás" para um 503. E se o cliente
desconectar, o modelo continua gerando — e cobrando — se a conexão com o provedor não for fechada.

## Decisão

- `POST /v1/chat/stream` com **Server-Sent Events**: eventos `delta` (texto), `done` (o mesmo JSON
  do `/v1/chat`) ou `error` (o mesmo envelope de erro).
- A rota **lê o primeiro evento antes de responder**: falhas iniciais (provedor fora, request
  rejeitado) viram respostas HTTP normais; só falhas depois do início viram evento `error`.
- O port devolve `AsyncGenerator` (não só `AsyncIterator`) e cada camada encadeia
  `contextlib.aclosing`: a desconexão do cliente desce até o `async with` do SDK e fecha a conexão.
- Headers `Cache-Control: no-cache` e `X-Accel-Buffering: no` (proxies não seguram os eventos).

## Alternativas consideradas

- **WebSocket:** bidirecional e mais complexo (protocolo próprio, *load balancers*, reconexão);
  a geração de texto é unidirecional.
- **Responder 200 imediatamente:** mais simples, mas todo erro viraria evento — clientes e
  monitoramento perderiam o status HTTP para as falhas mais comuns.
- **Long polling / NDJSON:** funcionaria, mas SSE é o padrão usado pelos próprios provedores e
  tem suporte nativo no navegador (`EventSource`).

## Consequências

- Retry e fallback só atuam antes do primeiro evento (depois disso o texto já foi entregue).
- Falhas no meio aparecem como 200 no log de acesso: monitorar `llm_stream_failed`.
- Streaming não passa pelo cache de respostas.
