# 0003 — Port `LLMProvider` próprio, sem framework de LLM no núcleo

- **Status:** Aceito
- **Data:** 2026-11-20
- **Decisão global:** D-002, D-017

## Contexto

O núcleo precisa falar com vários provedores (Anthropic, OpenAI e APIs compatíveis) e empilhar
comportamentos transversais (retry, fallback, cache) sem que os casos de uso saibam disso.
Frameworks como LangChain e LiteLLM oferecem essa abstração pronta.

## Decisão

Definir o port `LLMProvider` como `typing.Protocol`, com `name`, `chat()`, `stream()` (devolve
`AsyncGenerator`) e `aclose()`. Cada provedor tem um adapter próprio sobre o **SDK oficial**, que
traduz request, resposta, uso de tokens e exceções para o domínio. Comportamentos transversais são
**decorators** que também implementam o port.

## Alternativas consideradas

- **LangChain no núcleo:** grande superfície de API, mudanças frequentes entre versões e muitas
  camadas entre o código e a chamada HTTP — difícil de depurar e de entender o que de fato é
  enviado. Fica reservado para onde agrega (LangGraph nos projetos de agentes).
- **LiteLLM:** normaliza muitos provedores num formato OpenAI, mas recursos específicos (thinking
  assinado da Anthropic, `effort`, formatos de saída estruturada) ficam atrás de uma tradução que
  não controlamos.
- **Classe base abstrata (ABC) em vez de `Protocol`:** obrigaria herança; com tipagem estrutural,
  qualquer classe com a forma certa é um provider (inclusive dublês de teste).

## Consequências

- Controle total do que é enviado e recebido; sem dependências pesadas no núcleo.
- Todo provider novo exige um adapter e um *harness* na suíte de contrato (ADR 0004).
- Recursos novos de um provedor exigem atualizar o adapter — mantido pela verificação do SDK
  instalado e da documentação atual antes de escrever (D-018).
