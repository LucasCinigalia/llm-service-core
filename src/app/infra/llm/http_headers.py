"""Leitura de headers HTTP comuns às APIs de LLM."""

from collections.abc import Mapping


def parse_retry_after(headers: Mapping[str, str]) -> float | None:
    """Segundos a esperar segundo o provedor, ou ``None`` se ele não informou.

    Aceita ``retry-after-ms`` (milissegundos, usado pela OpenAI) e ``retry-after`` em segundos.
    O formato de data HTTP do ``retry-after`` é raro nessas APIs e é ignorado.
    """
    for name, scale in (("retry-after-ms", 1000.0), ("retry-after", 1.0)):
        value = headers.get(name)
        if value is None:
            continue
        try:
            seconds = float(value) / scale
        except ValueError:
            continue
        if seconds >= 0:
            return seconds
    return None
