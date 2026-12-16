"""Apoio comum para erros de validação de conteúdo gerado por LLMs."""

from pydantic import ValidationError

MAX_REPORTED_ERRORS = 10


def summarize_validation_error(exc: ValidationError) -> list[dict[str, str]]:
    """Resume ONDE e O QUE falhou, sem o valor recebido.

    ``include_input=False``: o conteúdo gerado pode ter dados do usuário — não vai para logs,
    respostas nem mensagens de correção; o modelo só precisa de ``loc`` e ``msg`` para corrigir.
    """
    return [
        {"loc": ".".join(str(part) for part in error["loc"]) or "$", "msg": error["msg"]}
        for error in exc.errors(include_input=False)[:MAX_REPORTED_ERRORS]
    ]
