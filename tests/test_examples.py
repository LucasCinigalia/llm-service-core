"""Os exemplos em docs/examples também são código: rodam aqui com o provider fake.

Sem este teste, uma mudança no factory (o retry do commit 15a) quebrou o exemplo de tools sem
que nenhum teste percebesse — ele continuava "funcionando", só que sem chamar ferramentas.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).parents[1] / "docs" / "examples"


def run_example(name: str) -> str:
    env = {**os.environ, "LLM__DEFAULT_PROVIDER": "fake"}
    completed = subprocess.run(  # noqa: S603 — executa um arquivo nosso, com o mesmo Python
        [sys.executable, str(EXAMPLES / name)],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=True,
    )
    return completed.stdout


@pytest.mark.parametrize("name", sorted(p.name for p in EXAMPLES.glob("*.py")))
def test_example_runs(name: str) -> None:
    assert run_example(name).strip()


def test_tool_calling_example_actually_calls_tools() -> None:
    output = run_example("tool_calling.py")

    assert "modelo pediu: get_order_status" in output
    assert "modelo pediu: convert_currency" in output
    assert "iterações:   2" in output


def test_structured_output_example_prints_a_validated_ticket() -> None:
    output = run_example("structured_output.py")

    assert "categoria:" in output
    assert "tentativas:  1" in output
