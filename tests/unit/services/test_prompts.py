from pathlib import Path

import pytest

from app.domain.llm import PromptRef
from app.services.prompts import DEFAULT_PROMPTS_DIR, PromptError, PromptRegistry


def write_prompt(root: Path, name: str, version: int, meta: str, body: str) -> Path:
    path = root / name / f"v{version}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"+++\n{meta}\n+++\n{body}\n", encoding="utf-8")
    return path


GREETING_META = 'description = "Saudação"\nvariables = ["company"]'


@pytest.fixture
def prompts_dir(tmp_path: Path) -> Path:
    write_prompt(tmp_path, "greeting", 1, GREETING_META, "Você atende a ${company}.")
    write_prompt(tmp_path, "greeting", 2, GREETING_META, "Você atende a ${company}. Seja breve.")
    write_prompt(tmp_path, "static", 1, 'description = "Sem variáveis"', "Responda em JSON.")
    return tmp_path


def test_latest_version_is_returned_by_default(prompts_dir: Path) -> None:
    prompt = PromptRegistry(prompts_dir).get("greeting")

    assert prompt.ref == PromptRef(name="greeting", version=2)


def test_a_specific_version_can_be_pinned(prompts_dir: Path) -> None:
    rendered = PromptRegistry(prompts_dir).get("greeting", version=1).render(company="Acme")

    assert rendered.text == "Você atende a Acme."
    assert str(rendered.ref) == "greeting@v1"


def test_lists_prompt_names(prompts_dir: Path) -> None:
    assert PromptRegistry(prompts_dir).names() == ["greeting", "static"]


@pytest.mark.parametrize(
    ("values", "problem"),
    [({}, "missing variables ['company']"), ({"company": "A", "tone": "x"}, "unexpected ['tone']")],
)
def test_render_requires_exactly_the_declared_variables(
    prompts_dir: Path, values: dict[str, str], problem: str
) -> None:
    prompt = PromptRegistry(prompts_dir).get("greeting")

    with pytest.raises(PromptError, match=problem.replace("[", r"\[").replace("]", r"\]")):
        prompt.render(**values)


def test_unknown_prompt_or_version_lists_what_exists(prompts_dir: Path) -> None:
    registry = PromptRegistry(prompts_dir)

    with pytest.raises(PromptError, match="available"):
        registry.get("farewell")
    with pytest.raises(PromptError, match=r"no version 7; available: \[1, 2\]"):
        registry.get("greeting", version=7)


def test_json_braces_need_no_escaping(tmp_path: Path) -> None:
    # A razão de usar ${...} e não {...}: JSON no prompt não quebra nada.
    write_prompt(
        tmp_path,
        "extractor",
        1,
        'description = "x"\nvariables = ["field"]',
        'Responda no formato {"${field}": "valor"}. Custo em $$ (dólares).',
    )

    rendered = PromptRegistry(tmp_path).get("extractor").render(field="nome")

    assert rendered.text == 'Responda no formato {"nome": "valor"}. Custo em $ (dólares).'


# --- Validação no carregamento (fail fast) ----------------------------------------------------


@pytest.mark.parametrize(
    ("filename", "content", "problem"),
    [
        ("v1.txt.md", "+++\ndescription = 'x'\n+++\nOi", "named v<N>.md"),
        ("v0.md", "+++\ndescription = 'x'\n+++\nOi", "named v<N>.md"),
        ("v1.md", "Sem frontmatter", "frontmatter"),
        ("v1.md", "+++\ndescription = 'x'\nautor = 'eu'\n+++\nOi", "autor"),
        ("v1.md", "+++\ndescription = 'x'\n+++\nOi ${nome}", r"used \['nome'\]"),
        ("v1.md", "+++\ndescription = 'x'\nvariables = ['nome']\n+++\nOi", r"declared \['nome'\]"),
        ("v1.md", "+++\ndescription = 'x'\n+++\nCusta $ 5", "invalid placeholder"),
    ],
)
def test_invalid_prompt_files_fail_when_loading(
    tmp_path: Path, filename: str, content: str, problem: str
) -> None:
    path = tmp_path / "broken" / filename
    path.parent.mkdir()
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match=problem):
        PromptRegistry(tmp_path)


def test_shipped_prompts_are_valid() -> None:
    registry = PromptRegistry(DEFAULT_PROMPTS_DIR)

    assert {"support_assistant", "support_ticket_classifier"} <= set(registry.names())
    classifier = registry.get("support_ticket_classifier")
    assert classifier.render(company="Acme").text.startswith("Você classifica tickets")
