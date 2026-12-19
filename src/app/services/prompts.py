"""Prompts versionados como arquivos ("prompt as code").

Cada prompt vive em ``<diretório>/<nome>/v<N>.md``: metadados em TOML entre ``+++`` e o texto
do prompt em Markdown, com variáveis no formato ``${variavel}``::

    +++
    description = "Classifica tickets de suporte"
    variables = ["company"]
    +++
    Você classifica tickets de suporte da ${company}.

Por quê:
- o prompt é revisado em PR, tem histórico no git e pode ser comparado entre versões;
- cada resposta registra QUAL versão a gerou (``PromptRef``) — base dos evals do Projeto 2;
- uma versão nova é um arquivo novo: a anterior continua disponível para comparação e rollback.

Variáveis usam ``string.Template`` (``${nome}``) e não ``str.format`` (``{nome}``): prompts
frequentemente contêm JSON, e as chaves ``{ }`` do JSON quebrariam o ``format``.
"""

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from string import Template

from pydantic import BaseModel, ConfigDict, Field

from app.domain.llm import PromptRef

DEFAULT_PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"
_FILENAME = re.compile(r"^v(?P<version>[1-9]\d*)\.md$")
_FRONTMATTER = re.compile(r"\A\+\+\+\n(?P<meta>.*?)\n\+\+\+\n(?P<body>.*)\Z", re.DOTALL)


class PromptError(ValueError):
    """Prompt mal definido ou mal usado — erro de programação/configuração, não do usuário."""


class PromptMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    description: str = Field(min_length=1)
    variables: tuple[str, ...] = ()


@dataclass(frozen=True)
class RenderedPrompt:
    text: str
    ref: PromptRef


@dataclass(frozen=True)
class PromptTemplate:
    ref: PromptRef
    description: str
    variables: frozenset[str]
    template: Template

    def render(self, **values: str) -> RenderedPrompt:
        """Preenche as variáveis. Exige exatamente as declaradas: nem faltando, nem sobrando."""
        given = set(values)
        if given != self.variables:
            missing = sorted(self.variables - given)
            unexpected = sorted(given - self.variables)
            msg = f"prompt {self.ref}: missing variables {missing}, unexpected {unexpected}"
            raise PromptError(msg)
        return RenderedPrompt(text=self.template.substitute(values), ref=self.ref)


class PromptRegistry:
    """Carrega TODOS os prompts de um diretório na criação (fail fast) e os serve por nome."""

    def __init__(self, directory: Path = DEFAULT_PROMPTS_DIR) -> None:
        self._prompts: dict[str, dict[int, PromptTemplate]] = {}
        for path in sorted(directory.glob("*/v*.md")):
            prompt = _load(path)
            self._prompts.setdefault(prompt.ref.name, {})[prompt.ref.version] = prompt

    def names(self) -> list[str]:
        return sorted(self._prompts)

    def get(self, name: str, version: int | None = None) -> PromptTemplate:
        """A versão pedida — ou a MAIS RECENTE, quando ``version`` é ``None``.

        Em produção, prefira fixar a versão: assim uma versão nova só entra quando você decide
        (depois de passar nos evals), e não no próximo deploy por acidente.
        """
        versions = self._prompts.get(name)
        if not versions:
            msg = f"unknown prompt {name!r}; available: {self.names()}"
            raise PromptError(msg)
        chosen = max(versions) if version is None else version
        if chosen not in versions:
            msg = f"prompt {name!r} has no version {chosen}; available: {sorted(versions)}"
            raise PromptError(msg)
        return versions[chosen]


def _load(path: Path) -> PromptTemplate:
    match = _FILENAME.match(path.name)
    if not match:
        msg = f"{path}: prompt files must be named v<N>.md (ex.: v1.md)"
        raise PromptError(msg)
    parts = _FRONTMATTER.match(path.read_text(encoding="utf-8"))
    if not parts:
        msg = f"{path}: missing '+++' TOML frontmatter"
        raise PromptError(msg)
    metadata = PromptMetadata.model_validate(tomllib.loads(parts["meta"]))
    template = Template(parts["body"].strip())
    if not template.is_valid():
        msg = f"{path}: invalid placeholder (use ${{name}}; a literal $ is written $$)"
        raise PromptError(msg)
    # As variáveis declaradas precisam bater com as usadas no texto — pega erro de digitação
    # (`${compnay}`) e variável esquecida no frontmatter ANTES de o prompt chegar ao modelo.
    used, declared = set(template.get_identifiers()), set(metadata.variables)
    if used != declared:
        msg = f"{path}: variables used {sorted(used)} != declared {sorted(declared)}"
        raise PromptError(msg)
    return PromptTemplate(
        ref=PromptRef(name=path.parent.name, version=int(match["version"])),
        description=metadata.description,
        variables=frozenset(declared),
        template=template,
    )
