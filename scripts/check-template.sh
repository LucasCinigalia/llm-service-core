#!/usr/bin/env bash
# Verifica o template Copier (ver copier.yml). Usado no CI; rode localmente com:
#   ./scripts/check-template.sh
#
# 1. Identidade: gerado com as respostas DESTE repositório, cada arquivo com `.jinja` tem que sair
#    idêntico ao original — prova que os templates não corrompem nada (quebras de linha, aspas).
# 2. Projeto real: gerado com outro nome e outras escolhas, o projeto tem que passar sozinho em
#    `uv sync --locked`, lint, mypy e testes — e não pode sobrar nada do template.
set -euo pipefail

COPIER="uvx copier==9.19.1"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

fail() { echo "FAIL: $*" >&2; exit 1; }

# --vcs-ref HEAD: usa o estado atual do repositório (inclusive mudanças ainda não commitadas).
generate() { # destino, respostas...
  local dest="$1"; shift
  $COPIER copy --quiet --defaults --vcs-ref HEAD "$@" "$ROOT" "$dest"
}

echo "==> 1/2 identidade: respostas deste repositório reproduzem os arquivos originais"
description="$(sed -n 's/^description = "\(.*\)"$/\1/p' "$ROOT/pyproject.toml")"
generate "$WORK/identity" \
  -d project_name="llm-service-core" -d project_slug="llm-service-core" \
  -d project_description="$description" -d author_name="Lucas Cinigalia"
while IFS= read -r template; do
  file="${template%.jinja}"
  case "$file" in
    README.md | "{{_copier_conf.answers_file}}") continue ;; # gerados de propósito diferentes
  esac
  cmp -s "$ROOT/$file" "$WORK/identity/$file" || {
    diff "$ROOT/$file" "$WORK/identity/$file" | head -20 || true # diff sai com 1 (há diferença)
    fail "$file.jinja não reproduz $file"
  }
done < <(cd "$ROOT" && git ls-files --cached --others --exclude-standard -- '*.jinja')

echo "==> 2/2 projeto gerado com outras respostas funciona sozinho"
generate "$WORK/acme" \
  -d project_name="Acme Support Bot" -d project_description='Assistente de suporte da "Acme".' \
  -d author_name="Acme Inc" -d llm_provider=anthropic -d enable_cache=true -d enable_rate_limit=true
cd "$WORK/acme"

[[ -z "$(find . -name '*.jinja' -o -name copier.yml -o -name CLAUDE.md -o -name check-template.sh)" ]] \
  || fail "arquivos do template vazaram para o projeto gerado"
# O CI gerado não pode chamar o que só existe no template (falharia em todo projeto novo).
broken="$(grep -rlE "check-template|copier" .github || true)"
[[ -z "$broken" ]] || fail "workflow gerado depende de arquivos do template: $broken"
leftovers="$(grep -rl "llm-service-core" . --exclude=README.md --exclude=.copier-answers.yml || true)"
[[ -z "$leftovers" ]] || fail "nome do template sobrou em: $leftovers"
grep -qx 'name = "acme-support-bot"' pyproject.toml || fail "nome em pyproject.toml"
grep -qx 'LLM__DEFAULT_PROVIDER=anthropic' .env.example || fail "provider no .env.example"
grep -qx 'CACHE__BACKEND=redis' .env.example || fail "cache no .env.example"
grep -qx 'RATE_LIMIT__ENABLED=true' .env.example || fail "rate limit no .env.example"

uv sync --locked --quiet # o uv.lock gerado bate com o pyproject.toml gerado
make lint typecheck test

echo "OK: template verificado"
