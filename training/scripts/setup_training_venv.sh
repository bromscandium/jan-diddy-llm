#!/bin/bash
set -euo pipefail
LLM="$(cd "$(dirname "$0")/../.." && pwd)"
VENV="$LLM/training/.venv"
echo "[1/3] create venv (uv, python 3.12) -> $VENV"
uv venv --clear --python 3.12 "$VENV"
echo "[2/3] read pinned training deps from pyproject.toml [dependency-groups] training"
mapfile -t DEPS < <("$VENV/bin/python" -c "import tomllib; print(chr(10).join(tomllib.load(open('$LLM/pyproject.toml','rb'))['dependency-groups']['training']))")
echo "[3/3] uv pip install: ${DEPS[*]}"
uv pip install --python "$VENV/bin/python" "${DEPS[@]}"
echo "done. training venv ready at $VENV"
