#!/usr/bin/env bash
# Ставит torch/torchvision под текущую машину.
# Работает и с uv, и с обычным pip. Окружение должно уже существовать.
set -euo pipefail

cd "$(dirname "$0")/.."

PY="${PYTHON:-.venv/bin/python}"
if [ ! -x "$PY" ]; then
  echo "Не найден $PY" >&2
  echo "Создайте окружение: uv venv --python 3.11" >&2
  echo "или: python3.11 -m venv .venv" >&2
  exit 1
fi

INDEX="${TORCH_INDEX_URL:-}"
if [ -z "$INDEX" ]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    INDEX="https://download.pytorch.org/whl/cu124"
  else
    INDEX="https://download.pytorch.org/whl/cpu"
  fi
fi

echo "python : $PY"
echo "index  : $INDEX"

if command -v uv >/dev/null 2>&1; then
  uv pip install --python "$PY" torch torchvision --index-url "$INDEX"
else
  "$PY" -m pip install torch torchvision --index-url "$INDEX"
fi

echo "ok: torch установлен"
