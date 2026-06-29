#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${ROOT_DIR}/.venv-docufcn"
UV_BIN="${ROOT_DIR}/.venv/bin/uv"

if [ ! -x "${UV_BIN}" ] && command -v uv >/dev/null 2>&1; then
  UV_BIN="$(command -v uv)"
fi

rm -rf "${VENV_DIR}"

if command -v python3.10 >/dev/null 2>&1; then
  python3.10 -m venv "${VENV_DIR}"
elif [ -x "${UV_BIN}" ]; then
  "${UV_BIN}" python install 3.10
  "${UV_BIN}" venv --python 3.10 "${VENV_DIR}"
else
  echo "python3.10 was not found, and ${UV_BIN} is not available." >&2
  echo "Install Python 3.10 or install uv in the main .venv first: .venv/bin/pip install uv" >&2
  exit 1
fi

if [ ! -x "${UV_BIN}" ]; then
  "${VENV_DIR}/bin/python" -m ensurepip --upgrade
  "${VENV_DIR}/bin/python" -m pip install uv
  UV_BIN="${VENV_DIR}/bin/uv"
fi

"${UV_BIN}" pip install --python "${VENV_DIR}/bin/python" --index-url https://download.pytorch.org/whl/cpu "torch==2.1.0+cpu"
"${UV_BIN}" pip install --python "${VENV_DIR}/bin/python" --no-deps doc-ufcn
"${UV_BIN}" pip install --python "${VENV_DIR}/bin/python" \
  "huggingface-hub==0.19.0" \
  "numpy==1.26.2" \
  "opencv-python-headless==4.7.0.72" \
  "pyyaml==6.0.1" \
  "requests>=2,<3" \
  "teklia-toolbox==0.1.3"

"${VENV_DIR}/bin/python" - <<'PY'
from doc_ufcn import models

model_path, parameters = models.download_model("generic-page")
print(f"Downloaded Doc-UFCN generic-page model: {model_path}")
print(f"Input size: {parameters['input_size']}")
PY

echo "Doc-UFCN environment is ready at ${VENV_DIR}"
