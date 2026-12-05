#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALL_ROOT="${XDG_DATA_HOME:-$HOME/.local/share}/qwen-cli"
VENV_DIR="${INSTALL_ROOT}/venv"
BIN_DIR="$HOME/.local/bin"

echo "Installing qwen-cli into ${INSTALL_ROOT} ..."
mkdir -p "$INSTALL_ROOT" "$BIN_DIR"

python3 -m venv "$VENV_DIR"
"${VENV_DIR}/bin/pip" install --upgrade pip >/dev/null
"${VENV_DIR}/bin/pip" install -e "$SCRIPT_DIR"

ln -sf "${VENV_DIR}/bin/qwen" "${BIN_DIR}/qwen"
ln -sf "${VENV_DIR}/bin/qwen-cli" "${BIN_DIR}/qwen-cli"

echo "Done! Ensure ${BIN_DIR} is in your PATH, then run: qwen --setup"
