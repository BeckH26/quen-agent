#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="${CONFIG_FILE:-$SCRIPT_DIR/config.env}"

if [[ ! -f "$CONFIG_FILE" ]]; then
  echo "Error: Config file not found at $CONFIG_FILE" >&2
  echo "Copy config.env.example to config.env or run setup-ubuntu.sh first." >&2
  exit 1
fi

# shellcheck disable=SC1090
source "$CONFIG_FILE"

MODEL_PATH="${MODEL_DIR}/Qwen4-35B-A3B-${QUANT}.gguf"
if [[ ! -x "$LLAMA_BIN" ]]; then
  echo "Error: llama-server binary not found or not executable at: $LLAMA_BIN" >&2
  exit 1
fi

if [[ ! -f "$MODEL_PATH" ]]; then
  echo "Error: GGUF model file not found at: $MODEL_PATH" >&2
  exit 1
fi

# Detect physical CPU cores (for memory-bandwidth-bound CPU MoE decode, physical cores > HT threads)
if [[ -z "${THREADS:-}" ]]; then
  if command -v lscpu >/dev/null 2>&1; then
    THREADS="$(lscpu -p=Core,Socket 2>/dev/null | grep -v '^#' | sort -u | wc -l || true)"
  fi
  if [[ -z "${THREADS:-}" || "$THREADS" -lt 1 ]]; then
    THREADS="$(nproc)"
  fi
fi

if [[ -z "${THREADS_BATCH:-}" ]]; then
  THREADS_BATCH="$THREADS"
fi

ARGS=(
  -m "$MODEL_PATH"
  --alias "qwen4-35b-a3b-uncensored"
  -ngl "${NGL:-0}"
  --load-mode "${LOAD_MODE:-mmap}"
  --lazy-mode "${LAZY_MODE:-on}"
  -ot "per_layer_token_embd=CPU"
  -fa auto
  -ctk "${KV_CACHE_TYPE:-q8_0}"
  -ctv "${KV_CACHE_TYPE:-q8_0}"
  -c "${CTX_SIZE:-32768}"
  -np 1
  -t "$THREADS"
  -tb "$THREADS_BATCH"
  --jinja
  --reasoning-format auto
  --no-warmup
  --temp "${TEMP:-1.0}"
  --top-p "${TOP_P:-0.95}"
  --top-k "${TOP_K:-20}"
  --min-p "${MIN_P:-0.0}"
  --host "${HOST:-127.0.0.1}"
  --port "${PORT:-8080}"
)

if [[ -n "${API_KEY:-}" ]]; then
  ARGS+=(--api-key "$API_KEY")
fi

if [[ "${ENABLE_VISION:-false}" == "true" ]]; then
  MMPROJ_PATH="${MODEL_DIR}/mmproj-Qwen4-35B-A3B-BF16.gguf"
  if [[ -f "$MMPROJ_PATH" ]]; then
    ARGS+=(--mmproj "$MMPROJ_PATH")
  else
    echo "Warning: ENABLE_VISION=true but $MMPROJ_PATH missing; skipping mmproj." >&2
  fi
fi

if [[ "${ENABLE_MTP:-false}" == "true" ]]; then
  if [[ "$QUANT" == "Q8_0" || "$QUANT" == "Q6_K" ]]; then
    MTP_FILE="mtp-Qwen4-35B-A3B-Q8_0.gguf"
  else
    MTP_FILE="mtp-Qwen4-35B-A3B-Q4_K_M.gguf"
  fi
  MTP_PATH="${MODEL_DIR}/${MTP_FILE}"
  if [[ -f "$MTP_PATH" ]]; then
    ARGS+=(-md "$MTP_PATH" --spec-type draft-mtp --spec-draft-n-max 3)
  else
    echo "Warning: ENABLE_MTP=true but $MTP_PATH missing; skipping MTP." >&2
  fi
fi

if [[ -n "${EXTRA_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  EXTRA_ARR=($EXTRA_ARGS)
  ARGS+=("${EXTRA_ARR[@]}")
fi

echo "Starting llama-server for Qwen4-35B-A3B (${QUANT})"
echo "  Model:      $MODEL_PATH"
echo "  Lazy mode:  ${LAZY_MODE:-on} (load-mode=${LOAD_MODE:-mmap})"
echo "  Threads:    decode=$THREADS batch=$THREADS_BATCH"
echo "  Context:    ${CTX_SIZE:-32768} (kv=${KV_CACHE_TYPE:-q8_0})"
echo "  Endpoint:   http://${HOST:-127.0.0.1}:${PORT:-8080}"

exec "$LLAMA_BIN" "${ARGS[@]}"
