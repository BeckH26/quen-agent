#!/usr/bin/env bash
set -euo pipefail

# Ubuntu Server automated setup for Qwen4-35B-A3B-UNCENSORED-GGUF on CPU+RAM (Lazy Mode)
# Designed for IdeaPad Gaming 3 15IMH05 (32 GB RAM + NVMe SSD) or similar Ubuntu hosts.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="/opt/qwen4"
MODEL_REPO="dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF"
QUANT="Q4_K_M"
WITH_VISION="false"
WITH_MTP="false"
SKIP_BUILD="false"
SKIP_DOWNLOAD="false"
NON_INTERACTIVE="false"
API_KEY=""

usage() {
  cat <<EOF
Usage: $0 [options]
  --quant <Q4_K_M|IQ2_XXS>  Quantization to download/configure (default: Q4_K_M)
  --base-dir <path>         Install directory (default: /opt/qwen4)
  --with-vision             Also download mmproj-Qwen4-35B-A3B-BF16.gguf (~0.84 GiB)
  --with-mtp                Also download mtp-Qwen4-35B-A3B-Q4_K_M.gguf (~1.21 GiB)
  --api-key <key>           Optional Bearer API key for llama-server
  --skip-build              Skip building llama.cpp (use existing binary)
  --skip-download           Skip downloading model weights from Hugging Face
  --non-interactive         Do not prompt for confirmation
  -h, --help                Show help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --quant) QUANT="$2"; shift 2 ;;
    --base-dir) BASE_DIR="$2"; shift 2 ;;
    --with-vision) WITH_VISION="true"; shift ;;
    --with-mtp) WITH_MTP="true"; shift ;;
    --api-key) API_KEY="$2"; shift 2 ;;
    --skip-build) SKIP_BUILD="true"; shift ;;
    --skip-download) SKIP_DOWNLOAD="true"; shift ;;
    --non-interactive) NON_INTERACTIVE="true"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

case "$QUANT" in
  Q4_K_M|IQ2_XXS|Q6_K|Q8_0) ;;
  *) echo "Unsupported quant '$QUANT'. Expected Q4_K_M or IQ2_XXS." >&2; exit 1 ;;
esac

MODEL_DIR="${BASE_DIR}/models"
LLAMA_DIR="${BASE_DIR}/llama.cpp"
LLAMA_BIN="${LLAMA_DIR}/build/bin/llama-server"
RUN_USER="${SUDO_USER:-$USER}"
RUN_GROUP="$(id -gn "$RUN_USER")"

echo "=== Qwen4-35B-A3B Ubuntu Home Server Setup ==="
echo "Install dir:  $BASE_DIR"
echo "Run user:     $RUN_USER"
echo "Quantization: $QUANT (repo: $MODEL_REPO)"

# Hardware sanity checks
RAM_KB="$(awk '/MemTotal/ {print $2}' /proc/meminfo)"
RAM_GB="$((RAM_KB / 1024 / 1024))"
echo "Detected RAM: ${RAM_GB} GiB"
if [[ "$QUANT" == "Q4_K_M" && "$RAM_GB" -lt 28 ]]; then
  echo "WARNING: Q4_K_M needs ~21-24 GiB active RAM even in lazy-mode. Consider '--quant IQ2_XXS' (~11 GiB active)." >&2
fi

sudo mkdir -p "$BASE_DIR" "$MODEL_DIR"
sudo chown -R "${RUN_USER}:${RUN_GROUP}" "$BASE_DIR"

AVAIL_GB="$(df -BG --output=avail "$BASE_DIR" | tail -1 | tr -dc '0-9')"
echo "Free disk on $BASE_DIR: ${AVAIL_GB} GiB"
if [[ "$QUANT" == "Q4_K_M" && "$AVAIL_GB" -lt 42 ]]; then
  echo "WARNING: Q4_K_M is ~35 GiB plus build files (~2 GiB). Available: ${AVAIL_GB} GiB." >&2
fi

if [[ "$NON_INTERACTIVE" != "true" ]]; then
  read -r -p "Continue with installation? [Y/n] " ans
  if [[ "${ans:-Y}" =~ ^[Nn] ]]; then
    exit 0
  fi
fi

echo "--- Installing Ubuntu build & Python packages ---"
sudo apt-get update
sudo apt-get install -y \
  git cmake build-essential pkg-config \
  libcurl4-openssl-dev curl ca-certificates \
  python3 python3-venv python3-pip

if [[ "$SKIP_BUILD" != "true" ]]; then
  echo "--- Cloning/updating and compiling llama.cpp (native CPU AVX2/FMA) ---"
  if [[ ! -d "$LLAMA_DIR/.git" ]]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
  else
    git -C "$LLAMA_DIR" pull --ff-only
  fi

  cmake -S "$LLAMA_DIR" -B "${LLAMA_DIR}/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_NATIVE=ON \
    -DLLAMA_CURL=ON \
    -DLLAMA_BUILD_TESTS=OFF

  cmake --build "${LLAMA_DIR}/build" --target llama-server -j"$(nproc)"
fi

if [[ ! -x "$LLAMA_BIN" ]]; then
  echo "Error: llama-server build failed; missing $LLAMA_BIN" >&2
  exit 1
fi

if [[ "$SKIP_DOWNLOAD" != "true" ]]; then
  echo "--- Setting up Hugging Face downloader venv ---"
  if [[ ! -d "${BASE_DIR}/hf-venv" ]]; then
    python3 -m venv "${BASE_DIR}/hf-venv"
  fi
  "${BASE_DIR}/hf-venv/bin/pip" install --upgrade pip >/dev/null
  "${BASE_DIR}/hf-venv/bin/pip" install -q "huggingface_hub>=0.25"

  FILES_TO_GET=("Qwen4-35B-A3B-${QUANT}.gguf")
  if [[ "$WITH_VISION" == "true" ]]; then
    FILES_TO_GET+=("mmproj-Qwen4-35B-A3B-BF16.gguf")
  fi
  if [[ "$WITH_MTP" == "true" ]]; then
    if [[ "$QUANT" == "Q8_0" || "$QUANT" == "Q6_K" ]]; then
      FILES_TO_GET+=("mtp-Qwen4-35B-A3B-Q8_0.gguf")
    else
      FILES_TO_GET+=("mtp-Qwen4-35B-A3B-Q4_K_M.gguf")
    fi
  fi

  echo "--- Downloading GGUF files from ${MODEL_REPO} (resume supported) ---"
  "${BASE_DIR}/hf-venv/bin/python" - "$MODEL_REPO" "$MODEL_DIR" "${FILES_TO_GET[@]}" <<'PY'
import sys
from huggingface_hub import hf_hub_download

repo = sys.argv[1]
local_dir = sys.argv[2]
files = sys.argv[3:]

for fname in files:
    print(f"Downloading {fname} -> {local_dir} ...")
    path = hf_hub_download(repo_id=repo, filename=fname, local_dir=local_dir)
    print(f"Ready: {path}")
PY
fi

echo "--- Installing server scripts and config ---"
cp "${SCRIPT_DIR}/start-qwen-server.sh" "${BASE_DIR}/start-qwen-server.sh"
chmod +x "${BASE_DIR}/start-qwen-server.sh"

if [[ ! -f "${BASE_DIR}/config.env" ]]; then
  cp "${SCRIPT_DIR}/config.env.example" "${BASE_DIR}/config.env"
fi

# Update configured values cleanly
python3 - "${BASE_DIR}/config.env" "$BASE_DIR" "$MODEL_DIR" "$LLAMA_BIN" "$QUANT" "$WITH_VISION" "$WITH_MTP" "$API_KEY" <<'PY'
import pathlib, re, sys
cfg_path, base_dir, model_dir, llama_bin, quant, vision, mtp, api_key = sys.argv[1:]
text = pathlib.Path(cfg_path).read_text()
updates = {
    "BASE_DIR": base_dir,
    "MODEL_DIR": model_dir,
    "LLAMA_BIN": llama_bin,
    "QUANT": quant,
    "ENABLE_VISION": vision,
    "ENABLE_MTP": mtp,
}
if api_key:
    updates["API_KEY"] = api_key
for k, v in updates.items():
    text = re.sub(rf'^{k}=.*$', f'{k}="{v}"', text, flags=re.MULTILINE)
pathlib.Path(cfg_path).write_text(text)
PY

echo "--- Installing systemd unit qwen4-llama.service ---"
SERVICE_TMP="$(mktemp)"
sed \
  -e "s|__RUN_USER__|${RUN_USER}|g" \
  -e "s|__RUN_GROUP__|${RUN_GROUP}|g" \
  -e "s|__BASE_DIR__|${BASE_DIR}|g" \
  "${SCRIPT_DIR}/qwen4-llama.service" > "$SERVICE_TMP"
sudo mv "$SERVICE_TMP" /etc/systemd/system/qwen4-llama.service
sudo chmod 644 /etc/systemd/system/qwen4-llama.service
sudo systemctl daemon-reload
sudo systemctl enable qwen4-llama.service
sudo systemctl restart qwen4-llama.service

echo ""
echo "=== Server installed and started! ==="
echo "Check startup logs (look for 'lazy read enabled' on per_layer_token_embd):"
echo "  sudo journalctl -u qwen4-llama -f"
echo ""
echo "Next step: expose privately over Tailscale:"
echo "  bash ${SCRIPT_DIR}/setup-tailscale.sh"
