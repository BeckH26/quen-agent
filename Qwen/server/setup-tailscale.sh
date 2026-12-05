#!/usr/bin/env bash
set -euo pipefail

# Exposes local llama-server (127.0.0.1:8080) privately to your Tailscale tailnet.

if [[ -z "${1:-}" && -f "/opt/qwen4/config.env" ]]; then
  # shellcheck disable=SC1091
  source /opt/qwen4/config.env
fi
PORT="${1:-${PORT:-8080}}"

if ! command -v tailscale >/dev/null 2>&1; then
  echo "Tailscale is not installed. Installing official Tailscale package..."
  curl -fsSL https://tailscale.com/install.sh | sh
fi

if ! tailscale status >/dev/null 2>&1; then
  echo "Tailscale is not logged in yet. Run:"
  echo "  sudo tailscale up"
  exit 1
fi

TS_DNS="$(tailscale status --json | python3 -c 'import json,sys; d=json.load(sys.stdin); print((d.get("Self",{}).get("DNSName") or "").rstrip("."))')"
TS_IP="$(tailscale ip -4 | head -n 1)"

echo "Configuring Tailscale Serve -> http://127.0.0.1:${PORT} ..."
if sudo tailscale serve --bg "http://127.0.0.1:${PORT}"; then
  echo ""
  echo "=== Tailscale Serve active (Tailnet-only HTTPS) ==="
  if [[ -n "$TS_DNS" ]]; then
    echo "Use this URL in qwen-cli on your laptop/devices:"
    echo "  https://${TS_DNS}"
  else
    echo "Run 'tailscale serve status' to view your *.ts.net URL."
  fi
else
  echo ""
  echo "Could not enable 'tailscale serve' automatically (HTTPS certs may need to be enabled in Tailscale Admin -> DNS)."
  echo "Alternative without Tailscale Serve:"
  echo "  1. Set HOST=\"${TS_IP}\" in /opt/qwen4/config.env"
  echo "  2. sudo systemctl restart qwen4-llama"
  echo "  3. Connect qwen-cli to: http://${TS_IP}:${PORT}"
fi
