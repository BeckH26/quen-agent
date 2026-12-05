# qwen-cli

Terminal coding agent (Claude Code style) and regular chat client for a remote `llama-server` running **Qwen4-35B-A3B Uncensored** over **Tailscale**.

## Install

Windows (PowerShell):
```powershell
.\install.ps1
```

Linux / macOS:
```bash
bash install.sh
```

## Usage

```bash
qwen --setup          # Configure Tailscale URL and defaults
qwen                  # Start in Code Agent mode in the current directory
qwen --chat           # Start in Regular Chat mode (no workspace tools)
qwen -p "explain git" # One-shot prompt
```
