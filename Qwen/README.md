# Qwen4-35B-A3B Uncensored Home Server + Tailscale CLI

Run **`dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF`** in **`llama.cpp` Lazy Mode** on an **Ubuntu home server** (CPU + 32 GB RAM, e.g. Lenovo IdeaPad Gaming 3 `15IMH05`), expose it privately over **Tailscale**, and interact from any device strictly via CLI — with both a **Claude-Code-style local workspace agent** and a **regular uncensored chat mode**.

---

## Quant Recommendation for 32 GB RAM + CPU

Model: **[`dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF`](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF)**

Why `dealignai` over `AtomicChat` for this setup:
- Verified `0` tool-call errors and `0` repetition loops across 36-turn multi-step agentic stress tests and 262K max-context tests.
- Fresh ImMatrix calibration across 30 programming languages, tool calls, and all 4 Qwen4 reasoning effort levels (`off`, `low`, `high`, `xhigh`).

| Quant | Disk Size | Active RAM (`--lazy-mode on`) | Fit on 32 GB Ubuntu Server | Notes |
|---|---:|---:|---|---|
| **`Q4_K_M`** *(Recommended)* | `34.88 GiB` | **`~20.6 GiB`** (`~22.5 GB` w/ KV) | Comfortable (~8-9 GiB spare) | Best accuracy (`93.04%` top-1 match, `0.0349` KL). Needs ~42 GB free on NVMe SSD. |
| **`IQ2_XXS`** *(Light alternative)* | `20.87 GiB` | **`~10.1 GiB`** (`~12 GB` w/ KV) | Huge headroom | Use if server runs other heavy RAM services or disk space is tight (`85.88%` top-1 match). |

> **How Lazy Mode Works:** `Qwen4-35B-A3B` includes a ~20.5B-parameter per-layer n-gram embedding (`per_layer_token_embd` / Engram) table. Passing `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU` keeps that giant table mapped on your NVMe SSD and reads rows on demand instead of filling up all 32 GB of RAM.

---

## Step 1: Set Up the Ubuntu Home Server

Copy this `Qwen` folder to your Ubuntu home server (e.g. via `scp`, USB, or git), then run:

```bash
cd ~/Qwen/server
chmod +x setup-ubuntu.sh start-qwen-server.sh setup-tailscale.sh

# Recommended 32 GB setup (Q4_K_M on CPU + lazy mode):
./setup-ubuntu.sh --quant Q4_K_M

# Or lighter fallback if you want extra RAM headroom:
# ./setup-ubuntu.sh --quant IQ2_XXS
```

What `setup-ubuntu.sh` does:
1. Installs build tools & Python packages (`git`, `cmake`, `build-essential`, `libcurl4-openssl-dev`, `python3-venv`).
2. Compiles `llama.cpp` (`llama-server`) with `-DGGML_NATIVE=ON` for your Intel 10th-gen CPU (`AVX2`/`FMA`).
3. Downloads `Qwen4-35B-A3B-Q4_K_M.gguf` from `dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF` into `/opt/qwen4/models/`.
4. Installs `/opt/qwen4/start-qwen-server.sh`, `/opt/qwen4/config.env`, and `systemd` service `qwen4-llama.service` (auto-starts on boot, runs `-ngl 0 --load-mode mmap --lazy-mode on --jinja -ctk q8_0 -ctv q8_0 -c 32768`).

Verify lazy mode activated in logs:
```bash
sudo journalctl -u qwen4-llama -n 50 --no-pager | grep -i lazy
# Expect: per_layer_token_embd.weight ... lazy read enabled
```

---

## Step 2: Expose Privately via Tailscale

On the Ubuntu home server:

```bash
cd ~/Qwen/server
./setup-tailscale.sh
```

This runs `tailscale serve --bg http://127.0.0.1:8080`, giving you a private Tailnet-only HTTPS URL such as:
```text
https://ideapad-server.your-tailnet.ts.net
```
*(Nothing is exposed to the public internet or untrusted LAN clients. If HTTPS certificates aren't enabled in your Tailscale DNS admin settings, the script prints the direct Tailscale `http://100.x.y.z:8080` instructions.)*

---

## Step 3: Install and Use the CLI on Your Laptop / Client Devices

Make sure **Tailscale** is connected on your client device (Windows, macOS, or Linux).

### Install

**Windows (PowerShell):**
```powershell
cd C:\Users\harri\Documents\code\Qwen\cli
.\install.ps1
```

**Linux / macOS:**
```bash
cd ~/Qwen/cli
bash install.sh
```

### First-Time Configure

```bash
qwen --setup
```
Enter your Tailscale server URL (e.g. `https://ideapad-server.your-tailnet.ts.net`), preferred default mode (`code` or `chat`), and default reasoning effort (`low` is recommended for snappy CPU replies; switch to `high` / `xhigh` / `off` anytime).

### Daily Usage

```bash
# 1. Claude-Code-style agent for files & commands in the current directory:
cd my-project
qwen

# 2. Regular uncensored chat mode (no workspace tools):
qwen --chat

# 3. One-shot prompt (pipe or flag):
qwen --chat -p "Compare WireGuard and Tailscale ACLs"
git diff | qwen --chat -p "Review this diff"
```

### Inside the CLI

- `/code` — switch to local workspace Code Agent mode (`list_dir`, `read_file`, `search_files`, `glob_files`, `edit_file` with colored diff approval, `write_file`, `delete_file`, `run_command`)
- `/chat` — switch to Regular Chat mode (separate history, no tools)
- `/think <off|low|high|xhigh>` — switch Qwen4 reasoning effort live (`off` is fastest on CPU)
- `/show-think` — show or hide live `<think>` tokens while streaming
- `/system [prompt|clear]` — customize Regular Chat system prompt
- `/auto-edits` / `/auto-cmd` — toggle session auto-approvals
- `/cd <path>` — switch workspace directory
- `/connect <url>` / `/status` — update or test Tailscale connection
- `/clear` / `/save [file]` / `/exit`
