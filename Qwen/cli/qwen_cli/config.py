"""Persistent user configuration for qwen-cli."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

ModeType = Literal["code", "chat"]
EffortType = Literal["off", "low", "high", "xhigh"]

VALID_MODES: tuple[str, ...] = ("code", "chat")
VALID_EFFORTS: tuple[str, ...] = ("off", "low", "high", "xhigh")


def get_config_path() -> Path:
    override = os.environ.get("QWEN_CLI_CONFIG")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".config" / "qwen-cli" / "config.json"


def normalize_server_url(raw_url: str) -> str:
    url = raw_url.strip().rstrip("/")
    if not url:
        return ""
    if "://" not in url:
        # Tailscale MagicDNS hostnames (*.ts.net) use HTTPS via `tailscale serve`;
        # raw Tailscale IPs (100.x.y.z) without port or explicit scheme default to http.
        if ".ts.net" in url:
            url = f"https://{url}"
        else:
            url = f"http://{url}"
    return url.rstrip("/")


@dataclass
class AppConfig:
    server_url: str = ""
    api_key: str = ""
    model: str = "qwen4-35b-a3b-uncensored"
    default_mode: ModeType = "code"
    reasoning_effort: EffortType = "low"
    show_thinking: bool = True
    max_tokens: int = 16384
    timeout_seconds: float = 600.0
    chat_system_prompt: str = ""
    auto_approve_edits: bool = False
    auto_approve_commands: bool = False
    verify_tls: bool = True

    def normalized_url(self) -> str:
        return normalize_server_url(self.server_url)


def load_config() -> AppConfig:
    cfg = AppConfig()
    path = get_config_path()
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for field_name in asdict(cfg):
                    if field_name in raw and raw[field_name] is not None:
                        setattr(cfg, field_name, raw[field_name])
        except (OSError, json.JSONDecodeError):
            pass

    # Environment variable overrides
    if env_url := os.environ.get("QWEN_SERVER_URL"):
        cfg.server_url = env_url
    if env_key := os.environ.get("QWEN_API_KEY"):
        cfg.api_key = env_key
    if env_model := os.environ.get("QWEN_MODEL"):
        cfg.model = env_model

    if cfg.default_mode not in VALID_MODES:
        cfg.default_mode = "code"
    if cfg.reasoning_effort not in VALID_EFFORTS:
        cfg.reasoning_effort = "low"
    return cfg


def save_config(cfg: AppConfig) -> Path:
    path = get_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = asdict(cfg)
    data["server_url"] = cfg.normalized_url()
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path
