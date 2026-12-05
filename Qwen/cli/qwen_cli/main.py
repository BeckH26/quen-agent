"""CLI entrypoint and interactive REPL for qwen-cli."""

from __future__ import annotations

import argparse
import os
import shlex
import sys
from pathlib import Path

from .agent import AgentSession
from .client import LlamaClient
from .config import (
    VALID_EFFORTS,
    AppConfig,
    EffortType,
    ModeType,
    get_config_path,
    load_config,
    normalize_server_url,
    save_config,
)
from .ui import console, create_prompt_session, print_banner, print_help


def run_setup_wizard(cfg: AppConfig) -> AppConfig:
    console.print("[bold cyan]Qwen4 Tailscale CLI Setup[/bold cyan]")
    default_url = cfg.server_url or "https://your-server.your-tailnet.ts.net"
    raw_url = input(f"Home server Tailscale URL [{default_url}]: ").strip()
    if raw_url:
        cfg.server_url = normalize_server_url(raw_url)
    elif not cfg.server_url:
        cfg.server_url = normalize_server_url(default_url)

    raw_key = input("API key (leave blank if none): ").strip()
    if raw_key:
        cfg.api_key = raw_key

    raw_mode = input(f"Default mode (code/chat) [{cfg.default_mode}]: ").strip().lower()
    if raw_mode in ("code", "chat"):
        cfg.default_mode = raw_mode  # type: ignore[assignment]

    raw_think = input(
        f"Default reasoning effort (off/low/high/xhigh) [{cfg.reasoning_effort}]: "
    ).strip().lower()
    if raw_think in VALID_EFFORTS:
        cfg.reasoning_effort = raw_think  # type: ignore[assignment]

    saved_path = save_config(cfg)
    console.print(f"[green]Saved config to {saved_path}[/green]")
    _print_health_check(cfg)
    return cfg


def _print_health_check(cfg: AppConfig) -> str:
    if not cfg.normalized_url():
        return "[yellow]not configured[/yellow]"
    try:
        info = LlamaClient(cfg).check_health()
        status = info.get("status_code")
        models = info.get("models") or []
        if status == 200:
            if models and cfg.model not in models:
                cfg.model = models[0]
            return f"[green]connected (HTTP 200 · model={cfg.model})[/green]"
        return f"[yellow]HTTP {status}[/yellow]"
    except Exception as exc:  # noqa: BLE001
        return f"[red]unreachable ({exc})[/red]"


def handle_slash_command(raw: str, session: AgentSession) -> bool:
    """Handle a slash command. Returns False if user asked to exit."""
    try:
        parts = shlex.split(raw)
    except ValueError:
        parts = raw.split()
    cmd = parts[0].lower()
    args = parts[1:]

    if cmd in ("/exit", "/quit"):
        return False

    if cmd == "/help":
        print_help()
        return True

    if cmd == "/code":
        session.mode = "code"
        console.print(
            f"[green]Switched to CODE mode[/green] (workspace: {session.workspace})"
        )
        return True

    if cmd == "/chat":
        session.mode = "chat"
        console.print("[green]Switched to REGULAR CHAT mode[/green] (workspace tools disabled)")
        return True

    if cmd == "/think":
        if not args or args[0].lower() not in VALID_EFFORTS:
            console.print(
                f"Current reasoning effort: [yellow]{session.cfg.reasoning_effort}[/yellow]. "
                f"Usage: /think <{'|'.join(VALID_EFFORTS)}>"
            )
            return True
        effort: EffortType = args[0].lower()  # type: ignore[assignment]
        session.cfg.reasoning_effort = effort
        save_config(session.cfg)
        console.print(f"[green]Reasoning effort set to '{effort}'.[/green]")
        return True

    if cmd == "/show-think":
        if args and args[0].lower() in ("on", "true"):
            session.cfg.show_thinking = True
        elif args and args[0].lower() in ("off", "false"):
            session.cfg.show_thinking = False
        else:
            session.cfg.show_thinking = not session.cfg.show_thinking
        save_config(session.cfg)
        state = "shown" if session.cfg.show_thinking else "hidden"
        console.print(f"[green]Live thinking stream is now {state}.[/green]")
        return True

    if cmd == "/system":
        rest = raw[len("/system") :].strip()
        if not rest:
            curr = session.cfg.chat_system_prompt or "(empty)"
            console.print(f"Chat system prompt: {curr}")
        elif rest.lower() == "clear":
            session.cfg.chat_system_prompt = ""
            save_config(session.cfg)
            console.print("[green]Cleared Chat system prompt.[/green]")
        else:
            session.cfg.chat_system_prompt = rest
            save_config(session.cfg)
            console.print("[green]Updated Chat system prompt.[/green]")
        return True

    if cmd == "/auto-edits":
        if args and args[0].lower() in ("on", "true"):
            session.tools.auto_approve_edits = True
        elif args and args[0].lower() in ("off", "false"):
            session.tools.auto_approve_edits = False
        else:
            session.tools.auto_approve_edits = not session.tools.auto_approve_edits
        console.print(
            f"[yellow]Auto-approve edits: {session.tools.auto_approve_edits}[/yellow]"
        )
        return True

    if cmd == "/auto-cmd":
        if args and args[0].lower() in ("on", "true"):
            session.tools.auto_approve_commands = True
        elif args and args[0].lower() in ("off", "false"):
            session.tools.auto_approve_commands = False
        else:
            session.tools.auto_approve_commands = not session.tools.auto_approve_commands
        console.print(
            f"[yellow]Auto-approve commands: {session.tools.auto_approve_commands}[/yellow]"
        )
        return True

    if cmd == "/cd":
        target = raw[len("/cd") :].strip()
        if not target:
            console.print(f"Workspace root: {session.workspace}")
            return True
        try:
            new_root = session.set_workspace(target)
            console.print(f"[green]Workspace changed to {new_root}[/green]")
        except ValueError as exc:
            console.print(f"[red]{exc}[/red]")
        return True

    if cmd == "/connect":
        if not args:
            console.print("Usage: /connect <tailscale_url> [api_key]")
            return True
        session.cfg.server_url = normalize_server_url(args[0])
        if len(args) > 1:
            session.cfg.api_key = args[1]
        save_config(session.cfg)
        console.print(f"Server URL saved: {session.cfg.normalized_url()}")
        console.print(f"Status: {_print_health_check(session.cfg)}")
        return True

    if cmd == "/status":
        console.print(f"Config file: {get_config_path()}")
        console.print(f"Server URL:  {session.cfg.normalized_url() or '(unset)'}")
        console.print(f"Mode:        {session.mode}")
        console.print(f"Workspace:   {session.workspace}")
        console.print(f"Think:       {session.cfg.reasoning_effort} (show={session.cfg.show_thinking})")
        console.print(f"Health:      {_print_health_check(session.cfg)}")
        return True

    if cmd == "/clear":
        session.clear_history()
        console.print(f"[green]Cleared {session.mode} conversation history.[/green]")
        return True

    if cmd == "/save":
        out_name = args[0] if args else f"qwen-{session.mode}-transcript.md"
        out_path = Path(out_name).expanduser()
        out_path.write_text(session.export_markdown(), encoding="utf-8")
        console.print(f"[green]Saved transcript to {out_path.resolve()}[/green]")
        return True

    console.print(f"[red]Unknown command '{cmd}'. Type /help for commands.[/red]")
    return True


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="qwen",
        description="Claude-Code-style agent and chat CLI for Qwen4-35B-A3B over Tailscale",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "-c",
        "--chat",
        action="store_true",
        help="Start in regular chat mode (no workspace tools)",
    )
    mode_group.add_argument(
        "--code",
        action="store_true",
        help="Start in local workspace code-agent mode",
    )
    parser.add_argument(
        "-p",
        "--prompt",
        type=str,
        default="",
        help="Run a single non-interactive prompt and exit",
    )
    parser.add_argument(
        "-C",
        "--dir",
        type=str,
        default=".",
        help="Workspace directory for Code mode (default: current directory)",
    )
    parser.add_argument(
        "--think",
        choices=VALID_EFFORTS,
        default=None,
        help="Override reasoning effort (off, low, high, xhigh)",
    )
    parser.add_argument(
        "--url",
        type=str,
        default="",
        help="Override Tailscale server URL for this run",
    )
    parser.add_argument(
        "--setup",
        action="store_true",
        help="Run interactive Tailscale server setup wizard",
    )
    parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Auto-approve file edits and shell commands in this session",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if sys.platform == "win32":
        # Ensure UTF-8 output and ANSI sequences work smoothly in Windows Terminal / PowerShell
        os.system("")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    args = parse_args(argv)
    cfg = load_config()

    if args.url:
        cfg.server_url = normalize_server_url(args.url)
    if args.think:
        cfg.reasoning_effort = args.think  # type: ignore[assignment]

    if args.setup:
        run_setup_wizard(cfg)
        if not args.prompt:
            return 0

    if not cfg.normalized_url():
        if sys.stdin.isatty() and not args.prompt:
            console.print("[yellow]No server URL configured yet. Starting first-time setup...[/yellow]")
            run_setup_wizard(cfg)
        else:
            console.print(
                "[red]Error: Server URL not configured. Run 'qwen --setup' or pass '--url'.[/red]"
            )
            return 1

    mode: ModeType = "chat" if args.chat else ("code" if args.code else cfg.default_mode)
    session = AgentSession(
        cfg,
        workspace=args.dir,
        mode=mode,
        non_interactive_yes=args.yes,
    )

    stdin_piped = ""
    if not sys.stdin.isatty():
        stdin_piped = sys.stdin.read().strip()

    if args.prompt or stdin_piped:
        full_prompt = args.prompt
        if stdin_piped:
            full_prompt = f"{args.prompt}\n\n{stdin_piped}".strip() if args.prompt else stdin_piped
        try:
            session.run_turn(full_prompt)
            return 0
        except Exception as exc:  # noqa: BLE001
            console.print(f"[red]Error: {exc}[/red]")
            return 1

    health_msg = _print_health_check(cfg)
    print_banner(cfg, session.mode, session.workspace, health_msg=health_msg)
    prompt_sess = create_prompt_session()

    while True:
        try:
            badge = "code" if session.mode == "code" else "chat"
            user_text = prompt_sess.prompt(f"[{badge}] > ").strip()
        except KeyboardInterrupt:
            continue
        except EOFError:
            console.print("\nBye.")
            return 0

        if not user_text:
            continue

        if user_text.startswith("/"):
            should_continue = handle_slash_command(user_text, session)
            if not should_continue:
                console.print("Bye.")
                return 0
            continue

        try:
            session.run_turn(user_text)
        except Exception as exc:  # noqa: BLE001
            console.print(f"\n[red]Request failed: {exc}[/red]")
