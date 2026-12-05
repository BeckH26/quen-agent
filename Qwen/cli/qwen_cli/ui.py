"""Terminal UI helpers for qwen-cli."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Iterable

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import WordCompleter
from prompt_toolkit.history import FileHistory
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.text import Text

from .config import AppConfig, get_config_path
from .tools import ApprovalDecision, ApprovalRequest

SLASH_COMMANDS = [
    "/help",
    "/code",
    "/chat",
    "/think",
    "/show-think",
    "/system",
    "/auto-edits",
    "/auto-cmd",
    "/cd",
    "/connect",
    "/status",
    "/clear",
    "/save",
    "/exit",
    "/quit",
]

console = Console()


def print_banner(cfg: AppConfig, mode: str, workspace: Path, health_msg: str | None = None) -> None:
    mode_tag = "CODE AGENT (local workspace tools)" if mode == "code" else "REGULAR CHAT (no workspace tools)"
    url_display = cfg.normalized_url() or "(not configured - run /connect <url>)"
    lines = [
        f"[bold cyan]Qwen4-35B-A3B Uncensored CLI[/bold cyan]  [dim]|[/dim]  Mode: [bold green]{mode_tag}[/bold green]",
        f"Server: [white]{url_display}[/white]  [dim]|[/dim]  Think: [yellow]{cfg.reasoning_effort}[/yellow]",
    ]
    if mode == "code":
        lines.append(f"Workspace: [white]{workspace}[/white]")
    if health_msg:
        lines.append(f"Status: {health_msg}")
    lines.append("[dim]Commands: /code  /chat  /think <off|low|high|xhigh>  /help  /exit[/dim]")
    console.print(Panel("\n".join(lines), border_style="cyan", padding=(0, 1)))


def print_help() -> None:
    help_text = """
[bold]Mode & Reasoning[/bold]
  /code                       Switch to Claude-Code-style local workspace agent
  /chat                       Switch to regular conversational chat (no tools)
  /think <off|low|high|xhigh> Set Qwen4 reasoning effort (off is fastest; low is default)
  /show-think                 Toggle showing/hiding live thinking tokens
  /system [text|clear]        View, set, or clear custom system prompt for Chat mode

[bold]Workspace & Approvals[/bold]
  /cd <path>                  Change workspace root directory for Code mode
  /auto-edits [on|off]        Toggle auto-approving file edits for this session
  /auto-cmd [on|off]          Toggle auto-approving shell commands for this session

[bold]Server & Session[/bold]
  /connect <url> [api_key]    Set & save Tailscale server URL (e.g. https://box.ts.net)
  /status                     Check server /health and show current settings
  /clear                      Clear current mode's message history
  /save [path]                Save current conversation to a Markdown file
  /exit, /quit                Exit CLI
""".strip()
    console.print(Panel(help_text, title="Commands", border_style="blue"))


def create_prompt_session() -> PromptSession[str]:
    history_path = get_config_path().parent / "history.txt"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    completer = WordCompleter(SLASH_COMMANDS, ignore_case=True, sentence=True)
    return PromptSession(
        history=FileHistory(str(history_path)),
        completer=completer,
        complete_while_typing=False,
    )


def prompt_approval(req: ApprovalRequest) -> ApprovalDecision:
    console.print()
    title_color = {
        "edit": "yellow",
        "write": "yellow",
        "delete": "red",
        "command": "magenta",
    }.get(req.kind, "yellow")

    console.print(Panel(req.detail, title=req.title, border_style=title_color, padding=(0, 1)))
    if req.diff:
        diff_lines = req.diff.splitlines()
        shown_diff = "\n".join(diff_lines[:120])
        if len(diff_lines) > 120:
            shown_diff += f"\n... ({len(diff_lines) - 120} more diff lines omitted)"
        console.print(Syntax(shown_diff, "diff", theme="monokai", line_numbers=False))

    if req.kind == "delete":
        prompt_str = "Approve delete? [y]es / [n]o (or 'n <reason>'): "
    elif req.kind == "command":
        prompt_str = "Run command? [y]es / [a]lways commands / [n]o (or 'n <reason>'): "
    else:
        prompt_str = "Apply file change? [y]es / [a]lways edits / [n]o (or 'n <reason>'): "

    while True:
        try:
            ans = input(prompt_str).strip()
        except (EOFError, KeyboardInterrupt):
            return ApprovalDecision(approved=False, reason="cancelled by user")
        low = ans.lower()
        if low in ("y", "yes"):
            return ApprovalDecision(approved=True)
        if low in ("a", "always") and req.kind != "delete":
            return ApprovalDecision(approved=True, always=True)
        if low in ("n", "no", ""):
            return ApprovalDecision(approved=False, reason="declined by user")
        if low.startswith("n "):
            return ApprovalDecision(approved=False, reason=ans[2:].strip())
        console.print("[dim]Enter y, a, n, or 'n <reason>'.[/dim]")


class StreamPrinter:
    """Streams thinking and answer tokens cleanly to the terminal."""

    def __init__(self, *, show_thinking: bool = True) -> None:
        self.show_thinking = show_thinking
        self._started_thinking = False
        self._started_content = False
        self._thinking_chars = 0
        self._start_ts = time.perf_counter()

    def start(self) -> None:
        self._start_ts = time.perf_counter()
        sys.stdout.write("\n")
        sys.stdout.flush()

    def on_reasoning(self, chunk: str) -> None:
        self._thinking_chars += len(chunk)
        if not self.show_thinking:
            if not self._started_thinking:
                self._started_thinking = True
                console.print("[dim italic]Thinking...[/dim italic]", end="")
            return
        if not self._started_thinking:
            self._started_thinking = True
            console.print("[dim italic]── Thinking ──[/dim italic]")
        # Dim ANSI text for thinking stream
        sys.stdout.write(f"\x1b[2m{chunk}\x1b[0m")
        sys.stdout.flush()

    def on_content(self, chunk: str) -> None:
        if not self._started_content:
            self._started_content = True
            if self._started_thinking:
                if self.show_thinking:
                    sys.stdout.write("\n")
                    console.print("[dim italic]── Response ──[/dim italic]")
                else:
                    sys.stdout.write(f" ({self._thinking_chars} chars)\n")
        sys.stdout.write(chunk)
        sys.stdout.flush()

    def finish(
        self,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        tps: float | None = None,
    ) -> None:
        elapsed = time.perf_counter() - self._start_ts
        if self._started_thinking and not self._started_content and not self.show_thinking:
            sys.stdout.write(f" ({self._thinking_chars} chars)")
        sys.stdout.write("\n")
        sys.stdout.flush()

        parts: list[str] = [f"{elapsed:.1f}s"]
        if tps is not None:
            parts.append(f"{tps:.1f} tok/s")
        if prompt_tokens or completion_tokens:
            parts.append(f"{prompt_tokens} in / {completion_tokens} out")
        console.print(Text("  [" + " · ".join(parts) + "]", style="dim"))


def format_tool_summary(name: str, args: dict[str, object]) -> str:
    shown = []
    for k, v in args.items():
        sv = repr(v)
        if len(sv) > 60:
            sv = sv[:57] + "..."
        shown.append(f"{k}={sv}")
    return f"{name}({', '.join(shown)})"


def print_tool_call(name: str, args: dict[str, object]) -> None:
    console.print(f"\n[bold blue]→ Tool:[/bold blue] [cyan]{format_tool_summary(name, args)}[/cyan]")


def print_tool_result(name: str, output: str) -> None:
    lines = output.splitlines()
    preview = "\n".join(lines[:8])
    if len(lines) > 8:
        preview += f"\n... ({len(lines) - 8} more lines)"
    style = "red" if output.startswith("Error") or output.startswith("User declined") else "dim"
    console.print(Panel(preview, title=f"Result: {name}", border_style=style, padding=(0, 1)))
