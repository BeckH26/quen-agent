"""Agent and chat session orchestrator for qwen-cli."""

from __future__ import annotations

import platform
from pathlib import Path
from typing import Any

from .client import AssistantResult, LlamaClient
from .config import AppConfig, ModeType
from .tools import TOOL_DEFINITIONS, WorkspaceTools
from .ui import (
    StreamPrinter,
    console,
    print_tool_call,
    print_tool_result,
    prompt_approval,
)

MAX_TOOL_ROUNDS = 24


def build_code_system_prompt(workspace: Path) -> str:
    os_name = platform.system()
    shell_name = "PowerShell" if os_name == "Windows" else "bash"
    return (
        "You are a fast, pragmatic terminal coding agent running on the user's local device.\n"
        f"Device OS: {os_name} | Shell: {shell_name} | Workspace root: {workspace}\n\n"
        "Guidelines:\n"
        "- Inspect relevant files with list_dir, search_files, glob_files, or read_file before editing.\n"
        "- Prefer surgical edit_file changes over full file rewrites when modifying existing files.\n"
        "- Use run_command to run tests, linters, builds, or git commands when verification is helpful.\n"
        "- Be concise and accurate; report only file paths, symbols, and outputs you directly observed."
    )


class AgentSession:
    """Maintains separate conversation histories for Code mode and Regular Chat mode."""

    def __init__(
        self,
        cfg: AppConfig,
        workspace: str | Path = ".",
        *,
        mode: ModeType | None = None,
        non_interactive_yes: bool = False,
    ) -> None:
        self.cfg = cfg
        self.client = LlamaClient(cfg)
        self.mode: ModeType = mode or cfg.default_mode
        self.workspace = Path(workspace).resolve()
        self.tools = WorkspaceTools(
            self.workspace,
            approval_cb=prompt_approval,
            auto_approve_edits=cfg.auto_approve_edits or non_interactive_yes,
            auto_approve_commands=cfg.auto_approve_commands or non_interactive_yes,
        )
        self.code_history: list[dict[str, Any]] = []
        self.chat_history: list[dict[str, Any]] = []

    def current_history(self) -> list[dict[str, Any]]:
        return self.code_history if self.mode == "code" else self.chat_history

    def clear_history(self) -> None:
        if self.mode == "code":
            self.code_history.clear()
        else:
            self.chat_history.clear()

    def set_workspace(self, new_dir: str | Path) -> Path:
        resolved = Path(new_dir).expanduser().resolve()
        if not resolved.exists() or not resolved.is_dir():
            raise ValueError(f"Directory does not exist: {resolved}")
        self.workspace = resolved
        self.tools = WorkspaceTools(
            resolved,
            approval_cb=prompt_approval,
            auto_approve_edits=self.tools.auto_approve_edits,
            auto_approve_commands=self.tools.auto_approve_commands,
        )
        return resolved

    def _build_request_messages(self) -> list[dict[str, Any]]:
        msgs: list[dict[str, Any]] = []
        if self.mode == "code":
            msgs.append(
                {"role": "system", "content": build_code_system_prompt(self.workspace)}
            )
            msgs.extend(self.code_history)
        else:
            if self.cfg.chat_system_prompt.strip():
                msgs.append(
                    {"role": "system", "content": self.cfg.chat_system_prompt.strip()}
                )
            msgs.extend(self.chat_history)
        return msgs

    def run_turn(self, user_input: str) -> AssistantResult | None:
        history = self.current_history()
        history.append({"role": "user", "content": user_input})

        tools_schema = TOOL_DEFINITIONS if self.mode == "code" else None
        last_result: AssistantResult | None = None

        for _round in range(MAX_TOOL_ROUNDS):
            printer = StreamPrinter(show_thinking=self.cfg.show_thinking)
            printer.start()
            try:
                result = self.client.stream_chat(
                    self._build_request_messages(),
                    tools=tools_schema,
                    reasoning_effort=self.cfg.reasoning_effort,
                    on_reasoning=printer.on_reasoning,
                    on_content=printer.on_content,
                )
            except KeyboardInterrupt:
                console.print("\n[yellow]Generation aborted by user (Ctrl+C).[/yellow]")
                return last_result

            printer.finish(
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                tps=result.tokens_per_second,
            )
            last_result = result

            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": result.content,
            }
            if result.reasoning:
                assistant_msg["reasoning_content"] = result.reasoning
            if result.tool_calls:
                assistant_msg["tool_calls"] = [tc.to_openai_dict() for tc in result.tool_calls]
            history.append(assistant_msg)

            if not result.tool_calls or self.mode != "code":
                return result

            for tc in result.tool_calls:
                print_tool_call(tc.name, tc.arguments)
                output = self.tools.execute(tc.name, tc.arguments)
                print_tool_result(tc.name, output)
                history.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": output,
                    }
                )

        console.print(
            f"[yellow]Reached max tool rounds ({MAX_TOOL_ROUNDS}) for this turn.[/yellow]"
        )
        return last_result

    def export_markdown(self) -> str:
        history = self.current_history()
        lines = [f"# Qwen4 Session ({self.mode} mode)", ""]
        for msg in history:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            if role == "user":
                lines.append(f"## User\n\n{content}\n")
            elif role == "assistant":
                lines.append("## Assistant\n")
                if msg.get("reasoning_content"):
                    lines.append(f"<details><summary>Thinking</summary>\n\n{msg['reasoning_content']}\n\n</details>\n")
                if content:
                    lines.append(f"{content}\n")
                if msg.get("tool_calls"):
                    for tc in msg["tool_calls"]:
                        fn = tc.get("function", {})
                        lines.append(f"- Tool call: `{fn.get('name')}` `{fn.get('arguments')}`")
                    lines.append("")
            elif role == "tool":
                lines.append(f"### Tool Output (`{msg.get('tool_call_id', '')}`)\n\n```\n{content}\n```\n")
        return "\n".join(lines)
