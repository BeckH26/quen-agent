"""Local workspace tools (Claude-Code-style file & command operations) for qwen-cli."""

from __future__ import annotations

import difflib
import fnmatch
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "dist",
        "build",
        "target",
    }
)

MAX_READ_CHARS = 32000
MAX_READ_LINES = 400
MAX_CMD_OUTPUT_CHARS = 16000


@dataclass
class ApprovalRequest:
    kind: str  # "edit" | "write" | "delete" | "command"
    title: str
    detail: str
    diff: str = ""


@dataclass
class ApprovalDecision:
    approved: bool
    always: bool = False
    reason: str = ""


ApprovalCallback = Callable[[ApprovalRequest], ApprovalDecision]


def _default_approve(_req: ApprovalRequest) -> ApprovalDecision:
    return ApprovalDecision(approved=True)


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List files and directories under a path inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative directory path (default '.').",
                    },
                    "depth": {
                        "type": "integer",
                        "description": "Max directory depth to traverse (1-4, default 2).",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file with line numbers. Use start_line and end_line for large files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to read."},
                    "start_line": {
                        "type": "integer",
                        "description": "1-based start line (default 1).",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "1-based inclusive end line (default start_line + 249).",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "glob_files",
            "description": "Find files matching a glob pattern (e.g. '**/*.py', 'src/*.ts').",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Glob pattern to match."},
                    "path": {"type": "string", "description": "Base directory (default '.')."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Search text files for a regex or literal pattern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex pattern to search for."},
                    "path": {"type": "string", "description": "Directory or file to search (default '.')."},
                    "glob": {"type": "string", "description": "Optional filename filter (e.g. '*.py')."},
                    "case_sensitive": {
                        "type": "boolean",
                        "description": "Case-sensitive search (default false).",
                    },
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Edit an existing file by replacing old_text with new_text. Requires unique match unless replace_all=true.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to modify."},
                    "old_text": {"type": "string", "description": "Exact existing text to replace."},
                    "new_text": {"type": "string", "description": "Replacement text."},
                    "replace_all": {
                        "type": "boolean",
                        "description": "Replace all occurrences (default false).",
                    },
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create a new file or overwrite an existing file when overwrite=true.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to write."},
                    "content": {"type": "string", "description": "Full file content."},
                    "overwrite": {
                        "type": "boolean",
                        "description": "Allow overwriting an existing file (default false).",
                    },
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_file",
            "description": "Delete a file inside the workspace (requires confirmation).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to delete."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command in the local workspace (requires confirmation).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute."},
                    "cwd": {
                        "type": "string",
                        "description": "Working directory inside workspace (default '.').",
                    },
                    "timeout": {
                        "type": "integer",
                        "description": "Timeout in seconds (default 60, max 300).",
                    },
                },
                "required": ["command"],
            },
        },
    },
]


def make_unified_diff(old_text: str, new_text: str, rel_path: str) -> str:
    old_lines = old_text.splitlines(keepends=True)
    new_lines = new_text.splitlines(keepends=True)
    diff = difflib.unified_diff(
        old_lines,
        new_lines,
        fromfile=f"a/{rel_path}",
        tofile=f"b/{rel_path}",
        n=3,
    )
    return "".join(diff)


class WorkspaceTools:
    """Executes local workspace tools anchored to a root directory."""

    def __init__(
        self,
        root_dir: str | Path,
        *,
        approval_cb: ApprovalCallback | None = None,
        auto_approve_edits: bool = False,
        auto_approve_commands: bool = False,
    ) -> None:
        self.root = Path(root_dir).resolve()
        self.approval_cb = approval_cb or _default_approve
        self.auto_approve_edits = auto_approve_edits
        self.auto_approve_commands = auto_approve_commands

    def resolve_path(self, raw_path: str) -> Path:
        candidate = Path(raw_path).expanduser()
        if not candidate.is_absolute():
            candidate = self.root / candidate
        resolved = candidate.resolve()
        try:
            resolved.relative_to(self.root)
        except ValueError as exc:
            raise ValueError(
                f"Path '{raw_path}' resolves outside workspace root '{self.root}'."
            ) from exc
        return resolved

    def rel_display(self, target: Path) -> str:
        try:
            return target.relative_to(self.root).as_posix() or "."
        except ValueError:
            return str(target)

    def execute(self, name: str, arguments: dict[str, Any]) -> str:
        if "_raw" in arguments and len(arguments) == 1:
            return f"Error: invalid JSON tool arguments for {name}: {arguments['_raw']}"
        try:
            if name == "list_dir":
                return self.list_dir(
                    path=str(arguments.get("path", ".")),
                    depth=int(arguments.get("depth", 2)),
                )
            if name == "read_file":
                return self.read_file(
                    path=str(arguments["path"]),
                    start_line=int(arguments.get("start_line", 1)),
                    end_line=(
                        int(arguments["end_line"])
                        if arguments.get("end_line") is not None
                        else None
                    ),
                )
            if name == "glob_files":
                return self.glob_files(
                    pattern=str(arguments["pattern"]),
                    path=str(arguments.get("path", ".")),
                )
            if name == "search_files":
                return self.search_files(
                    pattern=str(arguments["pattern"]),
                    path=str(arguments.get("path", ".")),
                    glob=arguments.get("glob"),
                    case_sensitive=bool(arguments.get("case_sensitive", False)),
                )
            if name == "edit_file":
                return self.edit_file(
                    path=str(arguments["path"]),
                    old_text=str(arguments["old_text"]),
                    new_text=str(arguments["new_text"]),
                    replace_all=bool(arguments.get("replace_all", False)),
                )
            if name == "write_file":
                return self.write_file(
                    path=str(arguments["path"]),
                    content=str(arguments["content"]),
                    overwrite=bool(arguments.get("overwrite", False)),
                )
            if name == "delete_file":
                return self.delete_file(path=str(arguments["path"]))
            if name == "run_command":
                return self.run_command(
                    command=str(arguments["command"]),
                    cwd=str(arguments.get("cwd", ".")),
                    timeout=int(arguments.get("timeout", 60)),
                )
            return f"Error: unknown tool '{name}'."
        except KeyError as exc:
            return f"Error: missing required parameter {exc} for tool '{name}'."
        except Exception as exc:  # noqa: BLE001
            return f"Error executing {name}: {exc}"

    def list_dir(self, path: str = ".", depth: int = 2) -> str:
        target = self.resolve_path(path)
        if not target.exists():
            return f"Error: directory '{path}' does not exist."
        if not target.is_dir():
            return f"Error: '{path}' is not a directory."

        depth = max(1, min(depth, 4))
        lines: list[str] = [f"{self.rel_display(target)}/"]
        max_entries = 200

        def walk(curr: Path, curr_depth: int, prefix: str) -> None:
            if len(lines) >= max_entries:
                return
            try:
                entries = sorted(
                    curr.iterdir(),
                    key=lambda p: (not p.is_dir(), p.name.lower()),
                )
            except OSError as exc:
                lines.append(f"{prefix}[unreadable: {exc}]")
                return

            visible = [e for e in entries if e.name not in IGNORED_DIRS]
            for entry in visible:
                if len(lines) >= max_entries:
                    lines.append(f"{prefix}... (truncated at {max_entries} entries)")
                    return
                if entry.is_dir():
                    lines.append(f"{prefix}{entry.name}/")
                    if curr_depth < depth:
                        walk(entry, curr_depth + 1, prefix + "  ")
                else:
                    size = entry.stat().st_size
                    lines.append(f"{prefix}{entry.name} ({size} B)")

        walk(target, 1, "  ")
        return "\n".join(lines)

    def read_file(
        self,
        path: str,
        start_line: int = 1,
        end_line: int | None = None,
    ) -> str:
        target = self.resolve_path(path)
        if not target.exists():
            return f"Error: file '{path}' does not exist."
        if target.is_dir():
            return f"Error: '{path}' is a directory; use list_dir instead."

        raw_bytes = target.read_bytes()
        if b"\x00" in raw_bytes[:8192]:
            return f"Error: '{path}' appears to be a binary file ({len(raw_bytes)} bytes)."

        text = raw_bytes.decode("utf-8", errors="replace")
        all_lines = text.splitlines()
        total = len(all_lines)
        if total == 0:
            return f"{self.rel_display(target)} (empty file)"

        start = max(1, start_line)
        if end_line is None:
            end = min(total, start + 249)
        else:
            end = min(total, max(start, end_line))
        if end - start + 1 > MAX_READ_LINES:
            end = start + MAX_READ_LINES - 1

        if start > total:
            return f"Error: start_line {start} exceeds file length ({total} lines)."

        out_lines = [
            f"{idx}: {all_lines[idx - 1]}"
            for idx in range(start, end + 1)
        ]
        header = f"File: {self.rel_display(target)} (lines {start}-{end} of {total})"
        body = "\n".join(out_lines)
        if len(body) > MAX_READ_CHARS:
            body = body[:MAX_READ_CHARS] + "\n... (output truncated)"
        return f"{header}\n{body}"

    def glob_files(self, pattern: str, path: str = ".") -> str:
        base = self.resolve_path(path)
        if not base.exists() or not base.is_dir():
            return f"Error: directory '{path}' does not exist."

        matches: list[str] = []
        max_matches = 200
        norm_pat = pattern.replace("\\", "/")

        for root_str, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
            root_path = Path(root_str)
            for fname in sorted(filenames):
                rel = (root_path / fname).relative_to(base).as_posix()
                if fnmatch.fnmatch(rel, norm_pat) or fnmatch.fnmatch(fname, norm_pat):
                    matches.append(self.rel_display(root_path / fname))
                    if len(matches) >= max_matches:
                        matches.append(f"... (truncated at {max_matches} matches)")
                        return "\n".join(matches)

        if not matches:
            return f"No files matched '{pattern}' under '{self.rel_display(base)}'."
        return "\n".join(matches)

    def search_files(
        self,
        pattern: str,
        path: str = ".",
        glob: str | None = None,
        case_sensitive: bool = False,
    ) -> str:
        target = self.resolve_path(path)
        if not target.exists():
            return f"Error: path '{path}' does not exist."

        flags = 0 if case_sensitive else re.IGNORECASE
        try:
            compiled = re.compile(pattern, flags)
        except re.error as exc:
            return f"Error: invalid regex '{pattern}': {exc}"

        results: list[str] = []
        max_hits = 100

        def scan_file(fpath: Path) -> None:
            if len(results) >= max_hits:
                return
            if glob and not fnmatch.fnmatch(fpath.name, glob):
                return
            try:
                if fpath.stat().st_size > 2_000_000:
                    return
                raw = fpath.read_bytes()
            except OSError:
                return
            if b"\x00" in raw[:4096]:
                return
            text = raw.decode("utf-8", errors="replace")
            rel = self.rel_display(fpath)
            for lineno, line in enumerate(text.splitlines(), start=1):
                if compiled.search(line):
                    snippet = line if len(line) <= 220 else line[:220] + "..."
                    results.append(f"{rel}:{lineno}: {snippet}")
                    if len(results) >= max_hits:
                        return

        if target.is_file():
            scan_file(target)
        else:
            for root_str, dirnames, filenames in os.walk(target):
                dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
                root_path = Path(root_str)
                for fname in sorted(filenames):
                    scan_file(root_path / fname)
                    if len(results) >= max_hits:
                        break
                if len(results) >= max_hits:
                    break

        if not results:
            return f"No matches for '{pattern}'."
        if len(results) >= max_hits:
            results.append(f"... (truncated at {max_hits} matches)")
        return "\n".join(results)

    def _ask_approval(self, req: ApprovalRequest) -> ApprovalDecision:
        if req.kind in ("edit", "write") and self.auto_approve_edits:
            return ApprovalDecision(approved=True)
        if req.kind == "command" and self.auto_approve_commands:
            return ApprovalDecision(approved=True)

        decision = self.approval_cb(req)
        if decision.approved and decision.always:
            if req.kind in ("edit", "write"):
                self.auto_approve_edits = True
            elif req.kind == "command":
                self.auto_approve_commands = True
        return decision

    def edit_file(
        self,
        path: str,
        old_text: str,
        new_text: str,
        replace_all: bool = False,
    ) -> str:
        target = self.resolve_path(path)
        if not target.exists():
            return f"Error: file '{path}' does not exist."
        if target.is_dir():
            return f"Error: '{path}' is a directory."
        if old_text == "":
            return "Error: old_text must not be empty."

        original = target.read_text(encoding="utf-8", errors="replace")
        count = original.count(old_text)
        if count == 0:
            return (
                f"Error: old_text was not found in '{self.rel_display(target)}'. "
                "Read the file first to verify exact whitespace and content."
            )
        if count > 1 and not replace_all:
            return (
                f"Error: old_text matched {count} times in '{self.rel_display(target)}'. "
                "Provide more surrounding context or pass replace_all=true."
            )

        updated = (
            original.replace(old_text, new_text)
            if replace_all
            else original.replace(old_text, new_text, 1)
        )
        rel = self.rel_display(target)
        diff = make_unified_diff(original, updated, rel)
        if not diff:
            return f"No changes needed in '{rel}'."

        decision = self._ask_approval(
            ApprovalRequest(
                kind="edit",
                title=f"Edit {rel}",
                detail=f"Replace {count if replace_all else 1} occurrence(s) in {rel}",
                diff=diff,
            )
        )
        if not decision.approved:
            reason = f" Reason: {decision.reason}" if decision.reason else ""
            return f"User declined edit to '{rel}'.{reason}"

        target.write_text(updated, encoding="utf-8")
        return f"Updated '{rel}' ({count if replace_all else 1} replacement(s))."

    def write_file(self, path: str, content: str, overwrite: bool = False) -> str:
        target = self.resolve_path(path)
        rel = self.rel_display(target)
        existed = target.exists()
        if existed and target.is_dir():
            return f"Error: '{rel}' is a directory."
        if existed and not overwrite:
            return (
                f"Error: '{rel}' already exists. Use edit_file or set overwrite=true."
            )

        old_content = target.read_text(encoding="utf-8", errors="replace") if existed else ""
        diff = make_unified_diff(old_content, content, rel)

        decision = self._ask_approval(
            ApprovalRequest(
                kind="write",
                title=f"{'Overwrite' if existed else 'Create'} {rel}",
                detail=f"Write {len(content.splitlines())} lines ({len(content)} chars) to {rel}",
                diff=diff,
            )
        )
        if not decision.approved:
            reason = f" Reason: {decision.reason}" if decision.reason else ""
            return f"User declined writing '{rel}'.{reason}"

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Wrote '{rel}' ({len(content.splitlines())} lines)."

    def delete_file(self, path: str) -> str:
        target = self.resolve_path(path)
        rel = self.rel_display(target)
        if not target.exists():
            return f"Error: '{rel}' does not exist."
        if target.is_dir():
            return f"Error: '{rel}' is a directory; delete_file only removes files."

        decision = self._ask_approval(
            ApprovalRequest(
                kind="delete",
                title=f"Delete {rel}",
                detail=f"Permanently delete file '{rel}' ({target.stat().st_size} bytes)",
            )
        )
        if not decision.approved:
            reason = f" Reason: {decision.reason}" if decision.reason else ""
            return f"User declined deleting '{rel}'.{reason}"

        target.unlink()
        return f"Deleted '{rel}'."

    def run_command(self, command: str, cwd: str = ".", timeout: int = 60) -> str:
        workdir = self.resolve_path(cwd)
        if not workdir.exists() or not workdir.is_dir():
            return f"Error: cwd '{cwd}' is not a valid directory."
        timeout = max(1, min(timeout, 300))
        rel_cwd = self.rel_display(workdir)

        decision = self._ask_approval(
            ApprovalRequest(
                kind="command",
                title=f"Run command in {rel_cwd}",
                detail=command,
            )
        )
        if not decision.approved:
            reason = f" Reason: {decision.reason}" if decision.reason else ""
            return f"User declined command '{command}'.{reason}"

        if sys.platform == "win32":
            shell_cmd = ["powershell.exe", "-NoProfile", "-Command", command]
        else:
            bash = shutil.which("bash") or "/bin/sh"
            shell_cmd = [bash, "-lc", command]

        try:
            proc = subprocess.run(
                shell_cmd,
                cwd=str(workdir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return f"Error: command timed out after {timeout}s."

        out = proc.stdout.strip()
        err = proc.stderr.strip()
        combined = []
        combined.append(f"Exit code: {proc.returncode}")
        if out:
            if len(out) > MAX_CMD_OUTPUT_CHARS:
                out = out[:MAX_CMD_OUTPUT_CHARS] + "\n... (stdout truncated)"
            combined.append(f"STDOUT:\n{out}")
        if err:
            if len(err) > MAX_CMD_OUTPUT_CHARS:
                err = err[:MAX_CMD_OUTPUT_CHARS] + "\n... (stderr truncated)"
            combined.append(f"STDERR:\n{err}")
        if not out and not err:
            combined.append("(no output)")
        return "\n".join(combined)
