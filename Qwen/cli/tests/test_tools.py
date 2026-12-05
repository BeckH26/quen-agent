"""Unit tests for local workspace tools and approval/path guardrails."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_cli.tools import ApprovalDecision, ApprovalRequest, WorkspaceTools  # noqa: E402


def test_read_list_glob_search(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("alpha = 1\nbeta = 2\n", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("secret", encoding="utf-8")

    tools = WorkspaceTools(tmp_path)

    listing = tools.list_dir()
    assert "src/" in listing
    assert ".git" not in listing

    read_out = tools.read_file("src/main.py", start_line=1, end_line=2)
    assert "1: alpha = 1" in read_out
    assert "2: beta = 2" in read_out

    glob_out = tools.glob_files("**/*.py")
    assert "src/main.py" in glob_out
    assert ".git" not in glob_out

    search_out = tools.search_files("beta")
    assert "src/main.py:2: beta = 2" in search_out


def test_path_escape_blocked(tmp_path: Path) -> None:
    tools = WorkspaceTools(tmp_path)
    with pytest.raises(ValueError):
        tools.resolve_path("../outside.txt")


def test_edit_and_write_respect_approval(tmp_path: Path) -> None:
    target = tmp_path / "app.py"
    target.write_text("x = 1\ny = 2\n", encoding="utf-8")

    seen: list[ApprovalRequest] = []

    def deny_cb(req: ApprovalRequest) -> ApprovalDecision:
        seen.append(req)
        return ApprovalDecision(approved=False, reason="keep x as 1")

    tools = WorkspaceTools(tmp_path, approval_cb=deny_cb)
    msg = tools.edit_file("app.py", "x = 1", "x = 99")
    assert "User declined edit" in msg
    assert "keep x as 1" in msg
    assert target.read_text(encoding="utf-8") == "x = 1\ny = 2\n"
    assert len(seen) == 1
    assert "-x = 1" in seen[0].diff
    assert "+x = 99" in seen[0].diff

    def allow_always(req: ApprovalRequest) -> ApprovalDecision:
        seen.append(req)
        return ApprovalDecision(approved=True, always=True)

    tools2 = WorkspaceTools(tmp_path, approval_cb=allow_always)
    assert "Updated 'app.py'" in tools2.edit_file("app.py", "x = 1", "x = 42")
    assert target.read_text(encoding="utf-8") == "x = 42\ny = 2\n"
    # Second write should auto-approve without invoking callback again
    before = len(seen)
    assert "Wrote 'new.txt'" in tools2.write_file("new.txt", "hello\n")
    assert len(seen) == before
    assert (tmp_path / "new.txt").read_text(encoding="utf-8") == "hello\n"


def test_run_command_executes_with_approval(tmp_path: Path) -> None:
    tools = WorkspaceTools(tmp_path, auto_approve_commands=True)
    out = tools.run_command('python -c "print(123 + 456)"')
    assert "Exit code: 0" in out
    assert "579" in out
