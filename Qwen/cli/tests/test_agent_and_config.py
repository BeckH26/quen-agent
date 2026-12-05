"""Unit tests for config normalization and session slash commands."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_cli.agent import AgentSession  # noqa: E402
from qwen_cli.client import AssistantResult, ToolCall  # noqa: E402
from qwen_cli.config import AppConfig, load_config, normalize_server_url, save_config  # noqa: E402
from qwen_cli.main import handle_slash_command  # noqa: E402


def test_normalize_server_url() -> None:
    assert normalize_server_url("box.tail123.ts.net/") == "https://box.tail123.ts.net"
    assert normalize_server_url("100.64.1.2:8080") == "http://100.64.1.2:8080"
    assert normalize_server_url("https://box.ts.net/") == "https://box.ts.net"


def test_config_roundtrip(tmp_path: Path, monkeypatch) -> None:
    cfg_file = tmp_path / "cfg.json"
    monkeypatch.setenv("QWEN_CLI_CONFIG", str(cfg_file))
    cfg = AppConfig(server_url="box.tail.ts.net", default_mode="chat", reasoning_effort="high")
    save_config(cfg)
    loaded = load_config()
    assert loaded.server_url == "https://box.tail.ts.net"
    assert loaded.default_mode == "chat"
    assert loaded.reasoning_effort == "high"


def test_slash_commands_switch_modes_and_preserve_separate_histories(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("QWEN_CLI_CONFIG", str(tmp_path / "cfg.json"))
    cfg = AppConfig(server_url="https://box.tail.ts.net")
    session = AgentSession(cfg, workspace=tmp_path, mode="code")

    session.code_history.append({"role": "user", "content": "fix bug"})
    assert handle_slash_command("/chat", session) is True
    assert session.mode == "chat"
    assert session.current_history() == []

    session.chat_history.append({"role": "user", "content": "hello"})
    assert handle_slash_command("/think xhigh", session) is True
    assert session.cfg.reasoning_effort == "xhigh"

    assert handle_slash_command("/code", session) is True
    assert session.mode == "code"
    assert len(session.current_history()) == 1

    save_target = tmp_path / "out.md"
    assert handle_slash_command(f'/save "{save_target}"', session) is True
    assert "fix bug" in save_target.read_text(encoding="utf-8")

    assert handle_slash_command("/exit", session) is False


def test_agent_session_multi_turn_tool_loop(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("QWEN_CLI_CONFIG", str(tmp_path / "cfg.json"))
    (tmp_path / "hello.txt").write_text("world\n", encoding="utf-8")
    cfg = AppConfig(server_url="https://box.tail.ts.net")
    session = AgentSession(cfg, workspace=tmp_path, mode="code", non_interactive_yes=True)

    calls = 0

    def fake_stream_chat(messages, *, tools=None, reasoning_effort="low", on_reasoning=None, on_content=None):
        nonlocal calls
        calls += 1
        if calls == 1:
            assert tools is not None
            return AssistantResult(
                reasoning="I should read hello.txt",
                tool_calls=[
                    ToolCall(
                        id="call_read_1",
                        name="read_file",
                        arguments={"path": "hello.txt"},
                    )
                ],
            )
        # Second round must receive tool output in messages
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        assert len(tool_msgs) == 1
        assert "1: world" in tool_msgs[0]["content"]
        return AssistantResult(content="The file says world.")

    monkeypatch.setattr(session.client, "stream_chat", fake_stream_chat)
    res = session.run_turn("Read hello.txt")
    assert res is not None
    assert res.content == "The file says world."
    assert calls == 2
