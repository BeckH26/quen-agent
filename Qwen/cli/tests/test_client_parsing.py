"""Unit tests for Qwen4 streaming parser, XML fallback, and client payload."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_cli.client import (  # noqa: E402
    LlamaClient,
    ThinkStreamSplitter,
    extract_xml_tool_calls,
    sampling_for_effort,
)
from qwen_cli.config import AppConfig  # noqa: E402


def test_think_stream_splitter_handles_split_tags() -> None:
    splitter = ThinkStreamSplitter()
    chunks = ["Hello ", "<th", "ink>step ", "1</thi", "nk>Done!"]
    got_r: list[str] = []
    got_c: list[str] = []
    for ch in chunks:
        r, c = splitter.feed(ch)
        got_r.append(r)
        got_c.append(c)
    rem_r, rem_c = splitter.flush()
    got_r.append(rem_r)
    got_c.append(rem_c)

    assert "".join(got_r) == "step 1"
    assert "".join(got_c) == "Hello Done!"


def test_extract_xml_tool_calls() -> None:
    raw = (
        "I will edit the file now.\n"
        "<tool_call>\n"
        "<function=edit_file>\n"
        "<parameter=path>\napp.py\n</parameter>\n"
        "<parameter=old_text>\nprint(1)\n</parameter>\n"
        "<parameter=new_text>\nprint(2)\n</parameter>\n"
        "<parameter=replace_all>\ntrue\n</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    cleaned, calls = extract_xml_tool_calls(raw)
    assert cleaned == "I will edit the file now."
    assert len(calls) == 1
    assert calls[0].name == "edit_file"
    assert calls[0].arguments == {
        "path": "app.py",
        "old_text": "print(1)",
        "new_text": "print(2)",
        "replace_all": True,
    }


def test_sampling_for_effort() -> None:
    assert sampling_for_effort("off")["temperature"] == 0.7
    assert sampling_for_effort("off")["top_p"] == 0.80
    for eff in ("low", "high", "xhigh"):
        s = sampling_for_effort(eff)  # type: ignore[arg-type]
        assert s["temperature"] == 1.0
        assert s["top_p"] == 0.95


def test_stream_chat_parses_reasoning_content_and_tool_calls(monkeypatch) -> None:
    captured_payload: dict = {}

    sse_body = "\n".join(
        [
            'data: {"choices":[{"delta":{"reasoning_content":"Check files"}}]}',
            'data: {"choices":[{"delta":{"content":"Sure, checking."}}]}',
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"read_file","arguments":"{\\"path\\": "}}]}}]}',
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"README.md\\"}"}}]}}]}',
            'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":42,"completion_tokens":15},"timings":{"predicted_per_second":14.5}}',
            "data: [DONE]",
        ]
    ).encode("utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        captured_payload.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_body,
        )

    orig_client = httpx.Client

    def patched_client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return orig_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", patched_client)

    cfg = AppConfig(server_url="https://box.tailnet.ts.net", api_key="secret")
    client = LlamaClient(cfg)
    r_seen: list[str] = []
    c_seen: list[str] = []
    res = client.stream_chat(
        [{"role": "user", "content": "hi"}],
        reasoning_effort="low",
        on_reasoning=r_seen.append,
        on_content=c_seen.append,
    )

    assert captured_payload["chat_template_kwargs"] == {"reasoning_effort": "low"}
    assert "enable_thinking" not in captured_payload["chat_template_kwargs"]
    assert res.reasoning == "Check files"
    assert res.content == "Sure, checking."
    assert res.prompt_tokens == 42
    assert res.completion_tokens == 15
    assert res.tokens_per_second == 14.5
    assert len(res.tool_calls) == 1
    assert res.tool_calls[0].name == "read_file"
    assert res.tool_calls[0].arguments == {"path": "README.md"}
    assert "".join(r_seen) == "Check files"
    assert "".join(c_seen) == "Sure, checking."
