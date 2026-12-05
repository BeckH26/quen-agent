"""Streaming OpenAI-compatible HTTP client tuned for Qwen4 + llama-server."""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import httpx

from .config import AppConfig, EffortType

# Fallback parser in case raw Qwen4 <tool_call> XML leaks into content
_XML_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*<function=([^\s>]+)>\s*(.*?)\s*</function>\s*</tool_call>",
    re.DOTALL,
)
_XML_PARAM_RE = re.compile(
    r"<parameter=([^\s>]+)>\s*(.*?)\s*</parameter>",
    re.DOTALL,
)


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = ""

    def to_openai_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(self.arguments),
            },
        }


@dataclass
class AssistantResult:
    content: str = ""
    reasoning: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tokens_per_second: float | None = None


def extract_xml_tool_calls(text: str) -> tuple[str, list[ToolCall]]:
    """Extract raw Qwen4 XML <tool_call> blocks if server did not parse them."""
    calls: list[ToolCall] = []
    matches = list(_XML_TOOL_CALL_RE.finditer(text))
    if not matches:
        return text, calls

    for m in matches:
        fn_name = m.group(1).strip()
        body = m.group(2)
        args: dict[str, Any] = {}
        for pm in _XML_PARAM_RE.finditer(body):
            p_name = pm.group(1).strip()
            p_raw = pm.group(2)
            # Strip a single leading/trailing newline inside XML tag if present
            if p_raw.startswith("\n"):
                p_raw = p_raw[1:]
            if p_raw.endswith("\n"):
                p_raw = p_raw[:-1]
            # Parse JSON scalars/objects when appropriate, otherwise preserve string
            parsed_val: Any = p_raw
            stripped = p_raw.strip()
            if stripped in ("true", "false", "null") or (
                stripped and (stripped[0] in "{[" or stripped.lstrip("-").isdigit())
            ):
                try:
                    parsed_val = json.loads(stripped)
                except json.JSONDecodeError:
                    parsed_val = p_raw
            args[p_name] = parsed_val
        calls.append(
            ToolCall(
                id=f"call_{uuid.uuid4().hex[:12]}",
                name=fn_name,
                arguments=args,
                raw_arguments=json.dumps(args),
            )
        )

    cleaned = _XML_TOOL_CALL_RE.sub("", text).strip()
    return cleaned, calls


class ThinkStreamSplitter:
    """Separates inline <think>...</think> blocks from visible content chunks."""

    def __init__(self) -> None:
        self._in_think = False
        self._buf = ""

    def feed(self, chunk: str) -> tuple[str, str]:
        """Return (reasoning_delta, content_delta)."""
        if not chunk:
            return "", ""
        self._buf += chunk
        reasoning_parts: list[str] = []
        content_parts: list[str] = []

        while self._buf:
            if self._in_think:
                idx = self._buf.find("</think>")
                if idx != -1:
                    reasoning_parts.append(self._buf[:idx])
                    self._buf = self._buf[idx + len("</think>") :]
                    self._in_think = False
                    continue
                # Hold back possible partial suffix matching "</think>"
                hold = _partial_tag_suffix(self._buf, "</think>")
                if hold:
                    reasoning_parts.append(self._buf[:-hold])
                    self._buf = self._buf[-hold:]
                    break
                reasoning_parts.append(self._buf)
                self._buf = ""
            else:
                idx = self._buf.find("<think>")
                if idx != -1:
                    content_parts.append(self._buf[:idx])
                    self._buf = self._buf[idx + len("<think>") :]
                    self._in_think = True
                    continue
                hold = _partial_tag_suffix(self._buf, "<think>")
                if hold:
                    content_parts.append(self._buf[:-hold])
                    self._buf = self._buf[-hold:]
                    break
                content_parts.append(self._buf)
                self._buf = ""

        return "".join(reasoning_parts), "".join(content_parts)

    def flush(self) -> tuple[str, str]:
        if not self._buf:
            return "", ""
        rem = self._buf
        self._buf = ""
        if self._in_think:
            return rem, ""
        return "", rem


def _partial_tag_suffix(text: str, tag: str) -> int:
    max_len = min(len(text), len(tag) - 1)
    for k in range(max_len, 0, -1):
        if text.endswith(tag[:k]):
            return k
    return 0


def sampling_for_effort(effort: EffortType) -> dict[str, Any]:
    """Return official Qwen4 sampling settings based on thinking mode."""
    if effort == "off":
        return {"temperature": 0.7, "top_p": 0.80, "top_k": 20, "min_p": 0.0}
    return {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}


class LlamaClient:
    """Client for llama-server /v1 OpenAI-compatible API over Tailscale."""

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"
        return headers

    def _base_url(self) -> str:
        url = self.cfg.normalized_url()
        if not url:
            raise RuntimeError(
                "Server URL is not configured. Run 'qwen --setup' or '/connect <url>'."
            )
        return url

    def check_health(self) -> dict[str, Any]:
        base = self._base_url()
        with httpx.Client(timeout=10.0, verify=self.cfg.verify_tls) as client:
            health_resp = client.get(f"{base}/health", headers=self._headers())
            models: list[str] = []
            try:
                m_resp = client.get(f"{base}/v1/models", headers=self._headers())
                if m_resp.status_code == 200:
                    data = m_resp.json()
                    models = [m.get("id", "") for m in data.get("data", []) if m.get("id")]
            except httpx.HTTPError:
                pass
            return {
                "status_code": health_resp.status_code,
                "body": health_resp.json()
                if health_resp.headers.get("content-type", "").startswith("application/json")
                else health_resp.text,
                "models": models,
            }

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        reasoning_effort: EffortType = "low",
        on_reasoning: Callable[[str], None] | None = None,
        on_content: Callable[[str], None] | None = None,
    ) -> AssistantResult:
        base = self._base_url()
        sampling = sampling_for_effort(reasoning_effort)
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": self.cfg.max_tokens,
            "temperature": sampling["temperature"],
            "top_p": sampling["top_p"],
            "top_k": sampling["top_k"],
            "min_p": sampling["min_p"],
            # Pass ONLY reasoning_effort cleanly (Qwen4 Jinja template errors if enable_thinking conflicts)
            "chat_template_kwargs": {
                "reasoning_effort": reasoning_effort,
            },
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        result = AssistantResult()
        reasoning_chunks: list[str] = []
        content_chunks: list[str] = []
        tool_accum: dict[int, dict[str, str]] = {}
        splitter = ThinkStreamSplitter()

        timeout = httpx.Timeout(
            connect=15.0,
            read=self.cfg.timeout_seconds,
            write=30.0,
            pool=15.0,
        )

        with httpx.Client(timeout=timeout, verify=self.cfg.verify_tls) as client:
            with client.stream(
                "POST",
                f"{base}/v1/chat/completions",
                headers=self._headers(),
                json=payload,
            ) as resp:
                if resp.status_code >= 400:
                    err_body = resp.read().decode("utf-8", errors="replace")
                    raise RuntimeError(f"Server returned HTTP {resp.status_code}: {err_body}")

                for line in _iter_sse_data_lines(resp.iter_lines()):
                    if line == "[DONE]":
                        break
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    if "usage" in event and isinstance(event["usage"], dict):
                        u = event["usage"]
                        result.prompt_tokens = int(u.get("prompt_tokens") or result.prompt_tokens)
                        result.completion_tokens = int(
                            u.get("completion_tokens") or result.completion_tokens
                        )

                    if "timings" in event and isinstance(event["timings"], dict):
                        tps = event["timings"].get("predicted_per_second")
                        if isinstance(tps, (int, float)):
                            result.tokens_per_second = float(tps)

                    choices = event.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    if choice.get("finish_reason"):
                        result.finish_reason = choice["finish_reason"]

                    delta = choice.get("delta") or {}

                    # Explicit reasoning_content (llama-server --jinja / --reasoning-format)
                    r_delta = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if r_delta:
                        reasoning_chunks.append(r_delta)
                        if on_reasoning:
                            on_reasoning(r_delta)

                    # Content (also pass through inline <think> splitter in case tags are inline)
                    c_delta = delta.get("content") or ""
                    if c_delta:
                        inline_r, visible_c = splitter.feed(c_delta)
                        if inline_r:
                            reasoning_chunks.append(inline_r)
                            if on_reasoning:
                                on_reasoning(inline_r)
                        if visible_c:
                            content_chunks.append(visible_c)
                            if on_content:
                                on_content(visible_c)

                    # Streaming tool calls
                    for tc_delta in delta.get("tool_calls") or []:
                        idx = int(tc_delta.get("index", 0))
                        entry = tool_accum.setdefault(
                            idx,
                            {"id": "", "name": "", "arguments": ""},
                        )
                        if tc_delta.get("id"):
                            entry["id"] = tc_delta["id"]
                        fn = tc_delta.get("function") or {}
                        if fn.get("name"):
                            entry["name"] += fn["name"]
                        if fn.get("arguments"):
                            entry["arguments"] += fn["arguments"]

        rem_r, rem_c = splitter.flush()
        if rem_r:
            reasoning_chunks.append(rem_r)
            if on_reasoning:
                on_reasoning(rem_r)
        if rem_c:
            content_chunks.append(rem_c)
            if on_content:
                on_content(rem_c)

        result.reasoning = "".join(reasoning_chunks).strip()
        result.content = "".join(content_chunks).strip()

        for idx in sorted(tool_accum):
            raw = tool_accum[idx]
            raw_args = raw["arguments"].strip()
            parsed_args: dict[str, Any] = {}
            if raw_args:
                try:
                    loaded = json.loads(raw_args)
                    if isinstance(loaded, dict):
                        parsed_args = loaded
                    else:
                        parsed_args = {"_raw": loaded}
                except json.JSONDecodeError:
                    parsed_args = {"_raw": raw_args}
            result.tool_calls.append(
                ToolCall(
                    id=raw["id"] or f"call_{uuid.uuid4().hex[:12]}",
                    name=raw["name"].strip(),
                    arguments=parsed_args,
                    raw_arguments=raw_args or json.dumps(parsed_args),
                )
            )

        # Fallback if model emitted raw <tool_call> XML without server extraction
        if not result.tool_calls and "<tool_call>" in result.content:
            cleaned, xml_calls = extract_xml_tool_calls(result.content)
            if xml_calls:
                result.content = cleaned
                result.tool_calls.extend(xml_calls)

        return result


def _iter_sse_data_lines(lines: Iterable[str]) -> Iterable[str]:
    for raw in lines:
        if not raw:
            continue
        if raw.startswith("data:"):
            yield raw[5:].strip()
